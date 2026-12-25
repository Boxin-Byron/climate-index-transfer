"""Unit and integration tests for scripts/member_holdout.py (CMIP5 21-member holdout diagnostic).

Pure-stdlib tests run with zero third-party dependencies. Tests requiring numpy,
torch, or scipy skip cleanly via unittest.skipUnless when those packages are
unavailable. All tests use synthetic inputs only and never touch SODA or GODAS.
"""

from copy import deepcopy
import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import lead_controls as lc  # noqa: E402
from scripts import member_holdout as mh  # noqa: E402
from scripts import train_grid  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class _FakeModel:
    """Minimal pure-Python stateful model for stdlib-only pipeline tests."""

    def __init__(self, variant: str, seed: int) -> None:
        self.variant = variant
        self.seed = seed
        self.weight = 0.2 + 0.01 * (seed - 42)
        self.bias = 0.05
        self.frozen = False

    def state_dict(self) -> Dict[str, Any]:
        return {"variant": self.variant, "weight": self.weight, "bias": self.bias}


class _FakeBackend:
    """Pure-Python backend verifying CMIP5-only loading, checkpoints, and failure safety."""

    def __init__(
        self,
        *,
        fail_at: Optional[str] = None,
        constant_pred: bool = False,
    ) -> None:
        self.fail_at = fail_at
        self.constant_pred = constant_pred
        self.loaded_sources: List[str] = []
        self.fit_kwargs: Dict[str, Any] = {}
        self.saved_curves_payload: Optional[Dict[str, Any]] = None
        self.saved_model_obj: Optional[_FakeModel] = None

    def get_versions(self) -> Dict[str, Optional[str]]:
        return {"python": "3.9.0", "torch": "fake", "numpy": "fake", "scipy": "fake"}

    def configure_runtime(self, threads: int, seed: int) -> None:
        pass

    def build_model(self, variant: str, seed: int) -> Tuple[_FakeModel, int]:
        return _FakeModel(variant, seed), 75155

    def load_training_source(
        self, data_dir: Path, source: str, task: train_grid.GridTask, smoke: bool
    ) -> Tuple[List[float], List[float], int]:
        self.loaded_sources.append(source)
        if source != "CMIP5":
            raise AssertionError(f"Unexpected non-CMIP5 source requested: {source!r}")
        if smoke:
            raise AssertionError("member_holdout must never pass smoke=True")
        n = mh.CMIP5_N_MEMBERS * mh.CMIP5_MEMBER_ROWS
        xs = [math.sin(0.17 * i + 0.1 * task.lead) for i in range(n)]
        ys = [math.cos(0.13 * i + 0.05 * task.month) for i in range(n)]
        return xs, ys, n

    def subset_dataset(
        self, dataset: Tuple[List[float], List[float], int], rows: Sequence[int]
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
        self.fit_kwargs = {
            "stage_name": stage_name, "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "weight_decay": weight_decay, "grad_clip": grad_clip, "order_seed": order_seed,
            "checkpoint_epochs": tuple(checkpoint_epochs), "n_train": dataset[2],
        }
        if self.fail_at == "fit":
            raise RuntimeError("Injected fit failure")
        ckpt_set = set(checkpoint_epochs)
        losses: List[float] = []
        for ep in range(1, epochs + 1):
            model.weight += 0.015
            model.bias -= 0.001
            losses.append(1.0 / float(ep + 1))
            if on_checkpoint is not None and ep in ckpt_set:
                on_checkpoint(ep, model)
        return losses

    def extract_truth(self, dataset: Tuple[List[float], List[float], int]) -> List[float]:
        return [float(v) for v in dataset[1]]

    def predict(
        self, model: _FakeModel, dataset: Tuple[List[float], List[float], int], batch_size: int
    ) -> List[float]:
        if self.constant_pred:
            return [0.25 for _ in dataset[0]]
        return [float(model.weight * x + model.bias) for x in dataset[0]]

    def save_model(self, model: _FakeModel, path: Path) -> None:
        if self.fail_at == "save_model":
            (path.parent / f".{path.name}.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected save_model failure")
        model.frozen = True
        self.saved_model_obj = model
        path.write_text(json.dumps(model.state_dict()), encoding="utf-8")

    def save_curves(self, path: Path, payload: Mapping[str, Any]) -> None:
        if self.fail_at == "save_curves":
            (path.parent / f".{path.name}.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected save_curves failure")
        self.saved_curves_payload = deepcopy(dict(payload))
        path.write_text(json.dumps({"epochs": payload["epochs"]}), encoding="utf-8")


def _make_run_record(task: mh.MemberHoldoutTask, splits: Mapping[str, Any], code_hash: Mapping[str, str]) -> Dict[str, Any]:
    """Construct a valid completed member_holdout_v1 run.json payload."""
    spec = train_grid.window_spec(task.lead, task.month)
    losses = [0.8 / float(ep + 1) for ep in range(1, mh.EPOCHS + 1)]
    return {
        "schema_version": mh.SCHEMA_VERSION,
        "status": "completed",
        "task_id": task.task_id,
        "variant": task.variant,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "source": "CMIP5",
        "input_file": train_grid.SOURCES["CMIP5"]["input"],
        "label_file": train_grid.SOURCES["CMIP5"]["label"],
        "target_months": list(spec["target_months"]),
        "input_slice": list(spec["input_slice"]),
        "label_kind": spec["label_kind"],
        "split": {
            "n_members": splits["n_members"],
            "member_rows": splits["member_rows"],
            "train_members": list(splits["train_members"]),
            "held_out_members": list(splits["held_out_members"]),
            "train_local_rows": [0, 110],
            "gap_local_rows": list(splits["gap_local_rows"]),
            "time_val_local_rows": [114, 140],
            "train_mon_local_rows": [0, 19],
            "member_val_local_rows": [0, 110],
            "member_late_local_rows": [114, 140],
            "min_physical_month_gap": 45 - task.lead,
        },
        "n_train": splits["train"]["n_rows"],
        "n_eval": {g: splits[g]["n_rows"] for g in mh.EVAL_GROUPS},
        "parameters": 75155,
        "epochs": mh.EPOCHS,
        "checkpoint_epochs": list(mh.CHECKPOINT_EPOCHS),
        "lr": mh.LR,
        "batch_size": mh.BATCH_SIZE,
        "eval_batch_size": mh.EVAL_BATCH_SIZE,
        "weight_decay": mh.WEIGHT_DECAY,
        "grad_clip": mh.GRAD_CLIP,
        "train_mse": losses,
        "final_train_mse": losses[-1],
        "curves_file": mh.CURVES_FILENAME,
        "curves_summary": {
            "epochs": list(mh.CHECKPOINT_EPOCHS),
            **{g: {"rmse": [0.5] * 6, "r": [0.7] * 6} for g in mh.EVAL_GROUPS},
        },
        "weights_file": mh.WEIGHTS_FILENAME,
        "threads": 1,
        "versions": {"python": "3.9.0", "torch": "fake", "numpy": "fake", "scipy": "fake"},
        "slurm_job_id": None,
        "slurm_array_task_id": None,
        "elapsed_seconds": {"train": 1.0, "total": 1.1},
        "code_sha256": dict(code_hash),
    }


def _make_synthetic_curves_for_task(
    task: mh.MemberHoldoutTask, splits: Mapping[str, Any]
) -> Dict[str, Any]:
    """Deterministic per-task curves payload with consistent truth per (lead, month)."""
    v_off = mh.VARIANTS.index(task.variant) * 0.05
    s_off = (task.seed - 43) * 0.08
    payload: Dict[str, Any] = {"epochs": list(mh.CHECKPOINT_EPOCHS)}
    for g in mh.EVAL_GROUPS:
        n_m, n_y = splits[g]["n_members"], splits[g]["n_years"]
        truth = [
            [math.sin(0.3 * y + 0.7 * mi + 0.1 * task.lead + 0.05 * task.month) for y in range(n_y)]
            for mi in range(n_m)
        ]
        pred_3d = []
        for ei, ep in enumerate(mh.CHECKPOINT_EPOCHS):
            noise_scale = 0.2 + v_off + 0.02 * ep
            pred_3d.append([
                [truth[mi][y] + noise_scale * math.cos(0.5 * y + mi) + s_off * math.sin(0.2 * y) for y in range(n_y)]
                for mi in range(n_m)
            ])
        payload[f"{g}_members"] = list(splits[g]["members"])
        payload[f"{g}_local_rows"] = list(splits[g]["local_rows"])
        payload[f"{g}_rows"] = splits[g]["rows_2d"]
        payload[f"{g}_truth"] = truth
        payload[f"{g}_pred"] = pred_3d
    return payload


def _build_144_run_tree(
    root: Path,
    splits: Mapping[str, Any],
    code_hash: Mapping[str, str],
    *,
    real_npz: bool = False,
) -> Dict[Path, Dict[str, Any]]:
    """Populate a complete valid 144-task run tree under root; return in-memory curves map."""
    curves_map: Dict[Path, Dict[str, Any]] = {}
    for tid in range(mh.N_TASKS):
        task = mh.decode_task(tid)
        rd = mh.run_dir_for(root, task)
        rd.mkdir(parents=True, exist_ok=False)
        (rd / mh.WEIGHTS_FILENAME).write_bytes(b"weights")
        curves = _make_synthetic_curves_for_task(task, splits)
        cpath = rd / mh.CURVES_FILENAME
        if real_npz:
            mh.atomic_save_curves_npz(cpath, curves)
        else:
            cpath.write_text(json.dumps({"tid": tid}), encoding="utf-8")
            curves_map[cpath] = curves
        (rd / "run.json").write_text(
            json.dumps(_make_run_record(task, splits, code_hash)), encoding="utf-8"
        )
    return curves_map


def _write_cmip5_only_nc(data_dir: Path, n_rows: int, seed: int = 99) -> None:
    """Create ONLY synthetic CMIP5 NetCDF3 input and label files (NO SODA or GODAS)."""
    import numpy as np
    from scipy.io import netcdf_file

    rng = np.random.default_rng(seed)
    lay = train_grid.SOURCES["CMIP5"]
    with netcdf_file(str(data_dir / lay["input"]), "w") as ds:
        ds.createDimension("time", n_rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
        ds.createVariable("lat", "i", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.int32)
        ds.createVariable("lon", "i", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.int32)
        for ch in lay["channels"]:
            var = ds.createVariable(ch, "f", ("time", "lev", "lat", "lon"))
            var[:] = rng.normal(0.0, 0.5, size=(n_rows, 36, 24, 72)).astype(np.float32)

    with netcdf_file(str(data_dir / lay["label"]), "w") as ds:
        ds.createDimension("time", n_rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
        var = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        var[:] = rng.normal(0.0, 0.8, size=(n_rows, 12, 1, 1)).astype(np.float32)


def _load_state_dict(path: Path) -> Dict[str, Any]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


# =========================================================================== 1-5. Pure-stdlib tests
class TestTaskEncodingAndCLI(unittest.TestCase):
    """Pure-stdlib tests for 144-task encoding/decoding and CLI parsing."""

    def test_encode_decode_all_144_tasks_and_ordering(self) -> None:
        self.assertEqual(mh.N_TASKS, 144)
        seen = set()
        expected_tid = 0
        for v in ("fno_tf", "drop_tf", "ham30"):
            for l in (3, 7, 15, 22):
                for m in (3, 6, 9, 12):
                    for s in (42, 43, 44):
                        tid = mh.encode_task(v, l, m, s)
                        self.assertEqual(tid, expected_tid)
                        task = mh.decode_task(tid)
                        self.assertEqual(task, mh.MemberHoldoutTask(tid, v, l, m, s))
                        self.assertEqual(
                            mh.run_dir_for(Path("root"), task),
                            Path("root") / v / f"L{l:02d}-M{m:02d}-S{s}",
                        )
                        seen.add(tid)
                        expected_tid += 1
        self.assertEqual(seen, set(range(144)))
        # Spot-check canonical stride milestones.
        self.assertEqual(mh.decode_task(0), mh.MemberHoldoutTask(0, "fno_tf", 3, 3, 42))
        self.assertEqual(mh.decode_task(1), mh.MemberHoldoutTask(1, "fno_tf", 3, 3, 43))
        self.assertEqual(mh.decode_task(3), mh.MemberHoldoutTask(3, "fno_tf", 3, 6, 42))
        self.assertEqual(mh.decode_task(12), mh.MemberHoldoutTask(12, "fno_tf", 7, 3, 42))
        self.assertEqual(mh.decode_task(48), mh.MemberHoldoutTask(48, "drop_tf", 3, 3, 42))
        self.assertEqual(mh.decode_task(96), mh.MemberHoldoutTask(96, "ham30", 3, 3, 42))
        self.assertEqual(mh.decode_task(143), mh.MemberHoldoutTask(143, "ham30", 22, 12, 44))

    def test_encode_decode_reject_invalid_inputs(self) -> None:
        for bad_tid in (-1, 144, 999, True, False, 1.0, "0", None):
            with self.assertRaises(ValueError):
                mh.decode_task(bad_tid)  # type: ignore[arg-type]
        for bad_args in (
            ("cnn_tf", 3, 3, 42),
            ("early_fno", 3, 3, 42),
            (123, 3, 3, 42),
            ("fno_tf", 1, 3, 42),
            ("fno_tf", 23, 3, 42),
            ("fno_tf", True, 3, 42),
            ("fno_tf", 3, 1, 42),
            ("fno_tf", 3, False, 42),
            ("fno_tf", 3, 3, 41),
            ("fno_tf", 3, 3, True),
        ):
            with self.assertRaises(ValueError):
                mh.encode_task(*bad_args)  # type: ignore[arg-type]

    def test_cli_modes_mutual_exclusion_and_bounds(self) -> None:
        help_text = mh.build_arg_parser().format_help()
        self.assertIn("(((v*4+l)*4+m)*3+s)", help_text)

        args_train = mh.parse_args(["--task-id", "0"])
        self.assertEqual(args_train.task_id, 0)
        self.assertEqual(args_train.data, Path("data"))
        self.assertEqual(args_train.out_root, Path("runs/member-v1"))
        self.assertEqual(args_train.threads, 1)
        self.assertFalse(args_train.summarize)
        self.assertIsNone(args_train.out)

        args_train2 = mh.parse_args(
            ["--task-id", "143", "--data", "d", "--out-root", "r", "--threads", "4"]
        )
        self.assertEqual((args_train2.task_id, args_train2.threads), (143, 4))

        args_sum = mh.parse_args(["--summarize", "--out", "pub/out", "--out-root", "runs/m"])
        self.assertTrue(args_sum.summarize)
        self.assertIsNone(args_sum.task_id)
        self.assertEqual(args_sum.out, Path("pub/out"))
        self.assertEqual(args_sum.out_root, Path("runs/m"))

        invalid_argvs = [
            [],
            ["--task-id", "0", "--summarize", "--out", "x"],
            ["--task-id", "0", "--out", "x"],
            ["--summarize"],
            ["--task-id", "-1"],
            ["--task-id", "144"],
            ["--task-id", "abc"],
            ["--task-id", "0", "--threads", "0"],
            ["--task-id", "0", "--threads", "-2"],
        ]
        for argv in invalid_argvs:
            with self.assertRaises(SystemExit):
                mh.parse_args(argv)


class TestSplitsAndTemporalIsolation(unittest.TestCase):
    """Pure-stdlib tests for CMIP5 21-member splits and physical-month isolation."""

    def test_splits_exact_counts_members_spans_and_disjointness(self) -> None:
        sp = mh.build_splits()
        self.assertEqual(sp["n_members"], 21)
        self.assertEqual(sp["member_rows"], 141)
        self.assertEqual(sp["total_rows"], 2961)
        self.assertEqual(sp["held_out_members"], (7, 14, 21))
        self.assertEqual(
            sp["train_members"],
            (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20),
        )
        self.assertEqual(sp["gap_local_rows"], (111, 112, 113))

        # Held-out members absent from train/train_mon/time_val.
        for g in ("train", "train_mon", "time_val"):
            self.assertEqual(sp[g]["members"], sp["train_members"])
            self.assertTrue(set(sp[g]["members"]).isdisjoint({7, 14, 21}))
        for g in ("member_val", "member_late"):
            self.assertEqual(sp[g]["members"], (7, 14, 21))

        # Exact local spans and global row counts.
        self.assertEqual(sp["train"]["local_rows"], tuple(range(0, 111)))
        self.assertEqual(sp["train_mon"]["local_rows"], tuple(range(0, 20)))
        self.assertEqual(sp["time_val"]["local_rows"], tuple(range(114, 141)))
        self.assertEqual(sp["member_val"]["local_rows"], tuple(range(0, 111)))
        self.assertEqual(sp["member_late"]["local_rows"], tuple(range(114, 141)))

        self.assertEqual(sp["train"]["n_rows"], 1998)
        self.assertEqual(sp["train_mon"]["n_rows"], 360)
        self.assertEqual(sp["time_val"]["n_rows"], 486)
        self.assertEqual(sp["member_val"]["n_rows"], 333)
        self.assertEqual(sp["member_late"]["n_rows"], 81)

        # Spot-check member-major global row formulas.
        self.assertEqual(sp["member_val"]["rows_2d"][0][0], 6 * 141)
        self.assertEqual(sp["member_val"]["rows_2d"][1][0], 13 * 141)
        self.assertEqual(sp["member_late"]["rows_2d"][2][-1], 20 * 141 + 140)
        self.assertEqual(
            sp["member_val"]["rows"],
            [r for row in sp["member_val"]["rows_2d"] for r in row],
        )

        # Strict disjointness & subset checks.
        tr = set(sp["train"]["rows"])
        self.assertTrue(set(sp["train_mon"]["rows"]).issubset(tr))
        for other in ("time_val", "member_val", "member_late"):
            self.assertTrue(tr.isdisjoint(set(sp[other]["rows"])))
        self.assertTrue(set(sp["time_val"]["rows"]).isdisjoint(set(sp["member_val"]["rows"])))
        self.assertTrue(set(sp["time_val"]["rows"]).isdisjoint(set(sp["member_late"]["rows"])))
        self.assertTrue(set(sp["member_val"]["rows"]).isdisjoint(set(sp["member_late"]["rows"])))

    def test_physical_month_isolation_all_16_cells_and_overlap_rejection(self) -> None:
        sp = mh.build_splits()
        for lead in mh.LEADS:
            for month in mh.START_MONTHS:
                gap = mh.verify_temporal_isolation(
                    lead, month, sp["train"]["local_rows"], sp["time_val"]["local_rows"]
                )
                self.assertEqual(gap, 45 - lead)
                self.assertGreater(gap, 0)

        # Zero-row gap and 1-row gap at L=22 must fail due to physical-month overlap.
        with self.assertRaises(ValueError):
            mh.verify_temporal_isolation(22, 12, range(0, 111), range(111, 141))
        with self.assertRaises(ValueError):
            mh.verify_temporal_isolation(22, 12, range(0, 111), range(112, 141))
        # Reversed ordering and empty spans must fail.
        with self.assertRaises(ValueError):
            mh.verify_temporal_isolation(3, 3, [120], [10])
        with self.assertRaises(ValueError):
            mh.verify_temporal_isolation(3, 3, [], [114])
        with self.assertRaises(ValueError):
            mh.verify_temporal_isolation(1, 3, [0], [114])


class TestFakeBackendRunTask(unittest.TestCase):
    """Pure-stdlib tests for run_task contract, no-overwrite, and failure handling."""

    def test_run_task_cmip5_only_artifacts_schema_and_no_overwrite(self) -> None:
        tid = mh.encode_task("drop_tf", 15, 9, 43)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            be = _FakeBackend()
            rec = mh.run_task(tid, out_root, Path(tmpdir) / "unused_data", threads=2, backend=be)

            self.assertEqual(be.loaded_sources, ["CMIP5"])
            self.assertEqual(be.fit_kwargs["epochs"], 24)
            self.assertEqual(be.fit_kwargs["checkpoint_epochs"], (4, 8, 12, 16, 20, 24))
            self.assertEqual(be.fit_kwargs["lr"], 0.002)
            self.assertEqual(be.fit_kwargs["batch_size"], 128)
            self.assertEqual(be.fit_kwargs["weight_decay"], 0.0001)
            self.assertEqual(be.fit_kwargs["grad_clip"], 1.0)
            self.assertEqual(be.fit_kwargs["order_seed"], 43)
            self.assertEqual(be.fit_kwargs["n_train"], 1998)

            rd = out_root / "drop_tf" / "L15-M09-S43"
            self.assertTrue((rd / "run.json").is_file())
            self.assertTrue((rd / "model.pt").is_file())
            self.assertTrue((rd / "curves.npz").is_file())
            self.assertFalse((rd / "failed.json").exists())
            self.assertTrue(be.saved_model_obj is not None and be.saved_model_obj.frozen)

            saved_rec = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_rec, rec)
            self.assertEqual(rec["schema_version"], "member_holdout_v1")
            self.assertEqual(rec["status"], "completed")
            self.assertEqual(rec["source"], "CMIP5")
            self.assertEqual(rec["n_train"], 1998)
            self.assertEqual(rec["split"]["member_val_local_rows"], [0, 110])
            self.assertEqual(rec["split"]["member_late_local_rows"], [114, 140])
            self.assertEqual(
                rec["n_eval"],
                {"train_mon": 360, "time_val": 486, "member_val": 333, "member_late": 81},
            )
            self.assertEqual(len(rec["train_mse"]), 24)
            self.assertEqual(rec["final_train_mse"], rec["train_mse"][-1])
            self.assertEqual(set(rec["code_sha256"].keys()), set(mh.CODE_FILES))
            self.assertEqual(rec["curves_summary"]["epochs"], [4, 8, 12, 16, 20, 24])
            for g in mh.EVAL_GROUPS:
                self.assertEqual(len(rec["curves_summary"][g]["rmse"]), 6)
                self.assertEqual(len(rec["curves_summary"][g]["r"]), 6)

            # Check curves payload keys & exact dimensions.
            cp = be.saved_curves_payload
            assert cp is not None
            self.assertEqual(cp["epochs"], [4, 8, 12, 16, 20, 24])
            expected_dims = {"train_mon": (18, 20), "time_val": (18, 27), "member_val": (3, 111), "member_late": (3, 27)}
            for g, (nm, ny) in expected_dims.items():
                self.assertEqual(len(cp[f"{g}_members"]), nm)
                self.assertEqual(len(cp[f"{g}_local_rows"]), ny)
                self.assertEqual((len(cp[f"{g}_rows"]), len(cp[f"{g}_rows"][0])), (nm, ny))
                self.assertEqual((len(cp[f"{g}_truth"]), len(cp[f"{g}_truth"][0])), (nm, ny))
                self.assertEqual((len(cp[f"{g}_pred"]), len(cp[f"{g}_pred"][0]), len(cp[f"{g}_pred"][0][0])), (6, nm, ny))

            # No-overwrite: second run must raise FileExistsError and preserve run.json.
            with self.assertRaises(FileExistsError):
                mh.run_task(tid, out_root, Path(tmpdir), backend=_FakeBackend())
            self.assertTrue((rd / "run.json").is_file())
            self.assertFalse((rd / "failed.json").exists())

    def test_constant_prediction_json_null_and_failure_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            # Constant predictions produce r=None (valid JSON null, no NaN).
            rec = mh.run_task(0, out_root, Path(tmpdir), backend=_FakeBackend(constant_pred=True))
            for g in mh.EVAL_GROUPS:
                self.assertEqual(rec["curves_summary"][g]["r"], [None] * 6)

            # Failure during save_curves cleans up *.tmp, writes failed.json, never run.json.
            tid_fail = mh.encode_task("ham30", 7, 12, 44)
            with self.assertRaises(RuntimeError):
                mh.run_task(tid_fail, out_root, Path(tmpdir), backend=_FakeBackend(fail_at="save_curves"))
            rd = out_root / "ham30" / "L07-M12-S44"
            self.assertTrue((rd / "failed.json").is_file())
            self.assertFalse((rd / "run.json").exists())
            self.assertFalse(any(p.name.endswith(".tmp") for p in rd.iterdir()))
            failed = json.loads((rd / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertIn("Injected save_curves failure", failed["error"])


class TestPureStdlibSummarization(unittest.TestCase):
    """Pure-stdlib tests for float64 ensemble-first math, None propagation, and strict validation."""

    def test_seed_average_before_scoring_differs_from_mean_seed_scores(self) -> None:
        # Small custom split for exact analytical verification across all 6 lead groups.
        small_splits: Dict[str, Any] = {
            "train_mon": {"members": (1, 2), "n_members": 2, "n_years": 4},
            "time_val": {"members": (1, 2), "n_members": 2, "n_years": 4},
            "member_val": {"members": (7, 14), "n_members": 2, "n_years": 4},
            "member_late": {"members": (7, 14), "n_members": 2, "n_years": 4},
        }
        truth_vec = [-1.0, 1.0, -1.0, 1.0]  # mean 0, std 1
        orth_vec = [1.0, 1.0, -1.0, -1.0]   # orthogonal to truth_vec, rms = 1

        cell_truth: Dict[Tuple[int, int, str], List[List[float]]] = {}
        cell_preds: Dict[Tuple[str, int, int, int, str], List[List[List[float]]]] = {}

        # Member 0 (id 7 in member_val): uses exact dyadic fractions for zero float rounding error.
        #   ep8:  s42 = truth + 1.0*orth   (RMSE=1.0, r=1/sqrt(2))
        #         s43 = truth - 1.0*orth   (RMSE=1.0, r=1/sqrt(2))
        #         s44 = truth              (RMSE=0.0, r=1.0)
        #         -> ensemble pred = truth EXACTLY (RMSE=0.0, r=1.0)
        #         -> single-seed mean RMSE = 2/3 != 0.0; mean r = (sqrt(2)+1)/3 != 1.0!
        #   ep24 (scale=1.0):
        #         s42 = truth + 0.75*orth  (RMSE=0.75)
        #         s43 = truth - 0.75*orth  (RMSE=0.75)
        #         s44 = truth + 0.375*orth (RMSE=0.375)
        #         -> ensemble pred = truth + 0.125*orth (RMSE=0.125, r=1/sqrt(1 + 1/64))
        #         -> ensemble delta_rmse = +0.125 ('+'), delta_r < 0 ('-')
        # Member 1 (id 14 in member_val):
        #   ep8:  all seeds = truth + 0.5*orth   (RMSE=0.5, r=1/sqrt(1.25))
        #   ep24: all seeds = truth + 0.125*orth (RMSE=0.125, r=1/sqrt(1 + 1/64))
        #         -> delta_rmse = -0.375 ('-'), delta_r > 0 ('+')
        # On L22 fno_tf member_val, scale=1.5 on member 0 ep24 -> c0_ens=0.1875 (exact 3/16).
        for l in mh.LEADS:
            for m in mh.START_MONTHS:
                for g in mh.EVAL_GROUPS:
                    cell_truth[(l, m, g)] = [list(truth_vec), list(truth_vec)]
                    for v in mh.VARIANTS:
                        for s in mh.SEEDS:
                            ep_list = []
                            for ep in mh.CHECKPOINT_EPOCHS:
                                if ep == 8:
                                    c0 = 1.0 if s == 42 else (-1.0 if s == 43 else 0.0)
                                    c1 = 0.5
                                elif ep == 24:
                                    scale = 1.5 if (l == 22 and v == "fno_tf" and g == "member_val") else 1.0
                                    c0 = (0.75 if s == 42 else (-0.75 if s == 43 else 0.375)) * scale
                                    c1 = 0.125
                                else:
                                    c0, c1 = 0.25, 0.25
                                p0 = [truth_vec[y] + c0 * orth_vec[y] for y in range(4)]
                                p1 = [truth_vec[y] + c1 * orth_vec[y] for y in range(4)]
                                ep_list.append([p0, p1])
                            cell_preds[(v, l, m, s, g)] = ep_list

        summary = mh.aggregate_summary(cell_truth, cell_preds, splits=small_splits)
        curves_idx = {(r["variant"], r["lead_group"], r["eval_group"], r["epoch"]): r for r in summary["curves"]}
        deltas_idx = {(r["variant"], r["lead_group"], r["eval_group"]): r for r in summary["deltas"]}
        members_idx = {(r["variant"], r["lead_group"], r["eval_group"], r["member_id"]): r for r in summary["members"]}

        # Check L03 member_val (scale=1.0):
        # Ensemble ep8: member0 RMSE=0.0, member1 RMSE=0.5 -> mean = 0.25
        # (Whereas mean of single-seed RMSE at ep8 is ((1+1+0)/3 + 0.5)/2 = 7/12 ~= 0.5833!)
        c_l03_8 = curves_idx[("fno_tf", "L03", "member_val", 8)]
        self.assertAlmostEqual(c_l03_8["rmse"], 0.25, places=12)
        self.assertNotAlmostEqual(c_l03_8["rmse"], 7.0 / 12.0, places=3)
        exp_r8 = 0.5 * (1.0 + 1.0 / math.sqrt(1.25))
        self.assertAlmostEqual(c_l03_8["r"], exp_r8, places=12)

        # Ensemble ep24 on L03: member0 RMSE=0.125, member1 RMSE=0.125 -> mean = 0.125
        c_l03_24 = curves_idx[("fno_tf", "L03", "member_val", 24)]
        self.assertAlmostEqual(c_l03_24["rmse"], 0.125, places=12)
        exp_r24 = 1.0 / math.sqrt(1.0 + 0.125 * 0.125)
        self.assertAlmostEqual(c_l03_24["r"], exp_r24, places=12)

        # Check L22 member_val (scale=1.5 -> member0 ep24 ensemble RMSE=0.1875, mean=(0.1875+0.125)/2=0.15625):
        # LONG averages L15 (0.125) and L22 (0.15625) -> 0.140625!
        # ALL averages L03(0.125), L07(0.125), L15(0.125), L22(0.15625) -> 0.1328125!
        self.assertAlmostEqual(curves_idx[("fno_tf", "L22", "member_val", 24)]["rmse"], 0.15625, places=12)
        self.assertAlmostEqual(curves_idx[("fno_tf", "LONG", "member_val", 24)]["rmse"], 0.140625, places=12)
        self.assertAlmostEqual(curves_idx[("fno_tf", "ALL", "member_val", 24)]["rmse"], 0.1328125, places=12)

        # Check deltas & single-seed directions on L03 member_val:
        d_l03 = deltas_idx[("fno_tf", "L03", "member_val")]
        self.assertAlmostEqual(d_l03["delta_rmse"], -0.125, places=12)
        self.assertAlmostEqual(d_l03["delta_r"], exp_r24 - exp_r8, places=12)
        # Single seeds on L03 (exact binary dyadic fractions):
        # s42/s43: ep8=(1.0+0.5)/2=0.75, ep24=(0.75+0.125)/2=0.4375 -> delta=-0.3125 ('-')
        # s44:     ep8=(0.0+0.5)/2=0.25, ep24=(0.375+0.125)/2=0.25  -> delta=0.0 ('0')
        self.assertAlmostEqual(d_l03["seed42_delta_rmse"], -0.3125, places=12)
        self.assertAlmostEqual(d_l03["seed43_delta_rmse"], -0.3125, places=12)
        self.assertEqual(d_l03["seed44_delta_rmse"], 0.0)
        self.assertEqual(d_l03["seed_rmse_dirs"], "-/-/0")
        self.assertEqual(d_l03["n_seeds_rmse_up"], 0)
        # On L22 (scale=1.5): s42/s43 ep24=(1.125+0.125)/2=0.625 (-0.125 '-'), s44 ep24=(0.5625+0.125)/2=0.34375 (+0.09375 '+').
        d_l22 = deltas_idx[("fno_tf", "L22", "member_val")]
        self.assertAlmostEqual(d_l22["seed42_delta_rmse"], -0.125, places=12)
        self.assertAlmostEqual(d_l22["seed44_delta_rmse"], 0.09375, places=12)
        self.assertEqual(d_l22["seed_rmse_dirs"], "-/-/+")
        self.assertEqual(d_l22["n_seeds_rmse_up"], 1)

        # Per-member directions on L03 member_val:
        # member 7: delta_rmse = +0.125 ('+'), delta_r < 0 ('-')
        # member 14: delta_rmse = -0.375 ('-'), delta_r > 0 ('+')
        self.assertEqual(d_l03["member_rmse_dirs"], "+/-")
        self.assertEqual(d_l03["member_r_dirs"], "-/+")
        self.assertEqual(d_l03["n_members_rmse_up"], 1)
        self.assertEqual(d_l03["n_members_r_down"], 1)
        m7 = members_idx[("fno_tf", "L03", "member_val", 7)]
        m14 = members_idx[("fno_tf", "L03", "member_val", 14)]
        self.assertAlmostEqual(m7["delta_rmse"], 0.125, places=12)
        self.assertEqual((m7["rmse_dir"], m7["r_dir"]), ("+", "-"))
        self.assertAlmostEqual(m14["delta_rmse"], -0.375, places=12)
        self.assertEqual((m14["rmse_dir"], m14["r_dir"]), ("-", "+"))

        # Constant prediction propagation: set L03 M03 fno_tf member_val ep24 member0 to constant 0.5.
        for s in mh.SEEDS:
            cell_preds[("fno_tf", 3, 3, s, "member_val")][5][0] = [0.5, 0.5, 0.5, 0.5]
        sum_const = mh.aggregate_summary(cell_truth, cell_preds, splits=small_splits)
        d_const = {(r["variant"], r["lead_group"], r["eval_group"]): r for r in sum_const["deltas"]}
        c_const = {(r["variant"], r["lead_group"], r["eval_group"], r["epoch"]): r for r in sum_const["curves"]}
        self.assertIsNone(c_const[("fno_tf", "L03", "member_val", 24)]["r"])
        self.assertIsNone(c_const[("fno_tf", "ALL", "member_val", 24)]["r"])
        self.assertIsNotNone(c_const[("fno_tf", "L07", "member_val", 24)]["r"])
        self.assertIsNone(d_const[("fno_tf", "L03", "member_val")]["delta_r"])
        self.assertEqual(d_const[("fno_tf", "L03", "member_val")]["seed_r_dirs"], "?/?/?")
        self.assertEqual(d_const[("fno_tf", "L03", "member_val")]["member_r_dirs"], "?/+")

        # Verify CSV writer renders None as blank "" (never NaN/None).
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "deltas.csv"
            mh._write_csv(csv_path, mh.DELTAS_CSV_HEADER, sum_const["deltas"])
            text = csv_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            self.assertNotIn("nan", text)
            self.assertNotIn("None", text)
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            l03_row = [r for r in rows if r["variant"] == "fno_tf" and r["lead_group"] == "L03" and r["eval_group"] == "member_val"][0]
            self.assertEqual(l03_row["r_ep24"], "")
            self.assertEqual(l03_row["delta_r"], "")

    def test_summarize_runs_full_144_validation_and_error_cases(self) -> None:
        splits = mh.build_splits()
        disk_hash = mh.compute_code_sha256(REPO_ROOT)

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runs_root = base / "runs"
            runs_root.mkdir()
            # Optional logs/ directory under out_root must be tolerated.
            (runs_root / "logs").mkdir()
            curves_map = _build_144_run_tree(runs_root, splits, disk_hash, real_npz=False)
            loader = lambda p: curves_map[p]

            out_dir = base / "summary_ok"
            mh.summarize_runs(runs_root, out_dir, repo_root=REPO_ROOT, check_disk_hash=True, curves_loader=loader)

            # Verify ONLY the 3 aggregated CSVs exist (no per-year series files or columns).
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["curves.csv", "deltas.csv", "members.csv"])
            expected_counts = {"curves.csv": 432, "deltas.csv": 72, "members.csv": 756}
            expected_headers = {
                "curves.csv": mh.CURVES_CSV_HEADER,
                "deltas.csv": mh.DELTAS_CSV_HEADER,
                "members.csv": mh.MEMBERS_CSV_HEADER,
            }
            for fname, exp_n in expected_counts.items():
                with (out_dir / fname).open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                self.assertEqual(tuple(rows[0]), expected_headers[fname])
                self.assertEqual(len(rows) - 1, exp_n)
                for col in rows[0]:
                    self.assertNotIn("year_", col)
                    self.assertNotEqual(col, "year")

            # Existing --out (and broken symlink --out if supported) must be rejected with FileExistsError.
            with self.assertRaises(FileExistsError):
                mh.summarize_runs(runs_root, out_dir, repo_root=REPO_ROOT, check_disk_hash=True, curves_loader=loader)
            broken_link: Optional[Path] = base / "broken_out_link"
            try:
                assert broken_link is not None
                broken_link.symlink_to(base / "nonexistent_target")
            except OSError:
                broken_link = None
            if broken_link is not None:
                with self.assertRaises(FileExistsError):
                    mh.summarize_runs(
                        runs_root, broken_link, repo_root=REPO_ROOT, check_disk_hash=True, curves_loader=loader
                    )
            with self.assertRaises(ValueError):
                mh._member_equal_metrics([], [])
            with self.assertRaises(ValueError):
                mh._member_equal_metrics([[1.0, 2.0]], [[1.0, 2.0], [3.0, 4.0]])

            rd0 = mh.run_dir_for(runs_root, mh.decode_task(0))
            rd1 = mh.run_dir_for(runs_root, mh.decode_task(1))
            rd48 = mh.run_dir_for(runs_root, mh.decode_task(48))  # drop_tf, L03, M03, S42

            # 1. failed.json present -> ValueError.
            (rd0 / "failed.json").write_text('{"status": "failed"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err1", check_disk_hash=True, curves_loader=loader)
            (rd0 / "failed.json").unlink()

            # 2. code_sha256 mismatch -> ValueError.
            orig_rj = (rd0 / "run.json").read_text(encoding="utf-8")
            bad_rj = json.loads(orig_rj)
            bad_rj["code_sha256"]["scripts/member_holdout.py"] = "0" * 64
            (rd0 / "run.json").write_text(json.dumps(bad_rj), encoding="utf-8")
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err2a", check_disk_hash=True, curves_loader=loader)
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err2b", check_disk_hash=False, curves_loader=loader)
            (rd0 / "run.json").write_text(orig_rj, encoding="utf-8")

            # 3. Wrong epochs in run.json and in curves -> ValueError.
            bad_ep = json.loads(orig_rj)
            bad_ep["epochs"] = 12
            (rd0 / "run.json").write_text(json.dumps(bad_ep), encoding="utf-8")
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err3a", check_disk_hash=True, curves_loader=loader)
            (rd0 / "run.json").write_text(orig_rj, encoding="utf-8")

            curves_map[rd0 / mh.CURVES_FILENAME]["epochs"] = [4, 8, 12, 16, 20, 23]
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err3b", check_disk_hash=True, curves_loader=loader)
            curves_map[rd0 / mh.CURVES_FILENAME]["epochs"] = list(mh.CHECKPOINT_EPOCHS)

            # 4. Truth mismatch across seeds -> ValueError.
            orig_val = curves_map[rd1 / mh.CURVES_FILENAME]["member_val_truth"][0][0]
            curves_map[rd1 / mh.CURVES_FILENAME]["member_val_truth"][0][0] = orig_val + 1e-3
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err4a", check_disk_hash=True, curves_loader=loader)
            curves_map[rd1 / mh.CURVES_FILENAME]["member_val_truth"][0][0] = orig_val

            # 5. Truth mismatch across variants -> ValueError.
            orig_v = curves_map[rd48 / mh.CURVES_FILENAME]["member_val_truth"][0][0]
            curves_map[rd48 / mh.CURVES_FILENAME]["member_val_truth"][0][0] = orig_v + 1e-3
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err4b", check_disk_hash=True, curves_loader=loader)
            curves_map[rd48 / mh.CURVES_FILENAME]["member_val_truth"][0][0] = orig_v

            # 6. Constant truth -> ValueError.
            orig_row = list(curves_map[rd0 / mh.CURVES_FILENAME]["member_late_truth"][0])
            curves_map[rd0 / mh.CURVES_FILENAME]["member_late_truth"][0] = [1.0] * len(orig_row)
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err5", check_disk_hash=True, curves_loader=loader)
            curves_map[rd0 / mh.CURVES_FILENAME]["member_late_truth"][0] = orig_row

            # 7. Non-finite prediction -> ValueError.
            orig_p = curves_map[rd0 / mh.CURVES_FILENAME]["time_val_pred"][0][0][0]
            curves_map[rd0 / mh.CURVES_FILENAME]["time_val_pred"][0][0][0] = float("nan")
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err6", check_disk_hash=True, curves_loader=loader)
            curves_map[rd0 / mh.CURVES_FILENAME]["time_val_pred"][0][0][0] = orig_p

            # 8. Unexpected directory at out_root -> ValueError.
            (runs_root / "cnn_tf").mkdir()
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err7", check_disk_hash=True, curves_loader=loader)
            (runs_root / "cnn_tf").rmdir()

            # 9. Missing task directory -> ValueError.
            rd_last = mh.run_dir_for(runs_root, mh.decode_task(143))
            for child in rd_last.iterdir():
                child.unlink()
            rd_last.rmdir()
            with self.assertRaises(ValueError):
                mh.summarize_runs(runs_root, base / "err8", check_disk_hash=True, curves_loader=loader)


# =========================================================================== 6. NumPy-gated test
@unittest.skipUnless(HAS_NUMPY, "NumPy is required for .npz roundtrip and end-to-end summary tests")
class TestNumPyRoundtripAndSummary(unittest.TestCase):
    """Tests real uncompressed .npz serialization and 144-task summarize_runs."""

    def test_npz_roundtrip_dtypes_and_144_task_end_to_end_summary(self) -> None:
        import numpy as np

        splits = mh.build_splits()
        disk_hash = mh.compute_code_sha256(REPO_ROOT)

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            sample_payload = _make_synthetic_curves_for_task(mh.decode_task(0), splits)
            npz_path = base / "sample_curves.npz"
            mh.atomic_save_curves_npz(npz_path, sample_payload)

            # Verify uncompressed archive plus exact dtypes and shapes directly on disk.
            with zipfile.ZipFile(str(npz_path), "r") as zf:
                self.assertTrue(all(zi.compress_type == zipfile.ZIP_STORED for zi in zf.infolist()))
            with np.load(str(npz_path), allow_pickle=False) as raw:
                self.assertEqual(raw["epochs"].dtype, np.int32)
                self.assertEqual(raw["epochs"].shape, (6,))
                for g in mh.EVAL_GROUPS:
                    nm, ny = splits[g]["n_members"], splits[g]["n_years"]
                    self.assertEqual(raw[f"{g}_members"].dtype, np.int32)
                    self.assertEqual(raw[f"{g}_local_rows"].dtype, np.int32)
                    self.assertEqual(raw[f"{g}_rows"].dtype, np.int32)
                    self.assertEqual(raw[f"{g}_truth"].dtype, np.float32)
                    self.assertEqual(raw[f"{g}_pred"].dtype, np.float32)
                    self.assertEqual(raw[f"{g}_truth"].shape, (nm, ny))
                    self.assertEqual(raw[f"{g}_pred"].shape, (6, nm, ny))

            loaded = mh.load_curves_npz(npz_path)
            self.assertEqual(loaded["epochs"], [4, 8, 12, 16, 20, 24])
            for g in mh.EVAL_GROUPS:
                self.assertEqual(loaded[f"{g}_members"], list(splits[g]["members"]))
                self.assertEqual(loaded[f"{g}_rows"], splits[g]["rows_2d"])

            # Non-finite payload rejected on write.
            bad_payload = deepcopy(sample_payload)
            bad_payload["member_val_pred"][0][0][0] = float("inf")
            with self.assertRaises(FloatingPointError):
                mh.atomic_save_curves_npz(base / "bad.npz", bad_payload)

            # Full 144-task real .npz summarize_runs end-to-end.
            runs_root = base / "runs_npz"
            runs_root.mkdir()
            _build_144_run_tree(runs_root, splits, disk_hash, real_npz=True)
            out_dir = base / "summary_npz"
            mh.summarize_runs(runs_root, out_dir, repo_root=REPO_ROOT, check_disk_hash=True)
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["curves.csv", "deltas.csv", "members.csv"])
            with (out_dir / "deltas.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 72)
            for row in rows:
                self.assertTrue(math.isfinite(float(row["delta_rmse"])))
                self.assertTrue(math.isfinite(float(row["delta_r"])))


# =========================================================================== 7. Torch+NumPy test
@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch and NumPy are required for backend tests")
class TestTorchBackendIsolationAndReload(unittest.TestCase):
    """Tests real LeadControlsBackend with fno_tf, drop_tf, ham30, RNG isolation, and reload."""

    def test_variants_eval_mode_rng_isolation_and_model_reload(self) -> None:
        import torch

        be = lc.LeadControlsBackend(repo_root=REPO_ROOT)
        be.configure_runtime(1, 42)
        gen = torch.Generator().manual_seed(2026)
        x_all = torch.randn(30, 3, 2, 24, 72, generator=gen, dtype=torch.float32)
        y_all = torch.randn(30, generator=gen, dtype=torch.float32)
        train_ds = (x_all[:8], y_all[:8], 8)
        eval_ds = (x_all[8:12], y_all[8:12], 4)

        for variant in mh.VARIANTS:
            be.configure_runtime(1, 42)
            random.seed(12345)
            m_unmon, _ = be.build_model(variant, 42)
            losses_unmon = be.fit_stage(
                model=m_unmon, dataset=train_ds, stage_name="train", epochs=2, lr=0.002,
                batch_size=4, weight_decay=0.0001, grad_clip=1.0, order_seed=42,
                checkpoint_epochs=(), on_checkpoint=None,
            )
            py_rand_unmon = random.random()

            seen_epochs: List[int] = []

            def cb(ep: int, net: Any) -> None:
                seen_epochs.append(ep)
                self.assertFalse(net.training)
                _ = be.predict(net, eval_ds, 4)
                # Deliberately perturb BOTH global torch and Python RNG to confirm restoration.
                _ = torch.randn(7)
                _ = random.random()

            be.configure_runtime(1, 42)
            random.seed(12345)
            m_mon, _ = be.build_model(variant, 42)
            losses_mon = be.fit_stage(
                model=m_mon, dataset=train_ds, stage_name="train", epochs=2, lr=0.002,
                batch_size=4, weight_decay=0.0001, grad_clip=1.0, order_seed=42,
                checkpoint_epochs=(1, 2), on_checkpoint=cb,
            )
            py_rand_mon = random.random()

            self.assertEqual(seen_epochs, [1, 2])
            self.assertEqual(losses_unmon, losses_mon)
            self.assertEqual(py_rand_unmon, py_rand_mon)
            for k, v in m_unmon.state_dict().items():
                self.assertTrue(torch.equal(v, m_mon.state_dict()[k]), f"{variant}: param {k} differed")

            # Verify atomic_save_model freezes model and reloads cleanly with identical predictions.
            with tempfile.TemporaryDirectory() as tmpdir:
                mpath = Path(tmpdir) / "model.pt"
                mh.atomic_save_model(m_mon, mpath)
                self.assertFalse(m_mon.training)
                self.assertTrue(all(not p.requires_grad for p in m_mon.parameters()))

                reloaded, _ = be.build_model(variant, 99)
                reloaded.load_state_dict(_load_state_dict(mpath))
                self.assertEqual(be.predict(m_mon, eval_ds, 4), be.predict(reloaded, eval_ds, 4))


# =========================================================================== 8. Torch+NumPy+SciPy
@unittest.skipUnless(
    HAS_TORCH and HAS_NUMPY and HAS_SCIPY,
    "PyTorch, NumPy, and SciPy are required for synthetic CMIP5-only NetCDF integration test",
)
class TestCMIP5OnlyNetCDFEndToEnd(unittest.TestCase):
    """End-to-end run_task on synthetic CMIP5-only NetCDF files (NO SODA or GODAS present)."""

    def test_run_task_succeeds_with_cmip5_only_files_no_soda_no_godas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            out_root = root / "runs"
            data_dir.mkdir()
            # 3 members x 10 rows = 30 rows; 3-row gap (3,4,5) keeps 45-lead physical separation.
            _write_cmip5_only_nc(data_dir, n_rows=30, seed=7)
            self.assertEqual(
                sorted(p.name for p in data_dir.iterdir()),
                sorted([train_grid.SOURCES["CMIP5"]["input"], train_grid.SOURCES["CMIP5"]["label"]]),
            )

            patched_sources = dict(train_grid.SOURCES)
            patched_sources["CMIP5"] = dict(train_grid.SOURCES["CMIP5"], rows=30, segment=10)
            patched_mh = {
                "CMIP5_N_MEMBERS": 3,
                "CMIP5_MEMBER_ROWS": 10,
                "HELD_OUT_MEMBERS": (3,),
                "TRAIN_MEMBERS": (1, 2),
                "TRAIN_LOCAL_ROWS": (0, 1, 2),
                "GAP_LOCAL_ROWS": (3, 4, 5),
                "TIME_VAL_LOCAL_ROWS": (6, 7, 8, 9),
                "TRAIN_MON_LOCAL_ROWS": (0, 1),
                "MEMBER_VAL_LOCAL_ROWS": (0, 1, 2),
                "MEMBER_LATE_LOCAL_ROWS": (6, 7, 8, 9),
                "EPOCHS": 4,
                "CHECKPOINT_EPOCHS": (2, 4),
                "BATCH_SIZE": 4,
                "EVAL_BATCH_SIZE": 4,
            }
            tid = mh.encode_task("drop_tf", 7, 12, 42)
            with mock.patch.dict(train_grid.SOURCES, patched_sources), mock.patch.multiple(mh, **patched_mh):
                rec = mh.run_task(tid, out_root, data_dir, threads=1)

            rd = out_root / "drop_tf" / "L07-M12-S42"
            self.assertEqual(rec["status"], "completed")
            self.assertEqual(rec["source"], "CMIP5")
            self.assertEqual(rec["n_train"], 6)
            self.assertEqual(
                rec["n_eval"],
                {"train_mon": 4, "time_val": 8, "member_val": 3, "member_late": 4},
            )
            self.assertEqual(rec["split"]["min_physical_month_gap"], 38)
            self.assertTrue((rd / "run.json").is_file())
            self.assertTrue((rd / "model.pt").is_file())
            self.assertTrue((rd / "curves.npz").is_file())
            self.assertFalse((rd / "failed.json").exists())

            curves = mh.load_curves_npz(rd / "curves.npz")
            self.assertEqual(curves["epochs"], [2, 4])
            self.assertEqual(len(curves["member_val_pred"]), 2)
            self.assertEqual(len(curves["member_val_pred"][0]), 1)
            self.assertEqual(len(curves["member_val_pred"][0][0]), 3)
            sd = _load_state_dict(rd / "model.pt")
            self.assertGreater(len(sd), 0)


if __name__ == "__main__":
    unittest.main()
