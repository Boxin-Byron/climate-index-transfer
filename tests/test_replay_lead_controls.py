"""Unit and synthetic end-to-end tests for validation/replay_lead_controls.py.

Python 3.9 compatible unittest suite using synthetic CPU data only. Pure-stdlib
contract tests always run; NumPy/SciPy/PyTorch end-to-end tests skip cleanly if
those packages are unavailable.
"""

import ast
from contextlib import redirect_stderr, redirect_stdout
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_lead_controls as replay  # noqa: E402

try:
    import numpy as np  # type: ignore
    from scipy.io import netcdf_file  # type: ignore
    import torch  # type: ignore
    HAS_STACK = True
except Exception:
    np = None  # type: ignore
    netcdf_file = None  # type: ignore
    torch = None  # type: ignore
    HAS_STACK = False


def _run_main_captured(argv: Sequence[str]) -> Tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = replay.main(list(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _sample_controls_manifest(task: replay.TaskSpec, cmip_rows_n: int = 420) -> Dict[str, Any]:
    cal = replay.calendar_spec(task.lead, task.month)
    return {
        "schema_version": "lead_controls_v1",
        "status": "completed",
        "smoke": False,
        "variant": task.variant,
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "months": 3,
        "target_months": cal["target_months"],
        "input_slice": cal["input_slice"],
        "label_kind": "3mv",
        "train_label_source": "archive_3mv",
        "godas_label_file": replay.LABEL_FILES["GODAS"],
        "n_train": {"CMIP5": replay.CMIP5_ROWS, "SODA": replay.SODA_ROWS},
        "n_eval": replay.GODAS_EVAL_ROWS,
        "parameters": replay.EXPECTED_PARAMS[str(task.variant)],
        "pre_epochs": 24,
        "ft_epochs": 10,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "train_mse": {"pre": [0.4] * 24, "post": [0.2] * 10},
        "final_train_mse": {"pre": 0.4, "post": 0.2},
        "pretrain_curves": {
            "file": "pretrain_curves.npz",
            "epochs": list(replay.CHECKPOINT_EPOCHS),
            "soda_n": replay.SODA_ROWS,
            "cmip5_subset_n": cmip_rows_n,
            "cmip5_monitor_per_member": replay.CMIP5_PER_MEMBER,
            "soda_mse": [0.5] * 6,
            "soda_rmse": [0.7] * 6,
            "soda_r": [0.5] * 6,
            "cmip5_subset_mse": [0.5] * 6,
            "cmip5_subset_rmse": [0.7] * 6,
            "cmip5_subset_r": [0.5] * 6,
        },
        "weights": {"pre": "pre.pt", "post": "post.pt"},
        "weights_saved_before_eval": True,
        "predictions_file": "predictions.csv",
    }


def _sample_transfer_manifest(task: replay.TaskSpec) -> Dict[str, Any]:
    cal = replay.calendar_spec(task.lead, task.month)
    hex0 = "0" * 64
    return {
        "schema_version": "transfer_curve_v1",
        "status": "completed",
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "spatial": "fno",
        "temporal": "transformer",
        "months": 3,
        "target_months": cal["target_months"],
        "input_slice": cal["input_slice"],
        "label_kind": "3mv",
        "split": {
            "train_years": [1873, 1946],
            "gap_years": [1947, 1949],
            "val_years": [1950, 1972],
            "n_train": 74,
            "n_gap": 3,
            "n_val": 23,
        },
        "godas_accessed": False,
        "checkpoints": list(replay.TRANSFER_CHECKPOINTS),
        "total_epochs": 20,
        "lr": 0.0005,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "batch_size": 20,
        "order_seed": task.seed + 1,
        "parameters": replay.TRANSFER_PARAMS,
        "train_mse": [0.3] * 20,
        "weights": {ck: ck + ".pt" for ck in replay.TRANSFER_CKPT_KEYS},
        "weights_sha256": {ck + ".pt": hex0 for ck in replay.TRANSFER_CKPT_KEYS},
        "predictions": {"train": "train_predictions.csv", "val": "val_predictions.csv"},
        "predictions_sha256": {"train_predictions.csv": hex0, "val_predictions.csv": hex0},
        "checkpoint_metrics": {
            ck: {"train_rmse": 0.5, "train_r": 0.6, "val_rmse": 0.6, "val_r": 0.5}
            for ck in replay.TRANSFER_CKPT_KEYS
        },
    }


class TestReplayContractStdlib(unittest.TestCase):
    """Pure-stdlib tests covering AST isolation, sharding, calendar, CLI, and manifests."""

    def test_ast_import_isolation_and_no_glob(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_lead_controls.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(src_path))

        # Top-level imports must be stdlib-only.
        allowed_top = {
            "argparse", "csv", "hashlib", "json", "math", "os", "pathlib", "re", "sys", "typing",
        }
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed_top)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                self.assertIn(str(node.module).split(".")[0], allowed_top)

        # Entire module: forbid scripts/indices/validation/glob and restrict repo imports.
        forbidden_roots = {"scripts", "indices", "validation", "glob"}
        allowed_repo_mods = {"models.lead_controls", "models.factorial"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, forbidden_roots)
                    if root == "models":
                        self.assertIn(alias.name, allowed_repo_mods)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                root = mod.split(".")[0]
                self.assertNotIn(root, forbidden_roots)
                if root == "models":
                    self.assertIn(mod, allowed_repo_mods)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("glob", "rglob"))
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, ("glob", "rglob"))

        for forbidden_substr in ("C:\\Users", "/home/", "/Users/"):
            self.assertNotIn(forbidden_substr, text)

    def test_expected_task_sets_and_sharding(self) -> None:
        ctrl = replay.expected_tasks("controls")
        self.assertEqual(len(ctrl), 1260)
        self.assertEqual(len({t.run_rel for t in ctrl}), 1260)
        self.assertEqual(ctrl[0].run_rel, "ham30/L03-M01-S42")
        self.assertEqual(ctrl[0].task_id, ((3 - 1) * 12 + 0) * 3 + 0)
        self.assertEqual(ctrl[-1].run_rel, "early_fno/L23-M12-S44")
        self.assertEqual(ctrl[-1].task_id, 827)

        tr = replay.expected_tasks("transfer")
        self.assertEqual(len(tr), 792)
        self.assertEqual(len({t.run_rel for t in tr}), 792)
        self.assertTrue(all(t.variant is None for t in tr))
        self.assertEqual([t.task_id for t in tr], list(range(36, 828)))

        with self.assertRaises(ValueError):
            replay.expected_tasks("other")

        for tasks, parts in ((ctrl, 7), (ctrl, 11), (tr, 8)):
            seen: List[str] = []
            for p in range(parts):
                seen.extend(t.run_rel for t in replay.shard_tasks(tasks, p, parts))
            self.assertEqual(len(seen), len(tasks))
            self.assertEqual(set(seen), {t.run_rel for t in tasks})

        for bad_part, bad_parts in ((0, 0), (-1, 2), (2, 2), (True, 2), (0, True), (1500, 2000)):
            with self.assertRaises(ValueError):
                replay.shard_tasks(ctrl, bad_part, bad_parts)

    def test_calendar_and_soda_zero_leakage(self) -> None:
        self.assertEqual(replay.calendar_spec(2, 1)["input_slice"], [21, 24])
        self.assertEqual(replay.calendar_spec(2, 1)["target_months"], [1, 2, 3])
        self.assertEqual(replay.calendar_spec(23, 1)["input_slice"], [0, 3])
        self.assertEqual(replay.calendar_spec(7, 12)["input_slice"], [27, 30])
        self.assertEqual(replay.calendar_spec(7, 12)["target_months"], [12, 1, 2])
        self.assertEqual(replay.calendar_spec(23, 12)["input_slice"], [11, 14])

        for lead in range(2, 24):
            for month in range(1, 13):
                spec = replay.calendar_spec(lead, month)
                s0, s1 = spec["input_slice"]
                self.assertEqual(s1 - s0, 3)
                self.assertGreaterEqual(s0, 0)
                self.assertLessEqual(s1, 36)
                replay.verify_soda_no_overlap(lead, month)

        for bad_l, bad_m in ((1, 1), (24, 1), (3, 0), (3, 13), (True, 1)):
            with self.assertRaises(ValueError):
                replay.calendar_spec(bad_l, bad_m)

    def test_manifest_rejections_and_strict_json(self) -> None:
        c_task = replay.expected_tasks("controls")[0]
        c_cal = replay.calendar_spec(c_task.lead, c_task.month)
        base_c = _sample_controls_manifest(c_task)
        replay.validate_controls_manifest(base_c, c_task, c_cal, 420)

        bad_controls = [
            {"smoke": True},
            {"pre_epochs": 1},
            {"n_eval": 8},
            {"task_id": c_task.task_id + 1},
            {"variant": "cnn_tf"},
            {"months": 6},
            {"input_slice": [c_cal["input_slice"][0] + 1, c_cal["input_slice"][1] + 1]},
            {"target_months": [2, 3, 4]},
            {"weights_saved_before_eval": False},
            {"n_train": {"CMIP5": 8, "SODA": 8}},
        ]
        for patch_d in bad_controls:
            mut = dict(base_c, **patch_d)
            with self.assertRaises(ValueError):
                replay.validate_controls_manifest(mut, c_task, c_cal, 420)

        t_task = replay.expected_tasks("transfer")[0]
        t_cal = replay.calendar_spec(t_task.lead, t_task.month)
        base_t = _sample_transfer_manifest(t_task)
        replay.validate_transfer_manifest(base_t, t_task, t_cal)

        bad_transfer = [
            {"godas_accessed": True},
            {"smoke": True},
            {"spatial": "cnn"},
            {"temporal": "lstm"},
            {"task_id": t_task.task_id + 1},
            {"input_slice": [20, 23]},
            {"target_months": [2, 3, 4]},
            {"split": dict(base_t["split"], n_gap=0)},
            {"weights_sha256": {ck + ".pt": "nothex" for ck in replay.TRANSFER_CKPT_KEYS}},
        ]
        for patch_d in bad_transfer:
            mut = dict(base_t, **patch_d)
            with self.assertRaises(ValueError):
                replay.validate_transfer_manifest(mut, t_task, t_cal)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            for raw in ("{\"a\": NaN}", "{\"a\": Infinity}", "{\"a\": -Infinity}", "[1, 2]", ""):
                p.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    replay.load_json_strict(p)

    def test_out_no_overwrite_archive_guard_and_sanitize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "existing_out"
            existing.mkdir()
            marker = existing / "keep.txt"
            marker.write_text("untouched", encoding="utf-8")

            rc, _, err = _run_main_captured([
                "--kind", "transfer", "--runs-root", str(root), "--data", str(root),
                "--out", str(existing),
            ])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", err)
            self.assertEqual(marker.read_text(encoding="utf-8"), "untouched")
            self.assertFalse((existing / "summary.json").exists())

            # Archive guard rejects paths inside <repo_root>/results.
            with self.assertRaises(ValueError):
                replay.validate_out_dir(root / "results" / "audit_out", repo_root=root)
            with self.assertRaises(ValueError):
                replay.validate_out_dir(REPO_ROOT / "results" / "sub")

            # Invalid CLI args (negative/NaN atol, bad shard) must not create --out.
            fresh = root / "fresh_out"
            for bad_args in (
                ["--atol=-1e-5"],
                ["--atol", "nan"],
                ["--part", "2", "--parts", "2"],
            ):
                rc, _, _ = _run_main_captured([
                    "--kind", "transfer", "--runs-root", str(root), "--data", str(root),
                    "--out", str(fresh),
                ] + bad_args)
                self.assertEqual(rc, 1)
                self.assertFalse(fresh.exists())

        msg = replay.sanitize_message(
            "Error at C:\\temp\\alice\\secret\\file.pt and /opt/bob/data/x.nc and ~/priv/a "
            "for ham30/L03-M01-S42"
        )
        self.assertNotIn("alice", msg)
        self.assertNotIn("bob", msg)
        self.assertNotIn("priv", msg)
        self.assertIn("<path>", msg)
        self.assertIn("ham30/L03-M01-S42", msg)


def _write_input_nc(path: Path, channels: Tuple[str, str], n_rows: int, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 0.5, size=(n_rows, 36, 2, 24, 72)).astype(np.float32)
    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("t", n_rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
        ds.createVariable("lat", "i", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.int32)
        ds.createVariable("lon", "i", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.int32)
        for ci, ch in enumerate(channels):
            ds.createVariable(ch, "f", ("t", "lev", "lat", "lon"))[:] = data[:, :, ci]
    return data


def _write_label_nc(path: Path, n_rows: int, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    labels = rng.normal(0.0, 0.8, size=(n_rows, 12)).astype(np.float32)
    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("t", n_rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
        ds.createVariable("pr", "f", ("t", "lev", "lat", "lon"))[:] = labels[:, :, None, None]
    return labels


def _infer(model: Any, x_np: Any) -> Any:
    x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    outs = []
    model.eval()
    with torch.inference_mode():
        for a in range(0, int(x.shape[0]), replay.BATCH_SIZE):
            outs.append(model(x[a:a + replay.BATCH_SIZE]).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs)


def _write_csv(path: Path, header: Sequence[str], years: Sequence[int], cols: Dict[str, Any]) -> str:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(header))
        for i, y in enumerate(years):
            w.writerow([str(y)] + [repr(float(cols[k][i])) for k in header[1:]])
    return sha256(path.read_bytes()).hexdigest()


def _build_controls_run(
    runs_root: Path,
    task: replay.TaskSpec,
    godas_x: Any,
    godas_y: Any,
    soda_x: Any,
    soda_y: Any,
    cmip_x: Any,
    cmip_y: Any,
    cmip_rows: Sequence[int],
    *,
    input_shift: int = 0,
    truth_col_shift: int = 0,
) -> Path:
    from models.lead_controls import make_model

    cal = replay.calendar_spec(task.lead, task.month)
    s0, s1 = cal["input_slice"][0] + input_shift, cal["input_slice"][1] + input_shift
    col = cal["col"]
    t_col = (col + truth_col_shift) % 12

    rd = runs_root / task.run_rel
    rd.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(task.seed)
    pre_m = make_model(str(task.variant)).eval()
    torch.manual_seed(task.seed + 100)
    post_m = make_model(str(task.variant)).eval()
    torch.save(pre_m.state_dict(), str(rd / "pre.pt"))
    torch.save(post_m.state_dict(), str(rd / "post.pt"))

    _write_csv(
        rd / "predictions.csv",
        ("year", "truth", "pre", "post"),
        replay.GODAS_YEARS,
        {
            "truth": godas_y[:, t_col].astype(np.float64),
            "pre": _infer(pre_m, godas_x[:, s0:s1]),
            "post": _infer(post_m, godas_x[:, s0:s1]),
        },
    )

    s_truth = soda_y[:, t_col].astype(np.float32)
    c_truth = cmip_y[:, t_col].astype(np.float32)
    s_last = _infer(pre_m, soda_x[:, s0:s1]).astype(np.float32)
    c_last = _infer(pre_m, cmip_x[:, s0:s1]).astype(np.float32)
    n_ck = len(replay.CHECKPOINT_EPOCHS)
    s_pred = np.stack([s_last * (0.5 + 0.1 * i) if i < n_ck - 1 else s_last for i in range(n_ck)], axis=0)
    c_pred = np.stack([c_last * (0.5 + 0.1 * i) if i < n_ck - 1 else c_last for i in range(n_ck)], axis=0)
    np.savez(
        str(rd / "pretrain_curves.npz"),
        epochs=np.asarray(replay.CHECKPOINT_EPOCHS, dtype=np.int32),
        soda_rows=np.arange(replay.SODA_ROWS, dtype=np.int32),
        soda_truth=s_truth,
        soda_pred=s_pred,
        cmip5_rows=np.asarray(cmip_rows, dtype=np.int32),
        cmip5_truth=c_truth,
        cmip5_pred=c_pred,
    )

    s_ms = [replay.compute_metrics_1d(s_pred[i], s_truth) for i in range(n_ck)]
    c_ms = [replay.compute_metrics_1d(c_pred[i], c_truth) for i in range(n_ck)]
    manifest = _sample_controls_manifest(task, cmip_rows_n=len(cmip_rows))
    manifest["pretrain_curves"].update({
        "soda_mse": [m["mse"] for m in s_ms],
        "soda_rmse": [m["rmse"] for m in s_ms],
        "soda_r": [m["r"] for m in s_ms],
        "cmip5_subset_mse": [m["mse"] for m in c_ms],
        "cmip5_subset_rmse": [m["rmse"] for m in c_ms],
        "cmip5_subset_r": [m["r"] for m in c_ms],
    })
    (rd / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rd


def _build_transfer_run(runs_root: Path, task: replay.TaskSpec, soda_x: Any, soda_y: Any) -> Path:
    from models.factorial import SeasonalForecaster

    cal = replay.calendar_spec(task.lead, task.month)
    s0, s1, col = cal["input_slice"][0], cal["input_slice"][1], cal["col"]
    rd = runs_root / task.run_rel
    rd.mkdir(parents=True, exist_ok=True)

    x_tr, x_va = soda_x[list(replay.TRAIN_ROWS), s0:s1], soda_x[list(replay.VAL_ROWS), s0:s1]
    y_tr = soda_y[list(replay.TRAIN_ROWS), col].astype(np.float64)
    y_va = soda_y[list(replay.VAL_ROWS), col].astype(np.float64)

    tr_cols: Dict[str, Any] = {"truth": y_tr}
    va_cols: Dict[str, Any] = {"truth": y_va}
    w_sha: Dict[str, str] = {}
    ckpt_metrics: Dict[str, Dict[str, Any]] = {}
    for i, ck in enumerate(replay.TRANSFER_CKPT_KEYS):
        torch.manual_seed(task.seed + i * 17)
        model = SeasonalForecaster("fno", "transformer", months=3).eval()
        wp = rd / (ck + ".pt")
        torch.save(model.state_dict(), str(wp))
        w_sha[ck + ".pt"] = sha256(wp.read_bytes()).hexdigest()
        tr_cols[ck] = _infer(model, x_tr)
        va_cols[ck] = _infer(model, x_va)
        m_tr = replay.compute_metrics_1d(tr_cols[ck], y_tr)
        m_va = replay.compute_metrics_1d(va_cols[ck], y_va)
        ckpt_metrics[ck] = {
            "train_rmse": m_tr["rmse"], "train_r": m_tr["r"],
            "val_rmse": m_va["rmse"], "val_r": m_va["r"],
        }

    header = ("year", "truth") + replay.TRANSFER_CKPT_KEYS
    tr_sha = _write_csv(rd / "train_predictions.csv", header, replay.TRAIN_YEARS, tr_cols)
    va_sha = _write_csv(rd / "val_predictions.csv", header, replay.VAL_YEARS, va_cols)

    manifest = _sample_transfer_manifest(task)
    manifest["weights_sha256"] = w_sha
    manifest["predictions_sha256"] = {"train_predictions.csv": tr_sha, "val_predictions.csv": va_sha}
    manifest["checkpoint_metrics"] = ckpt_metrics
    (rd / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rd


@unittest.skipUnless(HAS_STACK, "requires numpy, scipy, and torch")
class TestReplayEndToEndSynthetic(unittest.TestCase):
    """CPU synthetic NetCDF + PyTorch end-to-end positive and negative audit tests."""

    _tmp_ctx: Any = None
    data_full: Path = Path()
    data_soda_only: Path = Path()
    soda_x: Any = None
    soda_y: Any = None
    godas_x_eval: Any = None
    godas_y_eval: Any = None
    cmip_x_mon: Any = None
    cmip_y_mon: Any = None
    cmip_rows: List[int] = [0, 1, 3, 4]

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        cls._tmp_ctx = tempfile.TemporaryDirectory()
        base = Path(cls._tmp_ctx.name)
        cls.data_full = base / "data_full"
        cls.data_soda_only = base / "data_soda_only"
        cls.data_full.mkdir()
        cls.data_soda_only.mkdir()

        cls.soda_x = _write_input_nc(cls.data_full / replay.INPUT_FILES["SODA"], ("sst", "t300"), 100, 11)
        cls.soda_y = _write_label_nc(cls.data_full / replay.LABEL_FILES["SODA"], 100, 12)
        # Copy SODA into soda-only directory (strictly NO GODAS or CMIP5 files present).
        for fn in (replay.INPUT_FILES["SODA"], replay.LABEL_FILES["SODA"]):
            (cls.data_soda_only / fn).write_bytes((cls.data_full / fn).read_bytes())

        gx = _write_input_nc(cls.data_full / replay.INPUT_FILES["GODAS"], ("sst", "t300"), 36, 21)
        gy = _write_label_nc(cls.data_full / replay.LABEL_FILES["GODAS"], 36, 22)
        cls.godas_x_eval = gx[2:36]
        cls.godas_y_eval = gy[2:36]

        cx = _write_input_nc(cls.data_full / replay.INPUT_FILES["CMIP5"], ("sst1", "t300"), 6, 31)
        cy = _write_label_nc(cls.data_full / replay.LABEL_FILES["CMIP5"], 6, 32)
        cls.cmip_x_mon = cx[cls.cmip_rows]
        cls.cmip_y_mon = cy[cls.cmip_rows]

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()

    def _cmip_patch(self) -> Any:
        return mock.patch.multiple(replay, CMIP5_ROWS=6, CMIP5_SEGMENT=3, CMIP5_PER_MEMBER=2)

    def test_controls_pass_all_five_variants(self) -> None:
        # --parts 252 --part 0 selects indices 0, 252, 504, 756, 1008: one task of each variant.
        with self._cmip_patch(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root, out_dir = root / "runs", root / "audit_out"
            shard = replay.shard_tasks(replay.expected_tasks("controls"), 0, 252)
            self.assertEqual([t.variant for t in shard], list(replay.CONTROLS_VARIANTS))
            for task in shard:
                _build_controls_run(
                    runs_root, task, self.godas_x_eval, self.godas_y_eval,
                    self.soda_x, self.soda_y, self.cmip_x_mon, self.cmip_y_mon, self.cmip_rows,
                )
            rc, out, _ = _run_main_captured([
                "--kind", "controls", "--runs-root", str(runs_root), "--data", str(self.data_full),
                "--part", "0", "--parts", "252", "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0, msg=out)
            self.assertIn("PASS:", out)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            failures = json.loads((out_dir / "failures.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["passed_tasks"], 5)
            self.assertEqual(summary["failed_tasks"], 0)
            self.assertEqual(summary["weights_replayed"], 10)
            self.assertTrue(summary["godas_loaded"])
            self.assertLessEqual(summary["max_deviations"]["overall_pred"], 2e-5)
            self.assertEqual(failures, [])

    def test_transfer_pass_without_godas_files(self) -> None:
        # --parts 396 --part 0 selects L02-M01-S42 and L13-M01-S42; --data has SODA ONLY (no GODAS).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root, out_dir = root / "runs", root / "audit_out"
            shard = replay.shard_tasks(replay.expected_tasks("transfer"), 0, 396)
            self.assertEqual(len(shard), 2)
            for task in shard:
                _build_transfer_run(runs_root, task, self.soda_x, self.soda_y)
            rc, out, _ = _run_main_captured([
                "--kind", "transfer", "--runs-root", str(runs_root), "--data", str(self.data_soda_only),
                "--part", "0", "--parts", "396", "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0, msg=out)
            self.assertIn("PASS:", out)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            failures = json.loads((out_dir / "failures.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertIs(summary["godas_loaded"], False)
            self.assertEqual(summary["passed_tasks"], 2)
            self.assertEqual(summary["weights_replayed"], 12)
            self.assertLessEqual(summary["max_deviations"]["overall_pred"], 2e-5)
            self.assertEqual(failures, [])

    def test_controls_negative_rejections(self) -> None:
        task0 = replay.shard_tasks(replay.expected_tasks("controls"), 0, 1260)[0]

        def run_single(mutate_fn: Any, *, input_shift: int = 0, truth_col_shift: int = 0) -> Tuple[int, Dict[str, Any], List[Dict[str, Any]]]:
            with self._cmip_patch(), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                runs_root, out_dir = root / "runs", root / "audit_out"
                rd = _build_controls_run(
                    runs_root, task0, self.godas_x_eval, self.godas_y_eval,
                    self.soda_x, self.soda_y, self.cmip_x_mon, self.cmip_y_mon, self.cmip_rows,
                    input_shift=input_shift, truth_col_shift=truth_col_shift,
                )
                if mutate_fn is not None:
                    mutate_fn(rd)
                rc, _, _ = _run_main_captured([
                    "--kind", "controls", "--runs-root", str(runs_root), "--data", str(self.data_full),
                    "--part", "0", "--parts", "1260", "--out", str(out_dir),
                ])
                return (
                    rc,
                    json.loads((out_dir / "summary.json").read_text(encoding="utf-8")),
                    json.loads((out_dir / "failures.json").read_text(encoding="utf-8")),
                )

        # 1) Smoke run rejected
        def _smoke(rd: Path) -> None:
            d = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            d["smoke"] = True
            (rd / "run.json").write_text(json.dumps(d), encoding="utf-8")

        # 2) Wrong task_id rejected
        def _wrong_id(rd: Path) -> None:
            d = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            d["task_id"] = task0.task_id + 1
            (rd / "run.json").write_text(json.dumps(d), encoding="utf-8")

        # 3) NaN weight pollution rejected
        def _nan_weight(rd: Path) -> None:
            sd = torch.load(str(rd / "pre.pt"), map_location="cpu", weights_only=True)
            k0 = next(iter(sd.keys()))
            t = sd[k0].clone()
            t.reshape(-1)[0] = float("nan")
            sd[k0] = t
            torch.save(sd, str(rd / "pre.pt"))

        # 4) Wrong-architecture state_dict rejected
        def _wrong_arch(rd: Path) -> None:
            from models.lead_controls import make_model
            torch.save(make_model("cnn_tf").state_dict(), str(rd / "post.pt"))

        # 4b) Non-mapping weight payload rejected
        def _non_mapping_pt(rd: Path) -> None:
            torch.save([1, 2, 3], str(rd / "pre.pt"))

        # 5) Drifted predictions > 2e-5 rejected
        def _drift_pred(rd: Path) -> None:
            with (rd / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            rows[1][3] = repr(float(rows[1][3]) + 5e-4)
            with (rd / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)

        # 6) failed.json present rejected
        def _failed_json(rd: Path) -> None:
            (rd / "failed.json").write_text("{\"status\": \"failed\"}", encoding="utf-8")

        # 7) Missing .pt rejected
        def _missing_pt(rd: Path) -> None:
            (rd / "post.pt").unlink()

        # 8) Missing pretrain_curves.npz rejected
        def _missing_npz(rd: Path) -> None:
            (rd / "pretrain_curves.npz").unlink()

        # 9) pretrain_curves.npz last-step SODA mismatch (metrics updated so ONLY weight replay catches it)
        def _curve_last_mismatch(rd: Path) -> None:
            with np.load(str(rd / "pretrain_curves.npz"), allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in z.files}
            arrs["soda_pred"][-1, 0] += np.float32(5e-4)
            np.savez(str(rd / "pretrain_curves.npz"), **arrs)
            d = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            m = replay.compute_metrics_1d(arrs["soda_pred"][-1], arrs["soda_truth"])
            d["pretrain_curves"]["soda_mse"][-1] = m["mse"]
            d["pretrain_curves"]["soda_rmse"][-1] = m["rmse"]
            d["pretrain_curves"]["soda_r"][-1] = m["r"]
            (rd / "run.json").write_text(json.dumps(d), encoding="utf-8")

        # 9b) pretrain_curves.npz last-step CMIP5 mismatch (metrics updated so ONLY weight replay catches it)
        def _curve_cmip5_last_mismatch(rd: Path) -> None:
            with np.load(str(rd / "pretrain_curves.npz"), allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in z.files}
            arrs["cmip5_pred"][-1, 0] += np.float32(5e-4)
            np.savez(str(rd / "pretrain_curves.npz"), **arrs)
            d = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            m = replay.compute_metrics_1d(arrs["cmip5_pred"][-1], arrs["cmip5_truth"])
            d["pretrain_curves"]["cmip5_subset_mse"][-1] = m["mse"]
            d["pretrain_curves"]["cmip5_subset_rmse"][-1] = m["rmse"]
            d["pretrain_curves"]["cmip5_subset_r"][-1] = m["r"]
            (rd / "run.json").write_text(json.dumps(d), encoding="utf-8")

        for name, fn in (
            ("smoke", _smoke), ("wrong_id", _wrong_id), ("nan_weight", _nan_weight),
            ("wrong_arch", _wrong_arch), ("non_mapping_pt", _non_mapping_pt),
            ("drift_pred", _drift_pred), ("failed_json", _failed_json),
            ("missing_pt", _missing_pt), ("missing_npz", _missing_npz),
            ("curve_last_mismatch", _curve_last_mismatch),
            ("curve_cmip5_last_mismatch", _curve_cmip5_last_mismatch),
        ):
            rc, summary, failures = run_single(fn)
            self.assertEqual(rc, 1, msg=name)
            self.assertEqual(summary["status"], "FAIL", msg=name)
            self.assertEqual(summary["failed_tasks"], 1, msg=name)
            self.assertEqual(failures[0]["task"], task0.run_rel, msg=name)

        # 10) Off-by-one shifted truth & off-by-one shifted input window
        for lbl, kw in (("shifted_truth", {"truth_col_shift": 1}), ("shifted_input", {"input_shift": 1})):
            rc, summary, failures = run_single(None, **kw)
            self.assertEqual(rc, 1, msg=lbl)
            self.assertEqual(summary["status"], "FAIL", msg=lbl)
            self.assertEqual(len(failures), 1, msg=lbl)

    def test_transfer_negative_complex_nan_drift_and_shard_continuation(self) -> None:
        # Shard of 2 transfer tasks: corrupt task 0 (complex NaN in FNO weight), leave task 1 valid.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root, out_dir = root / "runs", root / "audit_out"
            shard = replay.shard_tasks(replay.expected_tasks("transfer"), 0, 396)
            rd0 = _build_transfer_run(runs_root, shard[0], self.soda_x, self.soda_y)
            _build_transfer_run(runs_root, shard[1], self.soda_x, self.soda_y)

            # Inject NaN into complex imag part of FNO SpectralConv2d weight & update sha256 so loader catches it.
            sd = torch.load(str(rd0 / "ep10.pt"), map_location="cpu", weights_only=True)
            ckey = next(k for k, v in sd.items() if v.is_complex())
            t = sd[ckey].clone()
            t.reshape(-1)[0] = torch.complex(torch.tensor(0.0), torch.tensor(float("nan")))
            sd[ckey] = t
            torch.save(sd, str(rd0 / "ep10.pt"))
            d = json.loads((rd0 / "run.json").read_text(encoding="utf-8"))
            d["weights_sha256"]["ep10.pt"] = sha256((rd0 / "ep10.pt").read_bytes()).hexdigest()
            (rd0 / "run.json").write_text(json.dumps(d), encoding="utf-8")

            rc, _, _ = _run_main_captured([
                "--kind", "transfer", "--runs-root", str(runs_root), "--data", str(self.data_soda_only),
                "--part", "0", "--parts", "396", "--out", str(out_dir),
            ])
            self.assertEqual(rc, 1)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            failures = json.loads((out_dir / "failures.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "FAIL")
            self.assertIs(summary["godas_loaded"], False)
            self.assertEqual(summary["checked_tasks"], 2)
            self.assertEqual(summary["passed_tasks"], 1)
            self.assertEqual(summary["failed_tasks"], 1)
            self.assertEqual(failures[0]["task"], shard[0].run_rel)
            self.assertIn("non-finite", failures[0]["error"])

        # Also test drifted val_predictions.csv with updated sha256 & metrics -> caught by replay.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root, out_dir = root / "runs", root / "audit_out"
            task0 = replay.shard_tasks(replay.expected_tasks("transfer"), 0, 792)[0]
            rd = _build_transfer_run(runs_root, task0, self.soda_x, self.soda_y)
            with (rd / "val_predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            rows[1][2] = repr(float(rows[1][2]) + 5e-4)  # ep00 val prediction
            with (rd / "val_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)
            d = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            d["predictions_sha256"]["val_predictions.csv"] = sha256((rd / "val_predictions.csv").read_bytes()).hexdigest()
            va_t = [float(r[1]) for r in rows[1:]]
            va_p = [float(r[2]) for r in rows[1:]]
            m = replay.compute_metrics_1d(va_p, va_t)
            d["checkpoint_metrics"]["ep00"]["val_rmse"] = m["rmse"]
            d["checkpoint_metrics"]["ep00"]["val_r"] = m["r"]
            (rd / "run.json").write_text(json.dumps(d), encoding="utf-8")

            rc, _, _ = _run_main_captured([
                "--kind", "transfer", "--runs-root", str(runs_root), "--data", str(self.data_soda_only),
                "--part", "0", "--parts", "792", "--out", str(out_dir),
            ])
            self.assertEqual(rc, 1)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertGreater(summary["max_deviations"]["overall_pred"], 2e-5)


if __name__ == "__main__":
    unittest.main()
