"""Unit and lightweight synthetic E2E tests for validation/replay_size.py.

Python 3.9 compatible unittest suite using pure synthetic data only. Pure-stdlib
contract tests always run; NumPy/SciPy/PyTorch end-to-end tests skip via
unittest.SkipTest if those packages are unavailable.
"""
import ast
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_lead_controls as rlc  # noqa: E402
from validation import replay_size as replay  # noqa: E402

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

SMALL_CELLS: Tuple[Tuple[int, int], ...] = ((15, 4), (21, 12))
SMALL_SEEDS: Tuple[int, ...] = (42,)


def _run_main(argv: Sequence[str]) -> Tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = replay.main(list(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _sample_manifest(task: replay.SizeTask, hex_char: str = "a") -> Dict[str, Any]:
    h = hex_char * 64
    return {
        "schema_version": "size_control_v1",
        "status": "completed",
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "season": replay.SEASONS[task.month],
        "seed": task.seed,
        "smoke": False,
        "months": 3,
        "variant": "fno_tf",
        "parameters": 75155,
        "pre_epochs": 24,
        "pre_ckpt_epoch": 8,
        "ft_epochs": 10,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "n_eval": 34,
        "train_mse": {"pre": [0.4] * 24, "ft08": [0.2] * 10, "ft24": [0.15] * 10},
        "weights": {s: "%s.pt" % s for s in replay.STAGES},
        "weight_sha256": {s: h for s in replay.STAGES},
        "weights_saved_before_eval": True,
        "predictions_file": "predictions.npz",
        "output_sha256": {"predictions.npz": h},
        "code_sha256": {rel: h for rel in replay.CODE_FILES},
    }


def _snapshot_tree(root: Path) -> Tuple[List[str], Dict[str, Tuple[int, str]]]:
    dirs: List[str] = []
    files: Dict[str, Tuple[int, str]] = {}
    for dirpath, dirnames, filenames in os.walk(str(root)):
        dirnames.sort()
        base = Path(dirpath)
        for dname in dirnames:
            dirs.append(str((base / dname).relative_to(root)))
        for fname in sorted(filenames):
            fp = base / fname
            raw = fp.read_bytes()
            files[str(fp.relative_to(root))] = (len(raw), sha256(raw).hexdigest())
    return sorted(dirs), files


class TestReplaySizeStdlib(unittest.TestCase):
    """Pure-stdlib contract tests: AST isolation, tasks, manifests, dirs, CLI."""

    def test_ast_isolation_read_only_and_no_user_paths(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_size.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(src_path))

        allowed_top_std = {"argparse", "json", "math", "pathlib", "sys", "typing"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed_top_std)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                root = mod.split(".")[0]
                if root == "validation":
                    self.assertEqual(mod, "validation")
                    self.assertEqual([a.name for a in node.names], ["replay_lead_controls"])
                else:
                    self.assertIn(root, allowed_top_std)

        forbidden_roots = {"scripts", "indices", "glob"}
        forbidden_writes = {
            "write_text", "write_bytes", "mkdir", "unlink", "rename",
            "replace", "save", "savez", "atomic_write_json", "open",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_roots)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                self.assertNotIn(mod.split(".")[0], forbidden_roots)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("glob", "rglob"))
                self.assertNotIn(node.attr, forbidden_writes)
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, ("glob", "rglob"))
                self.assertNotIn(node.id, forbidden_writes)

        # Build user-directory path tokens dynamically so test source stays free of them.
        for tok in ("C:" + "\\" + "Users", "/" + "home" + "/", "/" + "Users" + "/"):
            self.assertNotIn(tok, text)

    def test_expected_tasks_160_and_encode_task(self) -> None:
        tasks = replay.expected_tasks()
        self.assertEqual(len(tasks), 160)
        self.assertEqual([t.task_id for t in tasks], list(range(160)))
        self.assertEqual(len({t.run_rel for t in tasks}), 160)
        self.assertEqual(tasks[0], replay.SizeTask(0, 15, 4, 42, "L15-M04-S42"))
        self.assertEqual(tasks[3], replay.SizeTask(3, 21, 12, 42, "L21-M12-S42"))
        self.assertEqual(tasks[4], replay.SizeTask(4, 15, 4, 43, "L15-M04-S43"))
        self.assertEqual(tasks[-1], replay.SizeTask(159, 21, 12, 81, "L21-M12-S81"))

        for task in tasks:
            self.assertEqual(replay.encode_task(task.lead, task.month, task.seed), task.task_id)

        bad_coords: Sequence[Tuple[Any, Any, Any]] = (
            (15, 1, 42), (18, 4, 42), (15, 4, 41), (15, 4, 82),
            (True, 4, 42), (15, True, 42), (15, 4, False), (15.0, 4, 42),
        )
        for lead, month, seed in bad_coords:
            with self.assertRaises(ValueError):
                replay.encode_task(lead, month, seed)

    def test_manifest_valid_and_rejections(self) -> None:
        task = replay.expected_tasks()[0]
        base = _sample_manifest(task)
        replay.validate_manifest(base, task)
        replay.validate_manifest(dict(base, error=None), task)

        self.assertTrue(replay._is_hex64("a" * 64))
        self.assertFalse(replay._is_hex64("a" * 64 + "\n"))

        bad_patches: Sequence[Dict[str, Any]] = (
            {"schema_version": "other_v1"},
            {"status": "running"},
            {"smoke": True},
            {"error": "boom"},
            {"variant": "cnn_tf"},
            {"season": "DJF"},
            {"weights_saved_before_eval": False},
            {"predictions_file": "predictions.csv"},
            {"weights": {"pre08": "pre08.pt"}},
            {"task_id": 1},
            {"task_id": False},
            {"lead": 21},
            {"month": 12},
            {"seed": 43},
            {"months": True},
            {"parameters": 43165},
            {"pre_epochs": 1},
            {"pre_ckpt_epoch": 4},
            {"ft_epochs": 5},
            {"pre_batch_size": 64},
            {"ft_batch_size": 10},
            {"n_eval": 30},
            {"pre_lr": 0.001},
            {"ft_lr": float("nan")},
            {"weight_decay": 0.0},
            {"grad_clip": True},
            {"n_train": {"CMIP5": 2961, "SODA": 99}},
            {"n_train": {"CMIP5": 2961, "SODA": 100, "GODAS": 34}},
            {"train_mse": {"pre": [0.4] * 23, "ft08": [0.2] * 10, "ft24": [0.2] * 10}},
            {"train_mse": {"pre": [0.4] * 24, "ft08": [-0.1] + [0.2] * 9, "ft24": [0.2] * 10}},
            {"train_mse": {"pre": [0.4] * 24, "ft08": [0.2] * 10, "ft24": [True] + [0.2] * 9}},
            {"weight_sha256": {s: "Z" * 64 for s in replay.STAGES}},
            {"output_sha256": {"predictions.npz": "short"}},
            {"code_sha256": {"scripts/size_control.py": "a" * 64}},
            {"code_sha256": dict(base["code_sha256"], **{"scripts/size_control.py": "a" * 64 + "\n"})},
        )
        for patch_d in bad_patches:
            with self.assertRaises(ValueError, msg=repr(patch_d)):
                replay.validate_manifest(dict(base, **patch_d), task)

    def test_directory_completeness_and_ignored_dirs(self) -> None:
        with mock.patch.multiple(replay, CELLS=SMALL_CELLS, SEEDS=SMALL_SEEDS):
            tasks = replay.expected_tasks()
            with tempfile.TemporaryDirectory() as tmp:
                runs = Path(tmp) / "runs"
                runs.mkdir()
                for t in tasks:
                    (runs / t.run_rel).mkdir()

                # Valid base + logs/ and smoke/ directories ignored.
                replay.check_runs_root(runs, tasks)
                (runs / "logs").mkdir()
                (runs / "smoke").mkdir()
                replay.check_runs_root(runs, tasks)

                # Regular file named logs or smoke must NOT be ignored.
                (runs / "logs").rmdir()
                (runs / "logs").write_text("not a dir", encoding="utf-8")
                with self.assertRaises(ValueError):
                    replay.check_runs_root(runs, tasks)
                (runs / "logs").unlink()

                # Extra unexpected directory rejected.
                (runs / "extra_dir").mkdir()
                with self.assertRaises(ValueError):
                    replay.check_runs_root(runs, tasks)
                (runs / "extra_dir").rmdir()

                # failed.json inside a run directory rejected.
                failed = runs / tasks[0].run_rel / "failed.json"
                failed.write_text("{}", encoding="utf-8")
                with self.assertRaises(ValueError):
                    replay.check_runs_root(runs, tasks)
                failed.unlink()

                # Expected task name as regular file instead of directory rejected.
                (runs / tasks[0].run_rel).rmdir()
                (runs / tasks[0].run_rel).write_text("file", encoding="utf-8")
                with self.assertRaises(ValueError):
                    replay.check_runs_root(runs, tasks)
                (runs / tasks[0].run_rel).unlink()

                # Missing expected directory rejected.
                with self.assertRaises(ValueError):
                    replay.check_runs_root(runs, tasks)

    def test_cli_invalid_atol_and_missing_runs_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "no_such_dir"
            for argv in (
                ["--runs-root", str(missing), "--data", str(tmp), "--atol=-1e-5"],
                ["--runs-root", str(missing), "--data", str(tmp), "--atol", "nan"],
                ["--runs-root", str(missing), "--data", str(tmp), "--atol", "inf"],
                ["--runs-root", str(missing), "--data", str(tmp)],
            ):
                rc, out, err = _run_main(argv)
                self.assertEqual(rc, 1, msg=argv)
                self.assertEqual(out, "")
                self.assertIn("FAIL:", err)

    def test_cli_stderr_path_sanitization(self) -> None:
        msg = "failed reading /opt/example/runs/secret.pt for L15-M04-S42"
        with mock.patch.object(replay, "verify_size_runs", side_effect=RuntimeError(msg)):
            rc, out, err = _run_main(["--runs-root", "runs/size-v1", "--data", "data"])
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("FAIL:", err)
        self.assertIn("<path>", err)
        self.assertIn("L15-M04-S42", err)
        self.assertNotIn("/opt/example", err)
        self.assertNotIn("secret.pt", err)


def _write_godas_input_nc(path: Path, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 0.5, size=(rlc.GODAS_ROWS, 36, 2, 24, 72)).astype(np.float32)
    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("t", rlc.GODAS_ROWS)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
        ds.createVariable("lat", "i", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.int32)
        ds.createVariable("lon", "i", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.int32)
        for ci, ch in enumerate(rlc.CHANNELS["GODAS"]):
            ds.createVariable(ch, "f", ("t", "lev", "lat", "lon"))[:] = data[:, :, ci]
    return data


def _write_godas_label_nc(path: Path, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    labels = rng.normal(0.0, 0.8, size=(rlc.GODAS_ROWS, 12)).astype(np.float32)
    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("t", rlc.GODAS_ROWS)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
        ds.createVariable("pr", "f", ("t", "lev", "lat", "lon"))[:] = labels[:, :, None, None]
    return labels


def _infer_cpu(model: Any, x_np: Any) -> Any:
    x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    outs = []
    model.eval()
    with torch.inference_mode():
        for a in range(0, int(x.shape[0]), rlc.BATCH_SIZE):
            outs.append(model(x[a:a + rlc.BATCH_SIZE]).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs)


def _build_size_run(
    runs_root: Path,
    task: replay.SizeTask,
    godas_x_eval: Any,
    godas_y_eval: Any,
    *,
    input_shift: int = 0,
) -> Path:
    from models.lead_controls import make_model

    cal = rlc.calendar_spec(task.lead, task.month)
    s0, s1 = cal["input_slice"][0] + input_shift, cal["input_slice"][1] + input_shift
    col = cal["col"]

    rd = runs_root / task.run_rel
    rd.mkdir(parents=True, exist_ok=True)
    x_in = godas_x_eval[:, s0:s1]
    arrays: Dict[str, Any] = {
        "years": np.asarray(rlc.GODAS_YEARS, dtype=np.int32),
        "truth": godas_y_eval[:, col].astype(np.float64),
    }
    w_sha: Dict[str, str] = {}
    for idx, stage in enumerate(replay.STAGES):
        torch.manual_seed(task.seed * 100 + task.task_id * 10 + idx)
        model = make_model("fno_tf").eval()
        wp = rd / replay.WEIGHT_FILENAMES[stage]
        torch.save(model.state_dict(), str(wp))
        w_sha[stage] = sha256(wp.read_bytes()).hexdigest()
        arrays[stage] = _infer_cpu(model, x_in)

    pp = rd / "predictions.npz"
    np.savez(str(pp), **arrays)
    manifest = _sample_manifest(task, hex_char="b")
    manifest["weight_sha256"] = w_sha
    manifest["output_sha256"] = {"predictions.npz": sha256(pp.read_bytes()).hexdigest()}
    (rd / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rd


class TestReplaySizeSynthetic(unittest.TestCase):
    """Lightweight synthetic E2E tests (2 tasks x 4 fno_tf weights = 8 weights)."""

    _tmp_ctx: Any = None
    data_dir: Path = Path()
    template_runs: Path = Path()
    godas_x_eval: Any = None
    godas_y_eval: Any = None
    tasks: List[replay.SizeTask] = []

    @classmethod
    def setUpClass(cls) -> None:
        if not HAS_STACK:
            raise unittest.SkipTest("requires numpy, scipy, and torch")
        torch.set_num_threads(1)
        cls._tmp_ctx = tempfile.TemporaryDirectory()
        base = Path(cls._tmp_ctx.name)
        cls.data_dir = base / "data_godas_only"
        cls.template_runs = base / "template_runs"
        cls.data_dir.mkdir()
        cls.template_runs.mkdir()

        gx = _write_godas_input_nc(cls.data_dir / rlc.INPUT_FILES["GODAS"], seed=101)
        gy = _write_godas_label_nc(cls.data_dir / rlc.LABEL_FILES["GODAS"], seed=102)
        cls.godas_x_eval = gx[rlc.GODAS_SKIP:rlc.GODAS_ROWS]
        cls.godas_y_eval = gy[rlc.GODAS_SKIP:rlc.GODAS_ROWS]

        with mock.patch.multiple(replay, CELLS=SMALL_CELLS, SEEDS=SMALL_SEEDS):
            cls.tasks = replay.expected_tasks()
            for task in cls.tasks:
                _build_size_run(cls.template_runs, task, cls.godas_x_eval, cls.godas_y_eval)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()

    def _run_with_mutation(self, mutate_fn: Any) -> Tuple[int, str, str]:
        with mock.patch.multiple(replay, CELLS=SMALL_CELLS, SEEDS=SMALL_SEEDS), tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            shutil.copytree(str(self.template_runs), str(runs_root))
            mutate_fn(runs_root)
            return _run_main(["--runs-root", str(runs_root), "--data", str(self.data_dir)])

    def test_e2e_pass_read_only_and_ignored_dirs(self) -> None:
        with mock.patch.multiple(replay, CELLS=SMALL_CELLS, SEEDS=SMALL_SEEDS), tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            shutil.copytree(str(self.template_runs), str(runs_root))
            (runs_root / "logs").mkdir()
            (runs_root / "logs" / "audit.log").write_text("ok", encoding="utf-8")
            (runs_root / "smoke").mkdir()
            (runs_root / "smoke" / "tmp.txt").write_text("smoke", encoding="utf-8")

            before_runs = _snapshot_tree(runs_root)
            before_data = _snapshot_tree(self.data_dir)
            rc, out, err = _run_main(["--runs-root", str(runs_root), "--data", str(self.data_dir)])

            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(err, "")
            self.assertIn("PASS:", out)
            for token in ("tasks=2", "weights=8", "max_truth=", "pre08=", "pre24=", "ft08=", "ft24="):
                self.assertIn(token, out)
            self.assertEqual(_snapshot_tree(runs_root), before_runs)
            self.assertEqual(_snapshot_tree(self.data_dir), before_data)

    def test_e2e_rejections(self) -> None:
        t0, t1 = self.tasks[0], self.tasks[1]

        def _update_npz_and_digest(rd: Path, edit_fn: Any) -> None:
            pp = rd / "predictions.npz"
            with np.load(str(pp), allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in z.files}
            edit_fn(arrs)
            np.savez(str(pp), **arrs)
            info = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            info["output_sha256"]["predictions.npz"] = sha256(pp.read_bytes()).hexdigest()
            (rd / "run.json").write_text(json.dumps(info), encoding="utf-8")

        def _failed_json(root: Path) -> None:
            (root / t0.run_rel / "failed.json").write_text("{\"status\": \"failed\"}", encoding="utf-8")

        def _missing_dir(root: Path) -> None:
            shutil.rmtree(str(root / t1.run_rel))

        def _extra_dir(root: Path) -> None:
            (root / "L15-M04-S99").mkdir()

        def _logs_regular_file(root: Path) -> None:
            (root / "logs").write_text("not a directory", encoding="utf-8")

        def _code_sha_mismatch(root: Path) -> None:
            p = root / t1.run_rel / "run.json"
            info = json.loads(p.read_text(encoding="utf-8"))
            info["code_sha256"]["scripts/size_control.py"] = "c" * 64
            p.write_text(json.dumps(info), encoding="utf-8")

        def _weight_sha_mismatch(root: Path) -> None:
            p = root / t0.run_rel / "run.json"
            info = json.loads(p.read_text(encoding="utf-8"))
            info["weight_sha256"]["pre24"] = "d" * 64
            p.write_text(json.dumps(info), encoding="utf-8")

        def _output_sha_mismatch(root: Path) -> None:
            p = root / t0.run_rel / "run.json"
            info = json.loads(p.read_text(encoding="utf-8"))
            info["output_sha256"]["predictions.npz"] = "e" * 64
            p.write_text(json.dumps(info), encoding="utf-8")

        def _bad_years(root: Path) -> None:
            _update_npz_and_digest(root / t0.run_rel, lambda a: a.__setitem__("years", a["years"] + 1))

        def _missing_npz_key(root: Path) -> None:
            _update_npz_and_digest(root / t0.run_rel, lambda a: a.pop("ft08"))

        def _truth_drift(root: Path) -> None:
            def _edit(a: Dict[str, Any]) -> None:
                a["truth"][0] += 5e-4
            _update_npz_and_digest(root / t0.run_rel, _edit)

        def _pre08_drift(root: Path) -> None:
            def _edit(a: Dict[str, Any]) -> None:
                a["pre08"][0] += 5e-4
            _update_npz_and_digest(root / t0.run_rel, _edit)

        def _ft24_drift(root: Path) -> None:
            def _edit(a: Dict[str, Any]) -> None:
                a["ft24"][0] += 5e-4
            _update_npz_and_digest(root / t1.run_rel, _edit)

        def _complex_nan_weight(root: Path) -> None:
            rd = root / t0.run_rel
            wp = rd / "ft08.pt"
            sd = torch.load(str(wp), map_location="cpu", weights_only=True)
            ckey = next(k for k, v in sd.items() if v.is_complex())
            t = sd[ckey].clone()
            zero = torch.zeros((), dtype=t.real.dtype)
            nan = torch.tensor(float("nan"), dtype=t.real.dtype)
            t.reshape(-1)[0] = torch.complex(zero, nan)
            sd[ckey] = t
            torch.save(sd, str(wp))
            info = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            info["weight_sha256"]["ft08"] = sha256(wp.read_bytes()).hexdigest()
            (rd / "run.json").write_text(json.dumps(info), encoding="utf-8")

        cases = (
            ("failed_json", _failed_json, "failed.json"),
            ("missing_dir", _missing_dir, "missing"),
            ("extra_dir", _extra_dir, "extra"),
            ("logs_regular_file", _logs_regular_file, "extra"),
            ("code_sha_mismatch", _code_sha_mismatch, "code_sha256"),
            ("weight_sha_mismatch", _weight_sha_mismatch, "sha256"),
            ("output_sha_mismatch", _output_sha_mismatch, "sha256"),
            ("bad_years", _bad_years, "years"),
            ("missing_npz_key", _missing_npz_key, "keys"),
            ("truth_drift", _truth_drift, "truth"),
            ("pre08_drift", _pre08_drift, "pre08"),
            ("ft24_drift", _ft24_drift, "ft24"),
            ("complex_nan_weight", _complex_nan_weight, "non-finite"),
        )
        for name, fn, expected_substr in cases:
            rc, out, err = self._run_with_mutation(fn)
            self.assertEqual(rc, 1, msg=name)
            self.assertEqual(out, "", msg=name)
            self.assertIn("FAIL:", err, msg=name)
            self.assertIn(expected_substr, err, msg="%s: %s" % (name, err))

    def test_e2e_reject_shifted_godas_input_window(self) -> None:
        with mock.patch.multiple(replay, CELLS=SMALL_CELLS, SEEDS=SMALL_SEEDS), tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            _build_size_run(runs_root, self.tasks[0], self.godas_x_eval, self.godas_y_eval, input_shift=1)
            _build_size_run(runs_root, self.tasks[1], self.godas_x_eval, self.godas_y_eval, input_shift=0)
            rc, out, err = _run_main(["--runs-root", str(runs_root), "--data", str(self.data_dir)])
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("FAIL:", err)
            self.assertIn("replay mismatch", err)


if __name__ == "__main__":
    unittest.main()
