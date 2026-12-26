"""Unit and synthetic E2E tests for validation/replay_duration.py.

Python 3.9 compatible unittest suite using pure synthetic data only.
- Pure-stdlib contract tests always run (no NumPy/SciPy/Torch required).
- Synthetic NumPy stats tests skip via unittest.SkipTest if NumPy is absent.
- Synthetic Torch+SciPy+NumPy weight-replay tests skip via unittest.SkipTest
  if those dependencies are absent.
"""
import ast
from contextlib import redirect_stderr, redirect_stdout
import csv
from hashlib import sha256
import io
import json
import math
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

from validation import replay_duration as replay  # noqa: E402
from validation import replay_lead_controls as rlc  # noqa: E402

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except Exception:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    from scipy.io import netcdf_file  # type: ignore
    import torch  # type: ignore
    HAS_FULL_STACK = HAS_NUMPY
except Exception:
    netcdf_file = None  # type: ignore
    torch = None  # type: ignore
    HAS_FULL_STACK = False

SMALL_WEIGHT_LEADS: Tuple[int, ...] = (13, 15)
SMALL_WEIGHT_MONTHS: Tuple[int, ...] = (1,)
SMALL_WEIGHT_SEEDS: Tuple[int, ...] = (42,)


def _run_main(argv: Sequence[str]) -> Tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = replay.main(list(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _sample_manifest(task: replay.DurationTask, hex_char: str = "a") -> Dict[str, Any]:
    h = hex_char * 64
    stages = replay.expected_stages(task.lead)
    is_new84 = task.lead in replay.NEW84_LEADS
    drop_ep = 24 if is_new84 else 8
    mse: Dict[str, List[float]] = {
        "plain_pre": [0.40 - 0.01 * i for i in range(8)],
        "drop_pre": [0.42 - 0.005 * i for i in range(drop_ep)],
        "plain08_ft": [0.20] * 10,
        "drop08_ft": [0.19] * 10,
    }
    if is_new84:
        mse["drop24_ft"] = [0.18] * 10
    return {
        "schema_version": "duration_v1",
        "status": "completed",
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "season": replay.SEASONS[task.month - 1],
        "seed": task.seed,
        "parameters": 75155,
        "months": 3,
        "n_eval": 34,
        "ft_epochs": 10,
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "threads": 1,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "pre_epochs": {"plain": 8, "drop": drop_ep},
        "train_mse": mse,
        "weights": {st: "%s.pt" % st for st in stages},
        "weight_sha256": {st: h for st in stages},
        "weights_saved_before_eval": True,
        "output_sha256": {"predictions.npz": h},
        "code_sha256": {rel: h for rel in replay.REQUIRED_CODE_FILES},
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


class TestReplayDurationStdlib(unittest.TestCase):
    """Pure-stdlib contract tests: AST isolation, tasks, manifests, scopes, CLI."""

    def test_ast_isolation_read_only_and_no_user_paths(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_duration.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(src_path))

        allowed_top_std = {"argparse", "json", "math", "pathlib", "sys", "typing"}
        allowed_top_val = {"replay_lead_controls", "replay_size"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed_top_std)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                root = mod.split(".")[0]
                if root == "validation":
                    self.assertEqual(mod, "validation")
                    for alias in node.names:
                        self.assertIn(alias.name, allowed_top_val)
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

        # Build user-path tokens dynamically so test source stays free of them.
        for tok in ("C:" + "\\" + "Users", "/" + "home" + "/", "/" + "Users" + "/"):
            self.assertNotIn(tok, text)

    def test_task_geometry_sharding_and_calendar(self) -> None:
        tasks = replay.expected_tasks()
        self.assertEqual(len(tasks), 396)
        self.assertEqual([t.task_id for t in tasks], list(range(432, 828)))
        self.assertEqual(len({t.run_rel for t in tasks}), 396)
        self.assertEqual(tasks[0], replay.DurationTask(432, 13, 1, 42, "L13-M01-S42"))
        self.assertEqual(tasks[-1], replay.DurationTask(827, 23, 12, 44, "L23-M12-S44"))

        total_weights = sum(len(replay.expected_stages(t.lead)) for t in tasks)
        self.assertEqual(total_weights, 2088)
        match_tasks = [t for t in tasks if t.lead in replay.MATCH48_LEADS]
        new_tasks = [t for t in tasks if t.lead in replay.NEW84_LEADS]
        self.assertEqual(len(match_tasks), 144)
        self.assertEqual(len(new_tasks), 252)
        self.assertEqual(len(match_tasks) * 4 + len(new_tasks) * 6, 2088)

        for bad_lead in (12, 24, 0, True, False, 13.0):
            with self.assertRaises(ValueError):
                replay.expected_stages(bad_lead)  # type: ignore[arg-type]

        for parts in (1, 2, 7, 11, 16):
            seen: List[int] = []
            for part in range(parts):
                shard = rlc.shard_tasks(tasks, part, parts)
                seen.extend(t.task_id for t in shard)
            self.assertEqual(len(seen), 396)
            self.assertEqual(sorted(seen), list(range(432, 828)))

        for lead in replay.LEADS:
            for month in replay.MONTHS:
                cal = replay.calendar_spec(lead, month)
                s0, s1 = cal["input_slice"]
                self.assertEqual(s0, 23 - lead + (month - 1))
                self.assertEqual(s1, s0 + 3)
                self.assertTrue(0 <= s0 < s1 <= 36)
                self.assertEqual((24 + (month - 1) + 1) - (s1 - 1), lead)
                self.assertEqual(cal["col"], month - 1)

        for bad_l, bad_m in ((12, 1), (24, 1), (13, 0), (13, 13), (True, 1), (13, True)):
            with self.assertRaises(ValueError):
                replay.calendar_spec(bad_l, bad_m)  # type: ignore[arg-type]

    def test_manifest_valid_and_rejections(self) -> None:
        tasks = replay.expected_tasks()
        t_new84 = next(t for t in tasks if t.lead == 13 and t.month == 1 and t.seed == 42)
        t_match48 = next(t for t in tasks if t.lead == 15 and t.month == 4 and t.seed == 43)

        m_new84 = _sample_manifest(t_new84)
        m_match48 = _sample_manifest(t_match48)
        replay.validate_manifest(m_new84, t_new84)
        replay.validate_manifest(m_match48, t_match48)

        # Extra harmless keys and valid optional fields are accepted.
        cal = replay.calendar_spec(t_new84.lead, t_new84.month)
        extra_ok = dict(
            m_new84,
            elapsed_seconds=12.5,
            slurm_job_id="99999",
            versions={"python": "3.9"},
            predictions_file="predictions.npz",
            input_slice=cal["input_slice"],
            target_months=cal["target_months"],
            smoke=False,
            synthetic=False,
            error=None,
            code_sha256=dict(m_new84["code_sha256"], **{"scripts/score_duration.py": "b" * 64}),
        )
        replay.validate_manifest(extra_ok, t_new84)

        bad_new84: Sequence[Dict[str, Any]] = (
            {"schema_version": "other_v1"},
            {"status": "running"},
            {"season": "DJF"},
            {"weights_saved_before_eval": False},
            {"weights_saved_before_eval": 1},
            {"smoke": True},
            {"synthetic": True},
            {"error": "boom"},
            {"predictions_file": "predictions.csv"},
            {"input_slice": [0, 3]},
            {"target_months": [4, 5, 6]},
            {"task_id": 433},
            {"task_id": True},
            {"lead": 14},
            {"month": True},
            {"seed": 43},
            {"parameters": 43165},
            {"months": True},
            {"n_eval": 30},
            {"ft_epochs": 5},
            {"pre_batch_size": 64},
            {"ft_batch_size": 10},
            {"threads": 2},
            {"threads": True},
            {"pre_lr": 0.001},
            {"ft_lr": float("nan")},
            {"weight_decay": 0.0},
            {"grad_clip": True},
            {"n_train": {"CMIP5": 2961, "SODA": 99}},
            {"n_train": {"CMIP5": 2961, "SODA": 100, "GODAS": 34}},
            {"pre_epochs": {"plain": 8, "drop": 8}},
            {"pre_epochs": {"plain": True, "drop": 24}},
            {"train_mse": dict(m_new84["train_mse"], drop_pre=[0.3] * 8)},
            {"train_mse": {k: v for k, v in m_new84["train_mse"].items() if k != "drop24_ft"}},
            {"train_mse": dict(m_new84["train_mse"], plain08_ft=[-0.1] + [0.2] * 9)},
            {"train_mse": dict(m_new84["train_mse"], drop08_ft=[True] + [0.2] * 9)},
            {"weights": {st: "%s.pt" % st for st in replay.BASE_STAGES}},
            {"weight_sha256": {st: "Z" * 64 for st in replay.expected_stages(t_new84.lead)}},
            {"output_sha256": {"predictions.npz": "short"}},
            {"output_sha256": {"predictions.npz": "a" * 64, "extra": "a" * 64}},
            {"code_sha256": {"scripts/train_duration.py": "a" * 64}},
            {"code_sha256": dict(m_new84["code_sha256"], **{"scripts/train_duration.py": "a" * 64 + "\n"})},
            {"code_sha256": dict(m_new84["code_sha256"], **{" ": "a" * 64})},
        )
        for patch_d in bad_new84:
            with self.assertRaises(ValueError, msg=repr(patch_d)):
                replay.validate_manifest(dict(m_new84, **patch_d), t_new84)

        # MATCH48-specific rejections: drop pre_epochs=24 or extra drop24_ft/weights.
        bad_match48: Sequence[Dict[str, Any]] = (
            {"pre_epochs": {"plain": 8, "drop": 24}},
            {"train_mse": dict(m_match48["train_mse"], drop24_ft=[0.2] * 10)},
            {"weights": {st: "%s.pt" % st for st in replay.ALL_STAGES}},
            {"weight_sha256": {st: "a" * 64 for st in replay.ALL_STAGES}},
        )
        for patch_d in bad_match48:
            with self.assertRaises(ValueError, msg=repr(patch_d)):
                replay.validate_manifest(dict(m_match48, **patch_d), t_match48)

    def test_scope_geometry_and_paired_contrasts(self) -> None:
        scopes = replay.build_scopes()
        self.assertEqual(len(scopes), 17)
        smap = {name: idx for name, idx in scopes}
        want_counts = {
            "ALL": 132, "OTHER128": 128, "NEW84": 84, "MATCH48": 48,
            "L13-18": 72, "L19-23": 60,
        }
        for L in replay.LEADS:
            want_counts["L%02d" % L] = 12
        self.assertEqual({k: len(v) for k, v in smap.items()}, want_counts)

        # Verify OTHER128 excludes the exact 4 SIZE_CELLS.
        excluded = set(smap["ALL"]) - set(smap["OTHER128"])
        want_excl = {(L - 13) * 12 + (M - 1) for L, M in replay.SIZE_CELLS}
        self.assertEqual(excluded, want_excl)

        # Disjoint unions.
        self.assertEqual(set(smap["NEW84"]) & set(smap["MATCH48"]), set())
        self.assertEqual(set(smap["NEW84"]) | set(smap["MATCH48"]), set(smap["ALL"]))
        self.assertEqual(set(smap["L13-18"]) & set(smap["L19-23"]), set())
        self.assertEqual(set(smap["L13-18"]) | set(smap["L19-23"]), set(smap["ALL"]))

        # Paired contrasts: 15 ordered pairs + 1 interaction = 16 -> 272 total keys.
        contrasts = replay.build_paired_contrasts()
        self.assertEqual(len(contrasts), 16)
        self.assertEqual(len(set(contrasts)), 16)
        self.assertEqual(contrasts[0], ("drop08", "plain08"))
        self.assertEqual(contrasts[14], ("xro_early", "ham"))
        self.assertEqual(contrasts[15], ("drop08-plain08", "drop24-plain24"))
        self.assertEqual(len(scopes) * len(contrasts), 272)

    def test_check_runs_root_and_cli_validation(self) -> None:
        tasks = [
            replay.DurationTask(432, 13, 1, 42, "L13-M01-S42"),
            replay.DurationTask(504, 15, 1, 42, "L15-M01-S42"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            runs.mkdir()
            for t in tasks:
                (runs / t.run_rel).mkdir()
            replay.check_runs_root(runs, tasks)
            (runs / "logs").mkdir()
            (runs / "smoke").mkdir()
            replay.check_runs_root(runs, tasks)

            # Regular file named logs must be rejected.
            (runs / "logs").rmdir()
            (runs / "logs").write_text("file", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.check_runs_root(runs, tasks)
            (runs / "logs").unlink()

            # failed.json must be rejected.
            failed = runs / tasks[0].run_rel / "failed.json"
            failed.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.check_runs_root(runs, tasks)
            failed.unlink()

            # Missing dir rejected.
            (runs / tasks[1].run_rel).rmdir()
            with self.assertRaises(ValueError):
                replay.check_runs_root(runs, tasks)

            # CLI bad args.
            for argv in (
                ["--kind", "weights", "--runs-root", str(runs), "--atol=-1e-5"],
                ["--kind", "weights", "--runs-root", str(runs), "--atol", "nan"],
                ["--kind", "weights", "--runs-root", str(runs), "--part", "-1", "--parts", "2"],
                ["--kind", "weights", "--runs-root", str(runs), "--part", "2", "--parts", "2"],
                ["--kind", "weights", "--runs-root", str(runs), "--parts", "0"],
                ["--kind", "stats", "--part", "0", "--parts", "2"],
                ["--kind", "stats", "--part", "1", "--parts", "1"],
            ):
                rc, out, err = _run_main(argv)
                self.assertEqual(rc, 1, msg=argv)
                self.assertEqual(out, "")
                self.assertIn("FAIL:", err)

        # Stderr path sanitization.
        secret_err = "cannot read /opt/private/secret/file.pt for L13-M01-S42"
        with mock.patch.object(replay, "verify_weights", side_effect=RuntimeError(secret_err)):
            rc, out, err = _run_main(["--kind", "weights"])
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("FAIL:", err)
        self.assertIn("<path>", err)
        self.assertIn("L13-M01-S42", err)
        self.assertNotIn("/opt/private", err)
        self.assertNotIn("file.pt", err)


# --------------------------------------------------------------------------- Synthetic NumPy stats tests
def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(header))
        for row in rows:
            w.writerow(list(row))


def _fmt_num(val: float) -> str:
    return "" if math.isnan(float(val)) else "%.12g" % float(val)


class TestReplayDurationStatsSynthetic(unittest.TestCase):
    """Full 396-task synthetic E2E tests for --kind stats (small draws=40)."""

    _tmp_ctx: Any = None
    base: Path = Path()
    runs_root: Path = Path()
    original_dir: Path = Path()
    controls_dir: Path = Path()
    size_dir: Path = Path()
    grid_path: Path = Path()
    anchored_dir: Path = Path()
    horizon_dir: Path = Path()
    scores_dir: Path = Path()
    draws: int = 40
    block: int = 3
    boot_seed: int = 20261225
    chunk: int = 16
    seed_series: Dict[Tuple[str, str], Any] = {}
    ens_series: Dict[Tuple[str, str], Any] = {}
    grid_truth: Any = None

    @classmethod
    def setUpClass(cls) -> None:
        if not HAS_NUMPY:
            raise unittest.SkipTest("requires numpy")
        from validation import audit_budget_stats as abs_mod

        cls._tmp_ctx = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp_ctx.name)
        cls.runs_root = cls.base / "duration-v1"
        cls.original_dir = cls.base / "lead-v1"
        cls.controls_dir = cls.base / "controls-v1"
        cls.size_dir = cls.base / "size-v1"
        cls.grid_path = cls.base / "grid.npz"
        cls.anchored_dir = cls.base / "anchored-v1"
        cls.horizon_dir = cls.base / "horizon-v1"
        cls.scores_dir = cls.base / "scores"
        for d in (cls.runs_root, cls.original_dir, cls.controls_dir / "drop_tf",
                  cls.size_dir, cls.anchored_dir / "labels", cls.horizon_dir / "xro", cls.scores_dir):
            d.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(20261226)
        n_l, n_m, n_s, n_y = 11, 12, 3, 34
        truth_full = rng.normal(0.0, 1.0, size=(23, 12, n_y)).astype(np.float64)
        ham_full = truth_full * 0.55 + rng.normal(0.0, 0.70, size=(23, 12, n_y))
        cls.grid_truth = truth_full[12:23]

        def _make_seeds(scale: float, noise: float) -> Any:
            base = cls.grid_truth[:, :, None, :] * scale
            return (base + rng.normal(0.0, noise, size=(n_l, n_m, n_s, n_y))).astype(np.float64)

        drop08_pre = _make_seeds(0.65, 0.62)
        drop08_ft = _make_seeds(0.72, 0.50)
        plain08_pre = _make_seeds(0.60, 0.68)
        plain08_ft = _make_seeds(0.66, 0.58)
        drop24_pre = _make_seeds(0.62, 0.64)
        drop24_ft = _make_seeds(0.68, 0.56)
        plain24_pre = _make_seeds(0.55, 0.74)
        plain24_ft = _make_seeds(0.58, 0.66)
        xro_early = _make_seeds(0.70, 0.54)

        post_full = rng.normal(0.0, 0.6, size=(23, 12, n_y)).astype(np.float64)
        post_full[12:23] = plain24_ft.mean(axis=2)
        np.savez(str(cls.grid_path), truth=truth_full, ham=ham_full, post=post_full)

        years_i32 = np.asarray(rlc.GODAS_YEARS, dtype=np.int32)
        years_list = list(rlc.GODAS_YEARS)

        # Populate duration-v1 (396 tasks) + lead-v1 (396 tasks) + controls-v1/drop_tf (144 tasks).
        for task in replay.expected_tasks():
            li, mi, si = task.lead - 13, task.month - 1, replay.SEEDS.index(task.seed)
            t_vec = cls.grid_truth[li, mi]
            stages = replay.expected_stages(task.lead)

            # 1) duration-v1
            rd = cls.runs_root / task.run_rel
            rd.mkdir()
            w_sha: Dict[str, str] = {}
            for st in stages:
                wp = rd / ("%s.pt" % st)
                wp.write_bytes(("w:%s:%s" % (task.run_rel, st)).encode("ascii"))
                w_sha[st] = sha256(wp.read_bytes()).hexdigest()
            npz_map: Dict[str, Any] = {
                "years": years_i32,
                "truth": t_vec,
                "plain08_pre": plain08_pre[li, mi, si],
                "plain08_ft": plain08_ft[li, mi, si],
                "drop08_pre": drop08_pre[li, mi, si],
                "drop08_ft": drop08_ft[li, mi, si],
            }
            if task.lead in replay.NEW84_LEADS:
                npz_map["drop24_pre"] = drop24_pre[li, mi, si]
                npz_map["drop24_ft"] = drop24_ft[li, mi, si]
            pp = rd / "predictions.npz"
            np.savez(str(pp), **npz_map)
            manifest = _sample_manifest(task, hex_char="c")
            manifest["weight_sha256"] = w_sha
            manifest["output_sha256"] = {"predictions.npz": sha256(pp.read_bytes()).hexdigest()}
            (rd / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

            # 2) lead-v1 (plain24)
            od = cls.original_dir / task.run_rel
            od.mkdir()
            orig_pre24 = list(manifest["train_mse"]["plain_pre"]) + [0.30] * 16
            (od / "run.json").write_text(json.dumps({
                "schema_version": "grid_v1", "status": "completed", "smoke": False,
                "lead": task.lead, "month": task.month, "seed": task.seed, "task_id": task.task_id,
                "train_mse": {"pre": orig_pre24, "post": [0.2] * 10},
            }), encoding="utf-8")
            _write_csv(
                od / "predictions.csv",
                ("year", "truth", "pre", "post", "scratch"),
                [
                    (years_list[k], "%.12g" % t_vec[k], "%.12g" % plain24_pre[li, mi, si, k],
                     "%.12g" % plain24_ft[li, mi, si, k], "%.12g" % (plain24_ft[li, mi, si, k] + 0.1))
                    for k in range(n_y)
                ],
            )

            # 3) controls-v1/drop_tf (MATCH48 only)
            if task.lead in replay.MATCH48_LEADS:
                cd = cls.controls_dir / "drop_tf" / task.run_rel
                cd.mkdir()
                ctrl_pre24 = list(manifest["train_mse"]["drop_pre"]) + [0.31] * 16
                (cd / "run.json").write_text(json.dumps({
                    "schema_version": "lead_controls_v1", "status": "completed", "smoke": False,
                    "variant": "drop_tf", "lead": task.lead, "month": task.month,
                    "seed": task.seed, "task_id": task.task_id,
                    "train_mse": {"pre": ctrl_pre24, "post": [0.2] * 10},
                }), encoding="utf-8")
                _write_csv(
                    cd / "predictions.csv",
                    ("year", "truth", "pre", "post"),
                    [
                        (years_list[k], "%.12g" % t_vec[k], "%.12g" % drop24_pre[li, mi, si, k],
                         "%.12g" % drop24_ft[li, mi, si, k])
                        for k in range(n_y)
                    ],
                )

        # 4) size-v1 (12 tasks)
        for L, M in replay.SIZE_CELLS:
            for S in replay.SEEDS:
                li, mi, si = L - 13, M - 1, replay.SEEDS.index(S)
                sd = cls.size_dir / ("L%02d-M%02d-S%d" % (L, M, S))
                sd.mkdir()
                np.savez(
                    str(sd / "predictions.npz"),
                    years=years_i32,
                    truth=cls.grid_truth[li, mi],
                    pre08=plain08_pre[li, mi, si],
                    pre24=plain24_pre[li, mi, si],
                    ft08=plain08_ft[li, mi, si],
                    ft24=plain24_ft[li, mi, si],
                )

        # 5) horizon-v1/xro/S{42,43,44} + anchored-v1/labels/S{42,43,44}
        for si, S in enumerate(replay.SEEDS):
            hd = cls.horizon_dir / "xro" / ("S%d" % S)
            hd.mkdir()
            hpre = hd / "pre.pt"
            hpre.write_bytes(("horizon-xro-pre-S%d" % S).encode("ascii"))
            h_pre_sha = sha256(hpre.read_bytes()).hexdigest()
            hrj = hd / "run.json"
            hrj.write_text(json.dumps({
                "schema_version": "horizon_v1",
                "variant": "xro",
                "seed": S,
                "status": "completed",
                "smoke": False,
                "sha256": {"weights": {"pre.pt": h_pre_sha}},
            }), encoding="utf-8")
            h_run_sha = sha256(hrj.read_bytes()).hexdigest()

            ad = cls.anchored_dir / "labels" / ("S%d" % S)
            ad.mkdir()
            anc_truth64 = truth_full[1:23].astype(np.float64)
            anc_pred = np.zeros((22, 12, n_y), dtype=np.float64)
            anc_pred[11:22] = xro_early[:, :, si, :]
            gp = ad / "godas.npz"
            np.savez(str(gp), truth=anc_truth64, post_early=anc_pred)
            g_sha = sha256(gp.read_bytes()).hexdigest()
            (ad / "run.json").write_text(json.dumps({
                "schema_version": "anchored_v1",
                "status": "completed",
                "mode": "labels",
                "seed": S,
                "smoke": False,
                "source_xro": {
                    "variant": "xro",
                    "seed": S,
                    "run_json_sha256": h_run_sha,
                    "pre_pt_sha256": h_pre_sha,
                },
                "sha256": {
                    "outputs": {"godas.npz": g_sha},
                    "source": {"run.json": h_run_sha, "pre.pt": h_pre_sha},
                },
            }), encoding="utf-8")

        cls.seed_series = {
            ("drop08", "pre"): drop08_pre, ("drop08", "ft"): drop08_ft,
            ("plain08", "pre"): plain08_pre, ("plain08", "ft"): plain08_ft,
            ("drop24", "pre"): drop24_pre, ("drop24", "ft"): drop24_ft,
            ("plain24", "pre"): plain24_pre, ("plain24", "ft"): plain24_ft,
            ("xro_early", "ref"): xro_early,
        }
        cls.ens_series = {k: v.mean(axis=2) for k, v in cls.seed_series.items()}
        cls.ens_series[("ham", "ref")] = ham_full[12:23]

        # Independently generate ground-truth score CSVs and audit.json.
        cls._generate_scores(cls.scores_dir, abs_mod)

    @classmethod
    def _generate_scores(cls, out_dir: Path, abs_mod: Any) -> None:
        n_cells, n_y = 132, 34
        truth_2d = cls.grid_truth.reshape(n_cells, n_y)
        scopes = replay.build_scopes()
        contrasts = replay.build_paired_contrasts()

        cells_rows: List[Tuple[Any, ...]] = []
        summary_rows: List[Tuple[Any, ...]] = []
        ens_m: Dict[Tuple[str, str], Tuple[Any, Any, Any, Any]] = {}
        for ms in replay.ALL_METHOD_STAGES:
            meth, st = ms
            p2d = cls.ens_series[ms].reshape(n_cells, n_y)
            r_c, m_c, b_c, sr_c = replay._full_cell_metrics(p2d, truth_2d)
            ens_m[ms] = (r_c, m_c, b_c, sr_c)
            for li, L in enumerate(replay.LEADS):
                for mi, M in enumerate(replay.MONTHS):
                    ci = li * 12 + mi
                    cells_rows.append((
                        L, M, replay.SEASONS[mi], meth, st, n_y,
                        _fmt_num(r_c[ci]), _fmt_num(m_c[ci]), _fmt_num(b_c[ci]), _fmt_num(sr_c[ci]),
                    ))
            for sn, ci_list in scopes:
                summary_rows.append((
                    sn, meth, st, len(ci_list), n_y,
                    _fmt_num(float(r_c[ci_list].mean())), _fmt_num(float(m_c[ci_list].mean())),
                    _fmt_num(float(b_c[ci_list].mean())), _fmt_num(float(sr_c[ci_list].mean())),
                ))

        seeds_rows: List[Tuple[Any, ...]] = []
        for ms in replay.SEED_METHOD_STAGES:
            meth, st = ms
            arr4 = cls.seed_series[ms]
            for si, S in enumerate(replay.SEEDS):
                r_s, m_s = abs_mod.cell_metrics(arr4[:, :, si, :].reshape(n_cells, n_y), truth_2d)
                for sn, ci_list in scopes:
                    seeds_rows.append((
                        sn, meth, st, S, len(ci_list), n_y,
                        _fmt_num(float(r_s[ci_list].mean())), _fmt_num(float(m_s[ci_list].mean())),
                    ))

        idx = abs_mod.circular_block_indices(n_y, cls.block, cls.draws, cls.boot_seed)
        pmap = {
            "drop08": ("drop08", "ft"), "plain08": ("plain08", "ft"),
            "drop24": ("drop24", "ft"), "plain24": ("plain24", "ft"),
            "xro_early": ("xro_early", "ref"), "ham": ("ham", "ref"),
        }
        boot_r, boot_m = {}, {}
        for pm in replay.PAIRED_METHODS:
            boot_r[pm], boot_m[pm] = abs_mod.direct_boot_metrics(
                cls.ens_series[pmap[pm]].reshape(n_cells, n_y), truth_2d, idx, chunk=cls.chunk,
            )

        paired_rows: List[Tuple[Any, ...]] = []
        for sn, ci_list in scopes:
            pt_m = {pm: float(ens_m[pmap[pm]][1][ci_list].mean()) for pm in replay.PAIRED_METHODS}
            pt_r = {pm: float(ens_m[pmap[pm]][0][ci_list].mean()) for pm in replay.PAIRED_METHODS}
            bm = {pm: boot_m[pm][:, ci_list].mean(axis=1) for pm in replay.PAIRED_METHODS}
            br = {pm: boot_r[pm][:, ci_list].mean(axis=1) for pm in replay.PAIRED_METHODS}

            pt_dm = np.empty((16,), dtype=np.float64)
            pt_dr = np.empty((16,), dtype=np.float64)
            b_dm = np.empty((cls.draws, 16), dtype=np.float64)
            b_dr = np.empty((cls.draws, 16), dtype=np.float64)
            for j, (a, b) in enumerate(contrasts):
                if (a, b) == replay.INTERACTION_KEY:
                    pt_dm[j] = (pt_m["drop08"] - pt_m["plain08"]) - (pt_m["drop24"] - pt_m["plain24"])
                    pt_dr[j] = (pt_r["drop08"] - pt_r["plain08"]) - (pt_r["drop24"] - pt_r["plain24"])
                    b_dm[:, j] = (bm["drop08"] - bm["plain08"]) - (bm["drop24"] - bm["plain24"])
                    b_dr[:, j] = (br["drop08"] - br["plain08"]) - (br["drop24"] - br["plain24"])
                else:
                    pt_dm[j] = pt_m[a] - pt_m[b]
                    pt_dr[j] = pt_r[a] - pt_r[b]
                    b_dm[:, j] = bm[a] - bm[b]
                    b_dr[:, j] = br[a] - br[b]

            hw = float(np.percentile(np.max(np.abs(b_dm - pt_dm[None, :]), axis=1), 95.0))
            for j, (a, b) in enumerate(contrasts):
                ml, mh = np.percentile(b_dm[:, j], [2.5, 97.5])
                rl, rh = np.percentile(b_dr[:, j], [2.5, 97.5])
                paired_rows.append((
                    sn, a, b, len(ci_list), n_y, cls.block, cls.draws,
                    _fmt_num(float(pt_dm[j])), _fmt_num(float(ml)), _fmt_num(float(mh)),
                    _fmt_num(float(pt_dm[j] - hw)), _fmt_num(float(pt_dm[j] + hw)),
                    _fmt_num(float(pt_dr[j])), _fmt_num(float(rl)), _fmt_num(float(rh)),
                ))

        _write_csv(out_dir / "cells.csv", replay.CELLS_HEADER, cells_rows)
        _write_csv(out_dir / "summary.csv", replay.SUMMARY_HEADER, summary_rows)
        _write_csv(out_dir / "seeds.csv", replay.SEEDS_HEADER, seeds_rows)
        _write_csv(out_dir / "paired.csv", replay.PAIRED_HEADER, paired_rows)
        (out_dir / "audit.json").write_text(json.dumps({"status": "ok", "draws": cls.draws}), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()

    def _stats_argv(self, scores_dir: Path) -> List[str]:
        return [
            "--kind", "stats",
            "--runs-root", str(self.runs_root),
            "--original", str(self.original_dir),
            "--controls", str(self.controls_dir),
            "--size", str(self.size_dir),
            "--grid", str(self.grid_path),
            "--anchored", str(self.anchored_dir),
            "--scores", str(scores_dir),
            "--draws", str(self.draws),
            "--block", str(self.block),
            "--seed", str(self.boot_seed),
            "--chunk", str(self.chunk),
        ]

    def test_e2e_stats_pass_read_only_and_simultaneous_ci(self) -> None:
        before = _snapshot_tree(self.base)
        rc, out, err = _run_main(self._stats_argv(self.scores_dir))
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(err, "")
        for tok in ("PASS:", "kind=stats", "tasks=396", "paired_rows=272",
                    "cells_rows=1320", "summary_rows=170", "seeds_rows=459"):
            self.assertIn(tok, out)
        self.assertEqual(_snapshot_tree(self.base), before)

        # Cross-check interaction identity and uniform simultaneous half-width in ALL.
        from validation import audit_budget_stats as abs_mod
        rows = abs_mod.read_csv_keyed(self.scores_dir / "paired.csv", replay.PAIRED_HEADER, ("scope", "a", "b"))
        d08_p08 = float(rows[("ALL", "drop08", "plain08")]["delta_rmse"])
        d24_p24 = float(rows[("ALL", "drop24", "plain24")]["delta_rmse"])
        inter = float(rows[("ALL", "drop08-plain08", "drop24-plain24")]["delta_rmse"])
        self.assertAlmostEqual(inter, d08_p08 - d24_p24, places=9)

        hws = []
        for a, b in replay.build_paired_contrasts():
            r = rows[("ALL", a, b)]
            pt = float(r["delta_rmse"])
            slo, shi = float(r["sim_low"]), float(r["sim_high"])
            self.assertAlmostEqual(pt - slo, shi - pt, places=9)
            self.assertGreater(shi - pt, 0.0)
            hws.append(shi - pt)
        self.assertLess(max(hws) - min(hws), 1e-9)

        # Verify simultaneous 95% band covers >= 95% of joint bootstrap draws across all 16 contrasts.
        idx = abs_mod.circular_block_indices(34, self.block, self.draws, self.boot_seed)
        t2d = self.grid_truth.reshape(132, 34)
        pmap = {
            "drop08": ("drop08", "ft"), "plain08": ("plain08", "ft"),
            "drop24": ("drop24", "ft"), "plain24": ("plain24", "ft"),
            "xro_early": ("xro_early", "ref"), "ham": ("ham", "ref"),
        }
        bm_all = {
            pm: abs_mod.direct_boot_metrics(self.ens_series[pmap[pm]].reshape(132, 34), t2d, idx, chunk=self.chunk)[1].mean(axis=1)
            for pm in replay.PAIRED_METHODS
        }
        contrasts = replay.build_paired_contrasts()
        covered = np.ones((self.draws,), dtype=bool)
        for a, b in contrasts:
            r = rows[("ALL", a, b)]
            slo, shi = float(r["sim_low"]), float(r["sim_high"])
            if (a, b) == replay.INTERACTION_KEY:
                draws_j = (bm_all["drop08"] - bm_all["plain08"]) - (bm_all["drop24"] - bm_all["plain24"])
            else:
                draws_j = bm_all[a] - bm_all[b]
            covered &= (draws_j >= slo - 1e-9) & (draws_j <= shi + 1e-9)
        self.assertGreaterEqual(float(covered.mean()), 0.95)

    def test_full_cell_metrics_zero_variance_rules(self) -> None:
        t = np.linspace(-1.0, 1.0, 34, dtype=np.float64)
        p_const = np.full((34,), 0.5, dtype=np.float64)
        r, rmse, bias, sr = replay._full_cell_metrics(p_const, t)
        self.assertTrue(math.isnan(float(r)))
        self.assertGreater(float(rmse), 0.0)
        self.assertAlmostEqual(float(bias), 0.5, places=10)
        self.assertAlmostEqual(float(sr), 0.0, places=12)
        with self.assertRaises(ValueError):
            replay._full_cell_metrics(t, np.ones((34,), dtype=np.float64))

    def test_stats_score_csv_fault_injections(self) -> None:
        def _run_score_mut(mut_fn: Any) -> Tuple[int, str, str]:
            with tempfile.TemporaryDirectory() as tmp:
                sc = Path(tmp) / "scores"
                shutil.copytree(str(self.scores_dir), str(sc))
                mut_fn(sc)
                return _run_main(self._stats_argv(sc))

        def _edit_csv(path: Path, fn: Any) -> None:
            with path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            fn(rows)
            with path.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh).writerows(rows)

        def _flip_pair_sign(sc: Path) -> None:
            def _f(rows: List[List[str]]) -> None:
                h = rows[0]
                di = h.index("delta_rmse")
                for r in rows[1:]:
                    if (r[0], r[1], r[2]) == ("ALL", "drop08", "plain08"):
                        r[di] = "%.12g" % (-float(r[di]) if abs(float(r[di])) > 1e-4 else float(r[di]) + 0.05)
            _edit_csv(sc / "paired.csv", _f)

        def _corrupt_interaction(sc: Path) -> None:
            def _f(rows: List[List[str]]) -> None:
                di = rows[0].index("delta_rmse")
                for r in rows[1:]:
                    if (r[0], r[1], r[2]) == ("ALL", "drop08-plain08", "drop24-plain24"):
                        r[di] = "%.12g" % (float(r[di]) + 1e-4)
            _edit_csv(sc / "paired.csv", _f)

        def _sub_marginal_for_sim(sc: Path) -> None:
            def _f(rows: List[List[str]]) -> None:
                h = rows[0]
                ml, mh, sl, sh = h.index("rmse_low"), h.index("rmse_high"), h.index("sim_low"), h.index("sim_high")
                for r in rows[1:]:
                    if (r[0], r[1], r[2]) == ("ALL", "drop08", "plain08"):
                        r[sl], r[sh] = r[ml], r[mh]
            _edit_csv(sc / "paired.csv", _f)

        def _wrong_seed_order(sc: Path) -> None:
            from validation import audit_budget_stats as abs_mod
            arr4 = self.seed_series[("drop08", "ft")]
            t2d = self.grid_truth.reshape(132, 34)
            per_seed = [float(abs_mod.cell_metrics(arr4[:, :, si, :].reshape(132, 34), t2d)[1].mean()) for si in range(3)]
            wrong_rmse = sum(per_seed) / 3.0
            def _f(rows: List[List[str]]) -> None:
                ri = rows[0].index("rmse")
                for r in rows[1:]:
                    if (r[0], r[1], r[2]) == ("ALL", "drop08", "ft"):
                        r[ri] = "%.12g" % wrong_rmse
            _edit_csv(sc / "summary.csv", _f)

        def _missing_paired_row(sc: Path) -> None:
            _edit_csv(sc / "paired.csv", lambda rows: rows.pop())

        def _extra_summary_row(sc: Path) -> None:
            def _f(rows: List[List[str]]) -> None:
                extra = list(rows[1])
                extra[0] = "EXTRA_SCOPE"
                rows.append(extra)
            _edit_csv(sc / "summary.csv", _f)

        def _bad_cells_header(sc: Path) -> None:
            def _f(rows: List[List[str]]) -> None:
                rows[0][-1] = "wrong_col"
            _edit_csv(sc / "cells.csv", _f)

        def _bad_audit_json(sc: Path) -> None:
            (sc / "audit.json").write_text('{"x": NaN}', encoding="utf-8")

        cases = (
            ("flip_pair_sign", _flip_pair_sign),
            ("corrupt_interaction", _corrupt_interaction),
            ("sub_marginal_for_sim", _sub_marginal_for_sim),
            ("wrong_seed_order", _wrong_seed_order),
            ("missing_paired_row", _missing_paired_row),
            ("extra_summary_row", _extra_summary_row),
            ("bad_cells_header", _bad_cells_header),
            ("bad_audit_json", _bad_audit_json),
        )
        for name, fn in cases:
            rc, out, err = _run_score_mut(fn)
            self.assertEqual(rc, 1, msg=name)
            self.assertEqual(out, "", msg=name)
            self.assertIn("FAIL:", err, msg=name)

    def test_stats_upstream_fault_injections(self) -> None:
        # 1. failed.json in duration-v1 -> FAIL
        failed_p = self.runs_root / "L13-M01-S42" / "failed.json"
        try:
            failed_p.write_text("{}", encoding="utf-8")
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("failed.json", err)
        finally:
            if failed_p.exists():
                failed_p.unlink()

        # 2. plain24 vs grid.npz[post] > 2e-5 -> FAIL
        orig_grid = self.grid_path.read_bytes()
        try:
            with np.load(str(self.grid_path), allow_pickle=False) as z:
                g_t, g_h, g_p = np.array(z["truth"], copy=True), np.array(z["ham"], copy=True), np.array(z["post"], copy=True)
            g_p[12, 0, 0] += 1e-4
            np.savez(str(self.grid_path), truth=g_t, ham=g_h, post=g_p)
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("grid.npz[post]", err)
        finally:
            self.grid_path.write_bytes(orig_grid)

        # 3. grid.npz truth mismatch > 1e-6 -> FAIL
        try:
            with np.load(str(self.grid_path), allow_pickle=False) as z:
                g_t, g_h, g_p = np.array(z["truth"], copy=True), np.array(z["ham"], copy=True), np.array(z["post"], copy=True)
            g_t[12, 0, 0] += 1e-5
            np.savez(str(self.grid_path), truth=g_t, ham=g_h, post=g_p)
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("truth", err)
        finally:
            self.grid_path.write_bytes(orig_grid)

        # 4. anchored-v1 truth mismatch > 1e-6 (with updated valid digest) -> FAIL
        anc_p = self.anchored_dir / "labels" / "S42" / "godas.npz"
        anc_rj = self.anchored_dir / "labels" / "S42" / "run.json"
        orig_anc, orig_anc_rj = anc_p.read_bytes(), anc_rj.read_bytes()
        try:
            with np.load(str(anc_p), allow_pickle=False) as z:
                a_t, a_p = np.array(z["truth"], copy=True), np.array(z["post_early"], copy=True)
            a_t[11, 0, 0] += 1e-5
            np.savez(str(anc_p), truth=a_t, post_early=a_p)
            ai = json.loads(anc_rj.read_text(encoding="utf-8"))
            ai["sha256"]["outputs"]["godas.npz"] = sha256(anc_p.read_bytes()).hexdigest()
            anc_rj.write_text(json.dumps(ai), encoding="utf-8")
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("truth mismatch", err)
        finally:
            anc_p.write_bytes(orig_anc)
            anc_rj.write_bytes(orig_anc_rj)

    def test_cross_run_drift_rejected(self) -> None:
        size_p = self.size_dir / "L15-M04-S42" / "predictions.npz"
        orig_p = self.original_dir / "L13-M01-S42" / "run.json"
        ctrl_p = self.controls_dir / "drop_tf" / "L15-M01-S42" / "run.json"

        # 1. size-v1 pre08/ft08 drift > 2e-5 -> rejected
        bak = size_p.read_bytes()
        try:
            with np.load(str(size_p), allow_pickle=False) as z:
                s_arrs = {k: np.array(z[k], copy=True) for k in z.files}
            s_arrs["pre08"][0] += 2.5e-4
            s_arrs["ft08"][0] += 1.5e-4
            np.savez(str(size_p), **s_arrs)
            with self.assertRaises(ValueError):
                replay.verify_stats(
                    self.runs_root, self.original_dir, self.controls_dir, self.size_dir,
                    self.grid_path, self.anchored_dir, self.scores_dir,
                    draws=self.draws, block=self.block, boot_seed=self.boot_seed, chunk=self.chunk,
                )
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            for tok in ("FAIL:", "size_over_tol=1", "2.500e-04", "1.500e-04"):
                self.assertIn(tok, err)
        finally:
            size_p.write_bytes(bak)

        # 2. lead-v1 train_mse["pre"] drift > 2e-5 -> rejected
        bak = orig_p.read_bytes()
        try:
            oi = json.loads(orig_p.read_text(encoding="utf-8"))
            oi["train_mse"]["pre"][0] += 3.5e-4
            orig_p.write_text(json.dumps(oi), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.verify_stats(
                    self.runs_root, self.original_dir, self.controls_dir, self.size_dir,
                    self.grid_path, self.anchored_dir, self.scores_dir,
                    draws=self.draws, block=self.block, boot_seed=self.boot_seed, chunk=self.chunk,
                )
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            for tok in ("FAIL:", "plain_mse_over_tol=1", "3.500e-04"):
                self.assertIn(tok, err)
        finally:
            orig_p.write_bytes(bak)

        # 3. controls-v1/drop_tf train_mse["pre"] drift > 2e-5 -> rejected
        bak = ctrl_p.read_bytes()
        try:
            ci = json.loads(ctrl_p.read_text(encoding="utf-8"))
            ci["train_mse"]["pre"][0] += 4.5e-4
            ctrl_p.write_text(json.dumps(ci), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.verify_stats(
                    self.runs_root, self.original_dir, self.controls_dir, self.size_dir,
                    self.grid_path, self.anchored_dir, self.scores_dir,
                    draws=self.draws, block=self.block, boot_seed=self.boot_seed, chunk=self.chunk,
                )
            rc, out, err = _run_main(self._stats_argv(self.scores_dir))
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            for tok in ("FAIL:", "drop_mse_over_tol=1", "4.500e-04"):
                self.assertIn(tok, err)
        finally:
            ctrl_p.write_bytes(bak)

    def test_upstream_xro_provenance_explicit_and_rejections(self) -> None:
        # Verify explicit --horizon CLI flag and horizon_root Python API on a non-sibling path.
        with tempfile.TemporaryDirectory() as tmp:
            alt_anc = Path(tmp) / "anc_only" / "anchored-v1"
            alt_hor = Path(tmp) / "other_loc" / "custom-horizon"
            shutil.copytree(str(self.anchored_dir), str(alt_anc))
            shutil.copytree(str(self.horizon_dir), str(alt_hor))

            res = replay.verify_stats(
                self.runs_root, self.original_dir, self.controls_dir, self.size_dir,
                self.grid_path, alt_anc, self.scores_dir,
                draws=self.draws, block=self.block, boot_seed=self.boot_seed, chunk=self.chunk,
                horizon_root=alt_hor,
            )
            self.assertEqual(res["tasks"], 396)

            argv = [
                "--kind", "stats",
                "--runs-root", str(self.runs_root),
                "--original", str(self.original_dir),
                "--controls", str(self.controls_dir),
                "--size", str(self.size_dir),
                "--grid", str(self.grid_path),
                "--anchored", str(alt_anc),
                "--horizon", str(alt_hor),
                "--scores", str(self.scores_dir),
                "--draws", str(self.draws),
                "--block", str(self.block),
                "--seed", str(self.boot_seed),
                "--chunk", str(self.chunk),
            ]
            rc, out, err = _run_main(argv)
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(err, "")
            self.assertIn("PASS:", out)

        def _run_xro_mut(mut_fn: Any) -> Tuple[int, str, str]:
            with tempfile.TemporaryDirectory() as tmp:
                anc = Path(tmp) / "anchored-v1"
                hor = Path(tmp) / "horizon-v1"
                shutil.copytree(str(self.anchored_dir), str(anc))
                shutil.copytree(str(self.horizon_dir), str(hor))
                mut_fn(anc, hor)
                argv = [
                    "--kind", "stats",
                    "--runs-root", str(self.runs_root),
                    "--original", str(self.original_dir),
                    "--controls", str(self.controls_dir),
                    "--size", str(self.size_dir),
                    "--grid", str(self.grid_path),
                    "--anchored", str(anc),
                    "--scores", str(self.scores_dir),
                    "--draws", str(self.draws),
                    "--block", str(self.block),
                    "--seed", str(self.boot_seed),
                    "--chunk", str(self.chunk),
                ]
                return _run_main(argv)

        def _edit_json(path: Path, fn: Any) -> None:
            obj = json.loads(path.read_text(encoding="utf-8"))
            fn(obj)
            path.write_text(json.dumps(obj), encoding="utf-8")

        cases = (
            ("missing_anc_run_json", lambda a, h: (a / "labels" / "S42" / "run.json").unlink(), "run.json"),
            ("bad_godas_sha256", lambda a, h: _edit_json(a / "labels" / "S42" / "run.json",
                lambda d: d["sha256"]["outputs"].__setitem__("godas.npz", "0" * 64)), "godas.npz"),
            ("missing_hor_dir", lambda a, h: shutil.rmtree(str(h / "xro" / "S42")), "horizon/xro/S42"),
            ("missing_hor_run_json", lambda a, h: (h / "xro" / "S42" / "run.json").unlink(), "run.json"),
            ("missing_hor_pre_pt", lambda a, h: (h / "xro" / "S42" / "pre.pt").unlink(), "pre.pt"),
            ("bad_hor_schema", lambda a, h: _edit_json(h / "xro" / "S42" / "run.json",
                lambda d: d.__setitem__("schema_version", "other_v1")), "bad run.json"),
            ("bad_hor_variant", lambda a, h: _edit_json(h / "xro" / "S42" / "run.json",
                lambda d: d.__setitem__("variant", "fno")), "bad run.json"),
            ("bad_hor_status", lambda a, h: _edit_json(h / "xro" / "S42" / "run.json",
                lambda d: d.__setitem__("status", "failed")), "bad run.json"),
            ("bad_hor_smoke", lambda a, h: _edit_json(h / "xro" / "S42" / "run.json",
                lambda d: d.__setitem__("smoke", True)), "bad run.json"),
            ("bad_hor_seed", lambda a, h: _edit_json(h / "xro" / "S42" / "run.json",
                lambda d: d.__setitem__("seed", 43)), "bad run.json"),
            ("wrong_hor_pre_sha", lambda a, h: (h / "xro" / "S42" / "pre.pt").write_bytes(b"corrupted"), "pre.pt"),
            ("bad_source_xro_run_sha", lambda a, h: _edit_json(a / "labels" / "S42" / "run.json",
                lambda d: d["source_xro"].__setitem__("run_json_sha256", "1" * 64)), "source_xro"),
            ("bad_source_xro_pre_sha", lambda a, h: _edit_json(a / "labels" / "S42" / "run.json",
                lambda d: d["source_xro"].__setitem__("pre_pt_sha256", "2" * 64)), "source_xro"),
            ("bad_sha_source_run", lambda a, h: _edit_json(a / "labels" / "S42" / "run.json",
                lambda d: d["sha256"]["source"].__setitem__("run.json", "3" * 64)), "sha256.source"),
            ("bad_sha_source_pre", lambda a, h: _edit_json(a / "labels" / "S42" / "run.json",
                lambda d: d["sha256"]["source"].__setitem__("pre.pt", "4" * 64)), "sha256.source"),
        )
        for name, fn, expect in cases:
            rc, out, err = _run_xro_mut(fn)
            self.assertEqual(rc, 1, msg=name)
            self.assertEqual(out, "", msg=name)
            self.assertIn("FAIL:", err, msg=name)
            self.assertIn(expect, err, msg="%s: %s" % (name, err))


# --------------------------------------------------------------------------- Synthetic Torch+SciPy weight replay tests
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


def _build_duration_weight_run(
    runs_root: Path,
    task: replay.DurationTask,
    godas_x_eval: Any,
    godas_y_eval: Any,
    *,
    input_shift: int = 0,
) -> Path:
    from models.lead_controls import make_model

    cal = replay.calendar_spec(task.lead, task.month)
    s0, s1 = cal["input_slice"][0] + input_shift, cal["input_slice"][1] + input_shift
    col = cal["col"]
    stages = replay.expected_stages(task.lead)

    rd = runs_root / task.run_rel
    rd.mkdir(parents=True, exist_ok=True)
    x_in = godas_x_eval[:, s0:s1]
    arrays: Dict[str, Any] = {
        "years": np.asarray(rlc.GODAS_YEARS, dtype=np.int32),
        "truth": godas_y_eval[:, col].astype(np.float64),
    }
    w_sha: Dict[str, str] = {}
    for idx, st in enumerate(stages):
        torch.manual_seed(task.seed * 1000 + task.task_id + idx)
        variant = "fno_tf" if st.startswith("plain") else "drop_tf"
        model = make_model(variant).eval()
        wp = rd / ("%s.pt" % st)
        torch.save(model.state_dict(), str(wp))
        w_sha[st] = sha256(wp.read_bytes()).hexdigest()
        arrays[st] = _infer_cpu(model, x_in)

    pp = rd / "predictions.npz"
    np.savez(str(pp), **arrays)
    manifest = _sample_manifest(task, hex_char="d")
    manifest["weight_sha256"] = w_sha
    manifest["output_sha256"] = {"predictions.npz": sha256(pp.read_bytes()).hexdigest()}
    (rd / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rd


class TestReplayDurationWeightsSynthetic(unittest.TestCase):
    """Lightweight synthetic E2E tests for --kind weights (2 tasks = 10 weights)."""

    _tmp_ctx: Any = None
    data_dir: Path = Path()
    template_runs: Path = Path()
    godas_x_eval: Any = None
    godas_y_eval: Any = None
    tasks: List[replay.DurationTask] = []

    @classmethod
    def setUpClass(cls) -> None:
        if not HAS_FULL_STACK:
            raise unittest.SkipTest("requires numpy, scipy, and torch")
        torch.set_num_threads(1)
        cls._tmp_ctx = tempfile.TemporaryDirectory()
        base = Path(cls._tmp_ctx.name)
        cls.data_dir = base / "data"
        cls.template_runs = base / "template_runs"
        cls.data_dir.mkdir()
        cls.template_runs.mkdir()

        gx = _write_godas_input_nc(cls.data_dir / rlc.INPUT_FILES["GODAS"], seed=301)
        gy = _write_godas_label_nc(cls.data_dir / rlc.LABEL_FILES["GODAS"], seed=302)
        cls.godas_x_eval = gx[rlc.GODAS_SKIP:rlc.GODAS_ROWS]
        cls.godas_y_eval = gy[rlc.GODAS_SKIP:rlc.GODAS_ROWS]

        with mock.patch.multiple(
            replay, LEADS=SMALL_WEIGHT_LEADS, MONTHS=SMALL_WEIGHT_MONTHS, SEEDS=SMALL_WEIGHT_SEEDS
        ):
            cls.tasks = replay.expected_tasks()
            for task in cls.tasks:
                _build_duration_weight_run(cls.template_runs, task, cls.godas_x_eval, cls.godas_y_eval)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()

    def _run_mut(self, mut_fn: Any) -> Tuple[int, str, str]:
        with mock.patch.multiple(
            replay, LEADS=SMALL_WEIGHT_LEADS, MONTHS=SMALL_WEIGHT_MONTHS, SEEDS=SMALL_WEIGHT_SEEDS
        ), tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            shutil.copytree(str(self.template_runs), str(runs_root))
            mut_fn(runs_root)
            return _run_main(["--kind", "weights", "--runs-root", str(runs_root), "--data", str(self.data_dir)])

    def test_e2e_weights_unsharded_sharded_and_read_only(self) -> None:
        with mock.patch.multiple(
            replay, LEADS=SMALL_WEIGHT_LEADS, MONTHS=SMALL_WEIGHT_MONTHS, SEEDS=SMALL_WEIGHT_SEEDS
        ), tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            shutil.copytree(str(self.template_runs), str(runs_root))
            (runs_root / "logs").mkdir()
            (runs_root / "smoke").mkdir()

            before_runs = _snapshot_tree(runs_root)
            before_data = _snapshot_tree(self.data_dir)

            rc, out, err = _run_main([
                "--kind", "weights", "--runs-root", str(runs_root), "--data", str(self.data_dir),
                "--part", "0", "--parts", "1",
            ])
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(err, "")
            for tok in ("PASS:", "kind=weights", "part=0/1", "tasks=2", "weights=10",
                        "plain08_pre=", "drop24_ft="):
                self.assertIn(tok, out)

            rc0, out0, err0 = _run_main([
                "--kind", "weights", "--runs-root", str(runs_root), "--data", str(self.data_dir),
                "--part", "0", "--parts", "2",
            ])
            self.assertEqual(rc0, 0, msg=err0)
            self.assertIn("part=0/2", out0)
            self.assertIn("tasks=1", out0)
            self.assertIn("weights=6", out0)

            rc1, out1, err1 = _run_main([
                "--kind", "weights", "--runs-root", str(runs_root), "--data", str(self.data_dir),
                "--part", "1", "--parts", "2",
            ])
            self.assertEqual(rc1, 0, msg=err1)
            self.assertIn("part=1/2", out1)
            self.assertIn("tasks=1", out1)
            self.assertIn("weights=4", out1)

            self.assertEqual(_snapshot_tree(runs_root), before_runs)
            self.assertEqual(_snapshot_tree(self.data_dir), before_data)

    def test_e2e_weights_fault_injections(self) -> None:
        t0, t1 = self.tasks[0], self.tasks[1]

        def _edit_npz(rd: Path, fn: Any) -> None:
            pp = rd / "predictions.npz"
            with np.load(str(pp), allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in z.files}
            fn(arrs)
            np.savez(str(pp), **arrs)
            info = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            info["output_sha256"]["predictions.npz"] = sha256(pp.read_bytes()).hexdigest()
            (rd / "run.json").write_text(json.dumps(info), encoding="utf-8")

        def _pred_drift_drop24(root: Path) -> None:
            _edit_npz(root / t0.run_rel, lambda a: a["drop24_ft"].__setitem__(0, a["drop24_ft"][0] + 5e-4))

        def _pred_drift_plain08(root: Path) -> None:
            _edit_npz(root / t1.run_rel, lambda a: a["plain08_ft"].__setitem__(0, a["plain08_ft"][0] + 5e-4))

        def _weight_sha_bad(root: Path) -> None:
            p = root / t0.run_rel / "run.json"
            info = json.loads(p.read_text(encoding="utf-8"))
            info["weight_sha256"]["drop08_ft"] = "e" * 64
            p.write_text(json.dumps(info), encoding="utf-8")

        def _output_sha_bad(root: Path) -> None:
            p = root / t1.run_rel / "run.json"
            info = json.loads(p.read_text(encoding="utf-8"))
            info["output_sha256"]["predictions.npz"] = "f" * 64
            p.write_text(json.dumps(info), encoding="utf-8")

        def _failed_json(root: Path) -> None:
            (root / t0.run_rel / "failed.json").write_text("{}", encoding="utf-8")

        def _complex_nan_weight(root: Path) -> None:
            rd = root / t0.run_rel
            wp = rd / "drop24_ft.pt"
            sd = torch.load(str(wp), map_location="cpu", weights_only=True)
            ckey = next(k for k, v in sd.items() if v.is_complex())
            t = sd[ckey].clone()
            zero = torch.zeros((), dtype=t.real.dtype)
            nan = torch.tensor(float("nan"), dtype=t.real.dtype)
            t.reshape(-1)[0] = torch.complex(zero, nan)
            sd[ckey] = t
            torch.save(sd, str(wp))
            info = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            info["weight_sha256"]["drop24_ft"] = sha256(wp.read_bytes()).hexdigest()
            (rd / "run.json").write_text(json.dumps(info), encoding="utf-8")

        cases = (
            ("pred_drift_drop24", _pred_drift_drop24, "replay mismatch"),
            ("pred_drift_plain08", _pred_drift_plain08, "replay mismatch"),
            ("weight_sha_bad", _weight_sha_bad, "sha256"),
            ("output_sha_bad", _output_sha_bad, "sha256"),
            ("failed_json", _failed_json, "failed.json"),
            ("complex_nan_weight", _complex_nan_weight, "non-finite"),
        )
        for name, fn, expect in cases:
            rc, out, err = self._run_mut(fn)
            self.assertEqual(rc, 1, msg=name)
            self.assertEqual(out, "", msg=name)
            self.assertIn("FAIL:", err, msg=name)
            self.assertIn(expect, err, msg="%s: %s" % (name, err))

    def test_e2e_weights_reject_shifted_input_slice(self) -> None:
        with mock.patch.multiple(
            replay, LEADS=SMALL_WEIGHT_LEADS, MONTHS=SMALL_WEIGHT_MONTHS, SEEDS=SMALL_WEIGHT_SEEDS
        ), tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            _build_duration_weight_run(runs_root, self.tasks[0], self.godas_x_eval, self.godas_y_eval, input_shift=1)
            _build_duration_weight_run(runs_root, self.tasks[1], self.godas_x_eval, self.godas_y_eval, input_shift=0)
            rc, out, err = _run_main(["--kind", "weights", "--runs-root", str(runs_root), "--data", str(self.data_dir)])
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("FAIL:", err)
            self.assertIn("replay mismatch", err)


if __name__ == "__main__":
    unittest.main()
