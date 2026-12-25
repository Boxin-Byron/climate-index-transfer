"""Unit tests for validation.replay_matched_steps using synthetic fixtures only.

Top-level imports are pure Python 3.9 stdlib plus validation.replay_matched_steps
so stdlib/AST/CLI/pair/manifest tests run even when numpy, scipy, or torch are
unavailable. Tests requiring optional dependencies skip cleanly via
@unittest.skipIf. Never accesses real climate data.
"""
import ast
import contextlib
import copy
import csv
from hashlib import sha256
import importlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_matched_steps as rms  # noqa: E402


def _opt_import(module_name: str, attr: Optional[str] = None) -> Any:
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr) if attr is not None else mod
    except Exception:
        return None


np = _opt_import("numpy")
netcdf_file = _opt_import("scipy.io", "netcdf_file")
torch = _opt_import("torch")
nn = _opt_import("torch.nn")
RealHorizonNet = _opt_import("models.horizon", "HorizonNet")

STDLIB_TOP_ALLOWED = frozenset((
    "argparse", "collections", "csv", "hashlib", "json",
    "math", "pathlib", "re", "sys", "typing",
))
ALLOWED_LAZY_ROOTS = frozenset(("validation", "numpy", "torch", "scipy", "models"))
FORBIDDEN_IMPORT_PREFIXES = ("scripts.train_", "scripts.score_", "train_", "score_")
FORBIDDEN_WRITE_ATTRS = frozenset((
    "write_text", "write_bytes", "savez", "savez_compressed",
    "save", "rename", "replace", "mkdir", "unlink", "rmdir", "rmtree",
))


def _sha_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _make_zero_phys_losses(ft_epochs: int) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for st in ("dev", "post"):
        rows: List[Dict[str, Any]] = []
        for idx in range(1, ft_epochs + 1):
            val = 0.45 - 0.01 * idx
            rows.append({
                "epoch": idx,
                "lambda": 0.0,
                "loss": val,
                "obs_mse": val,
                "distill_mse": None,
            })
        out[st] = rows
    return out


def _make_matched_manifest_dir(
    root: Path,
    variant: str = "xro",
    seed: int = 42,
    *,
    steps_style: str = "list",
    params_style: str = "int",
    spec: Optional[Mapping[str, Any]] = None,
    code_sha: Optional[Mapping[str, str]] = None,
) -> Tuple[Path, Dict[str, Any], str, str]:
    cfg = rms.FORMAL_SPEC if spec is None else spec
    rdir = Path(root) / variant / f"S{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    pre_sha = _sha_bytes(f"src-pre-{variant}-{seed}".encode("utf-8"))
    src_run_sha = _sha_bytes(f"src-run-{variant}-{seed}".encode("utf-8"))

    w_hashes: Dict[str, str] = {}
    for fn in rms.WEIGHT_FILES:
        data = f"w-{variant}-{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(data)
        w_hashes[fn] = _sha_bytes(data)
    o_hashes: Dict[str, str] = {}
    for fn in rms.OUTPUT_FILES:
        data = f"o-{variant}-{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(data)
        o_hashes[fn] = _sha_bytes(data)

    ft_ep, ft_bs = int(cfg["ft_epochs"]), int(cfg["ft_batch_size"])
    dev_bpe = -(-int(cfg["dev_issues"]) // ft_bs)
    post_bpe = -(-int(cfg["post_issues"]) // ft_bs)
    upd = {k: int(v) for k, v in cfg["updates"].items()}
    flags = rms.VARIANT_FLAGS[variant]
    c_sha = {"train_matched_steps.py": _sha_bytes(b"code-ms"), "horizon.py": _sha_bytes(b"code-h")} if code_sha is None else dict(code_sha)

    step_details = {
        "dev": {"early_step": upd["dev_early"], "early_epoch": 1, "steps_per_epoch": dev_bpe, "total_steps": upd["dev_final"]},
        "post": {"early_step": upd["post_early"], "early_epoch": 1, "steps_per_epoch": post_bpe, "total_steps": upd["post_final"]},
    }
    info: Dict[str, Any] = {
        "schema_version": "matched_v1",
        "status": "completed",
        "smoke": False,
        "synthetic": False,
        "error": None,
        "variant": variant,
        "seed": seed,
        "model_flags": {"local": flags[0], "state": flags[1], "season": flags[2]},
        "parameters": 98518 if params_style == "int" else {"total": 98518, "trainable": 98518, "frozen": 0},
        "steps": {"dev": [upd["dev_early"], upd["dev_final"]], "post": [upd["post_early"], upd["post_final"]]}
        if steps_style == "list"
        else step_details,
        "source": {"run.json": src_run_sha, "pre.pt": pre_sha},
        "samples": {
            "dev_issues": int(cfg["dev_issues"]),
            "post_issues": int(cfg["post_issues"]),
            "soda_dev_phys_months": None,
            "soda_post_phys_months": None,
        },
        "epoch_losses": _make_zero_phys_losses(ft_ep),
        "hyperparams": {
            "ft_epochs": ft_ep,
            "ft_lr": 0.0005,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "ft_batch_size": ft_bs,
            "early_steps": {"dev": upd["dev_early"], "post": upd["post_early"]},
            "order_seed": seed + 1,
            "lambda_schedule": {"dev": [0.0] * ft_ep, "post": [0.0] * ft_ep},
            "splits": {k: list(v) for k, v in cfg["splits"].items()},
            "threads": 1,
            "deterministic": True,
        },
        "output_keys": {"dev.npz": ["truth", "early", "final"], "godas.npz": ["truth", "early", "final"]},
        "sha256": {
            "code": c_sha,
            "source": {"pre.pt": pre_sha, "run.json": src_run_sha},
            "weights": dict(w_hashes),
            "outputs": dict(o_hashes),
        },
        "weights_saved_before_eval": True,
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 100.0,
            "dev_eval_started_at_monotonic": 101.0,
            "godas_opened": True,
            "godas_opened_at_monotonic": 102.0,
            "pre_eval_weight_sha256": dict(w_hashes),
            "post_eval_weight_sha256": dict(w_hashes),
            "weights_unchanged_after_eval": True,
        },
    }
    if steps_style == "list":
        info["step_details"] = step_details
    (rdir / "run.json").write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    return rdir, info, pre_sha, src_run_sha


class TestStdlibAndManifestContracts(unittest.TestCase):
    """Pure-stdlib tests for AST isolation, Py3.9 syntax, read-only guard, CLI, pairs, and manifests."""

    def test_ast_import_isolation_py39_and_readonly(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_matched_steps.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

        # Top-level imports must be Python 3.9 stdlib only.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], STDLIB_TOP_ALLOWED)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                self.assertIn(str(node.module).split(".")[0], STDLIB_TOP_ALLOWED)

        # Full AST checks: forbidden imports, Py3.9 syntax, and read-only enforcement.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    self.assertFalse(any(name.startswith(p) for p in FORBIDDEN_IMPORT_PREFIXES), f"Forbidden import {name}")
                    self.assertFalse(name.startswith("scripts."), f"Unexpected scripts import {name}")
                    self.assertIn(name.split(".")[0], STDLIB_TOP_ALLOWED | ALLOWED_LAZY_ROOTS)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                self.assertFalse(any(mod.startswith(p) for p in FORBIDDEN_IMPORT_PREFIXES), f"Forbidden import from {mod}")
                self.assertFalse(mod.startswith("scripts."), f"Unexpected scripts import from {mod}")
                self.assertIn(mod.split(".")[0], STDLIB_TOP_ALLOWED | ALLOWED_LAZY_ROOTS)
                for alias in node.names:
                    self.assertFalse(any(alias.name.startswith(p) for p in FORBIDDEN_IMPORT_PREFIXES), f"Forbidden imported name {alias.name}")
                    self.assertNotEqual(alias.name, "*")

            # Python 3.9 AST checks: no match/case, no PEP 604 X | Y type unions.
            self.assertNotEqual(type(node).__name__, "Match")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anns = [arg.annotation for arg in node.args.args + node.args.kwonlyargs if arg.annotation is not None]
                if node.returns is not None:
                    anns.append(node.returns)
                for ann in anns:
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.BinOp):
                            self.assertNotIsInstance(sub.op, ast.BitOr)
            elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
                for sub in ast.walk(node.annotation):
                    if isinstance(sub, ast.BinOp):
                        self.assertNotIsInstance(sub.op, ast.BitOr)

            # Read-only guarantee: no file-writing calls anywhere.
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    self.assertNotIn(func.attr, FORBIDDEN_WRITE_ATTRS, f"Disallowed write call .{func.attr}()")
                    if func.attr == "open":
                        modes = []
                        if len(node.args) >= 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                            modes.append(node.args[0].value)
                        for kw in node.keywords:
                            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                modes.append(kw.value.value)
                        for m in modes:
                            self.assertFalse(any(c in m for c in ("w", "a", "x", "+")), f"Write mode in .open({m!r})")
                elif isinstance(func, ast.Name) and func.id == "open":
                    modes = []
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        modes.append(node.args[1].value)
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            modes.append(kw.value.value)
                    for m in modes:
                        self.assertFalse(any(c in m for c in ("w", "a", "x", "+")), f"Write mode in open({m!r})")

    def test_cli_parser_defaults_custom_args_and_readonly_fail(self) -> None:
        parser = rms.build_arg_parser()
        d = parser.parse_args([])
        self.assertEqual(d.runs_root, Path("runs/matched-v1"))
        self.assertEqual(d.horizon, Path("runs/horizon-v1"))
        self.assertEqual(d.anchored, Path("runs/anchored-v1"))
        self.assertEqual(d.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertEqual(d.data, Path("data"))
        self.assertEqual(d.scores, Path("runs/matched-scores-v1"))
        self.assertAlmostEqual(d.atol, 2e-5)
        self.assertEqual(d.draws, 10000)
        self.assertEqual(d.boot_seed, 20261225)
        self.assertFalse(d.skip_scores)
        self.assertFalse(hasattr(d, "out"))

        # Confirm --out is rejected.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--out", "runs/should-not-exist"])

        c = parser.parse_args([
            "--runs-root", "/tmp/m", "--horizon", "/tmp/h", "--anchored", "/tmp/a",
            "--grid", "/tmp/g.npz", "--data", "/tmp/d", "--scores", "/tmp/s",
            "--atol", "1e-5", "--draws", "250", "--boot-seed", "1234", "--skip-scores",
        ])
        self.assertEqual(c.runs_root, Path("/tmp/m"))
        self.assertEqual(c.horizon, Path("/tmp/h"))
        self.assertEqual(c.anchored, Path("/tmp/a"))
        self.assertEqual(c.grid, Path("/tmp/g.npz"))
        self.assertEqual(c.data, Path("/tmp/d"))
        self.assertEqual(c.scores, Path("/tmp/s"))
        self.assertAlmostEqual(c.atol, 1e-5)
        self.assertEqual(c.draws, 250)
        self.assertEqual(c.boot_seed, 1234)
        self.assertTrue(c.skip_scores)

        # main() on missing dirs returns 1, prints FAIL:, and writes zero files.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = rms.main([
                    "--runs-root", str(root / "missing-matched"),
                    "--horizon", str(root / "missing-horizon"),
                    "--anchored", str(root / "missing-anchored"),
                    "--grid", str(root / "missing-grid.npz"),
                    "--data", str(root / "missing-data"),
                    "--scores", str(root / "missing-scores"),
                ])
            self.assertEqual(rc, 1)
            self.assertTrue(err_buf.getvalue().startswith("FAIL:"))
            self.assertEqual(list(root.rglob("*")), [])

    def test_pair_and_method_specifications(self) -> None:
        self.assertEqual(len(rms.MULTI_SEED_METHODS), 35)
        self.assertEqual(len(set(rms.MULTI_SEED_METHODS)), 35)
        self.assertEqual(len(rms.SODA_METHODS), 35)
        self.assertEqual(len(rms.GODAS_METHODS), 37)
        self.assertEqual(len(set(rms.GODAS_METHODS)), 37)

        self.assertEqual(len(rms.ALL_PAIRS), 112)
        self.assertEqual(len(set(rms.ALL_PAIRS)), 112)
        counts = {(ds, fam): len(pairs) for ds, fam, pairs in rms.PAIRED_GROUPS}
        self.assertEqual(
            counts,
            {
                ("godas", "benchmark"): 70,
                ("soda", "teacher"): 12,
                ("godas", "teacher"): 12,
                ("soda", "updates"): 9,
                ("godas", "updates"): 9,
            },
        )
        # Ensure benchmark compares all 35 multi-seed methods against old and ham.
        bench_pairs = dict((ds, pairs) for ds, fam, pairs in rms.PAIRED_GROUPS if fam == "benchmark")["godas"]
        self.assertEqual({a for a, b in bench_pairs if b == "old"}, set(rms.MULTI_SEED_METHODS))
        self.assertEqual({a for a, b in bench_pairs if b == "ham"}, set(rms.MULTI_SEED_METHODS))

    def test_check_matched_manifest_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Positive across all 9 variants with contracted list steps.
            for v in rms.VARIANTS:
                rdir, _, psha, rsha = _make_matched_manifest_dir(root / f"list_{v}", v, 42, steps_style="list")
                got = rms.check_matched_manifest(rdir, v, 42, psha, rsha, expected_params=98518)
                self.assertEqual(got["variant"], v)

            # Positive with anchored-style dict steps, parameters dict, and mode="labels".
            rdir_d, info_d, psha_d, rsha_d = _make_matched_manifest_dir(
                root / "dict_xro", "xro", 43, steps_style="dict", params_style="dict",
            )
            info_d["mode"] = "labels"
            (rdir_d / "run.json").write_text(json.dumps(info_d, indent=2), encoding="utf-8")
            rms.check_matched_manifest(rdir_d, "xro", 43, psha_d, rsha_d, expected_params=98518)

            def _assert_bad(
                mutator: Any,
                *,
                variant: str = "xro",
                steps_style: str = "list",
                spec: Optional[Mapping[str, Any]] = None,
            ) -> None:
                with tempfile.TemporaryDirectory() as td:
                    rd, mf, ps, rs = _make_matched_manifest_dir(Path(td), variant, 42, steps_style=steps_style, spec=spec)
                    mutator(rd, mf)
                    (rd / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rms.check_matched_manifest(rd, variant, 42, ps, rs, spec=spec)

            # Identity, status, smoke, failed.json, missing/tampered files
            _assert_bad(lambda _d, m: m.__setitem__("schema_version", "matched_v0"))
            _assert_bad(lambda _d, m: m.__setitem__("status", "running"))
            _assert_bad(lambda _d, m: m.__setitem__("smoke", True))
            _assert_bad(lambda _d, m: m.__setitem__("synthetic", True))
            _assert_bad(lambda _d, m: m.__setitem__("error", "boom"))
            _assert_bad(lambda _d, m: m.__setitem__("mode", "full"))
            _assert_bad(lambda _d, m: m["model_flags"].__setitem__("local", True), variant="blind")
            _assert_bad(lambda d, _m: (d / "failed.json").write_text('{"status":"failed"}', encoding="utf-8"))
            _assert_bad(lambda d, _m: (d / "dev_early.pt").unlink())
            _assert_bad(lambda d, _m: (d / "post_final.pt").write_bytes(b"tampered"))
            _assert_bad(lambda d, _m: (d / "godas.npz").write_bytes(b"tampered"))

            # Source SHA256 & sha256.code checks
            _assert_bad(lambda _d, m: m["source"].__setitem__("pre.pt", "0" * 64))
            _assert_bad(lambda _d, m: m["source"].__setitem__("run.json", "0" * 64))
            _assert_bad(lambda _d, m: m["sha256"]["source"].__setitem__("pre.pt", "0" * 64))
            _assert_bad(lambda _d, m: m["sha256"].__setitem__("code", {}))
            _assert_bad(lambda _d, m: m["sha256"].__setitem__("code", {"bad/path.py": "a" * 64}))
            _assert_bad(lambda _d, m: m["sha256"].__setitem__("code", {"ok.py": "not-hex"}))

            # Save-before-eval proof & timestamps
            _assert_bad(lambda _d, m: m.__setitem__("weights_saved_before_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_saved_before_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("dev_eval_started_at_monotonic", 99.0))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened_at_monotonic", 100.5))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("dev_final.pt", "0" * 64))

            # Steps (both list and dict) & unconditional step_details validation
            _assert_bad(lambda _d, m: m["steps"].__setitem__("dev", [41, 460]), steps_style="list")
            _assert_bad(lambda _d, m: m["steps"].__setitem__("post", [50, 600]), steps_style="list")
            _assert_bad(lambda _d, m: m["steps"]["dev"].__setitem__("early_step", 46), steps_style="dict")
            _assert_bad(lambda _d, m: m["steps"]["dev"].__setitem__("early_epoch", 2), steps_style="dict")
            _assert_bad(
                lambda _d, m: m.__setitem__(
                    "step_details",
                    {
                        "dev": {"early_step": 41, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
                        "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620},
                    },
                ),
                steps_style="dict",
            )
            bad_step_spec = copy.deepcopy(rms.FORMAL_SPEC)
            bad_step_spec["updates"]["dev_early"] = 46
            _assert_bad(lambda _d, _m: None, spec=bad_step_spec)

            # Causal 3-year gap violation
            _assert_bad(lambda _d, m: m["hyperparams"]["splits"].__setitem__("soda_dev_val", [76, 100]))
            bad_gap_spec = copy.deepcopy(rms.FORMAL_SPEC)
            bad_gap_spec["splits"]["soda_dev_val"] = [76, 100]
            _assert_bad(lambda _d, _m: None, spec=bad_gap_spec)

            # Zero-physics & hyperparam violations (including missing lambda_schedule)
            _assert_bad(lambda _d, m: m["hyperparams"].pop("lambda_schedule"))
            _assert_bad(lambda _d, m: m["hyperparams"]["lambda_schedule"]["dev"].__setitem__(0, 0.5))
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", 912))
            _assert_bad(lambda _d, m: m["epoch_losses"]["dev"][0].__setitem__("distill_mse", 0.1))
            _assert_bad(lambda _d, m: m["epoch_losses"]["dev"][0].__setitem__("loss", 0.50))
            _assert_bad(lambda _d, m: m["epoch_losses"]["post"][0].__setitem__("lambda", 0.25))
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("order_seed", 42))
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("deterministic", False))

            # NaN in JSON
            with tempfile.TemporaryDirectory() as td:
                rd, mf, ps, rs = _make_matched_manifest_dir(Path(td), "xro", 42)
                mf["epoch_losses"]["dev"][0]["loss"] = float("nan")
                (rd / "run.json").write_text(json.dumps(mf, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    rms.check_matched_manifest(rd, "xro", 42, ps, rs)


def _fmt_csv_float(v: float, allow_nan: bool = False) -> str:
    if math.isnan(v):
        if allow_nan:
            return ""
        raise ValueError("Unexpected NaN")
    return repr(0.0 if v == 0.0 else v)


def _make_parity_leaf(max_d: float = 0.0, mean_d: float = 0.0, rmse_d: float = 0.0, within: bool = True) -> Dict[str, Any]:
    return {"max_abs_diff": float(max_d), "mean_abs_diff": float(mean_d), "rmse_diff": float(rmse_d), "within_tol": within}


def _make_parity_block_dict(raw_block: Optional[Mapping[str, Mapping[str, float]]] = None) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for lbl in ("S42", "S43", "S44", "ensemble"):
        if raw_block is not None:
            r = raw_block[lbl]
            out[lbl] = _make_parity_leaf(r["max_abs_diff"], r["mean_abs_diff"], r["rmse_diff"], True)
        else:
            out[lbl] = _make_parity_leaf()
    return out


def _write_full_scores_dir(
    sdir: Path,
    datasets: Mapping[str, Any],
    paired_stats: Mapping[str, Any],
    *,
    draws: int,
    boot_seed: int,
    expected_audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    sdir.mkdir(parents=True, exist_ok=True)
    ens_met = {
        ds: {m: rms.compute_cell_metrics(datasets[ds]["ens"][m], datasets[ds]["truth"]) for m in datasets[ds]["methods"]}
        for ds in ("soda", "godas")
    }
    seed_met = {
        ds: {
            m: {s: rms.compute_cell_metrics(datasets[ds]["seeds"][m][s], datasets[ds]["truth"]) for s in rms.SEEDS}
            for m in rms.MULTI_SEED_METHODS
        }
        for ds in ("soda", "godas")
    }

    # bands.csv (5,616 rows)
    bands_rows: List[List[Any]] = []
    for ds in ("soda", "godas"):
        n_yr = int(datasets[ds]["n_years"])
        for bn, sl in rms.BANDS:
            for season in rms.SEASON_LABELS:
                s_sl = slice(None) if season == "ALL" else rms.SEASONS_3.index(season)
                cells = (sl.stop - sl.start) * (rms.N_SEASONS if season == "ALL" else 1)
                for m in datasets[ds]["methods"]:
                    met = ens_met[ds][m]
                    vals = [_fmt_csv_float(float(met[c][sl, s_sl].mean()), allow_nan=(c == "r")) for c in rms.METRIC_COLS]
                    bands_rows.append([ds, bn, season, m, cells, n_yr, *vals])

    # leads.csv (1,584 rows)
    leads_rows: List[List[Any]] = []
    for ds in ("soda", "godas"):
        n_yr = int(datasets[ds]["n_years"])
        for li, ld in enumerate(rms.LEADS):
            for m in datasets[ds]["methods"]:
                met = ens_met[ds][m]
                vals = [_fmt_csv_float(float(met[c][li, :].mean()), allow_nan=(c == "r")) for c in rms.METRIC_COLS]
                leads_rows.append([ds, ld, "ALL", m, rms.N_SEASONS, n_yr, *vals])

    # member_bands.csv (1,260 rows)
    mb_rows: List[List[Any]] = []
    for ds in ("soda", "godas"):
        n_yr = int(datasets[ds]["n_years"])
        for bn, sl in rms.BANDS:
            cells = (sl.stop - sl.start) * rms.N_SEASONS
            for m in rms.MULTI_SEED_METHODS:
                for s in rms.SEEDS:
                    met = seed_met[ds][m][s]
                    vals = [_fmt_csv_float(float(met[c][sl, :].mean()), allow_nan=(c == "r")) for c in rms.METRIC_COLS]
                    mb_rows.append([ds, bn, "ALL", m, s, cells, n_yr, *vals])

    # paired.csv (112 rows)
    paired_rows: List[List[Any]] = []
    for key in rms.ALL_PAIRS:
        it = paired_stats["rows"][key]
        paired_rows.append([
            it["dataset"], it["family"], it["a"], it["b"],
            it["cells"], it["n_years"], it["draws"], it["block_years"],
            _fmt_csv_float(it["delta_rmse"]),
            _fmt_csv_float(it["rmse_low"]),
            _fmt_csv_float(it["rmse_high"]),
            _fmt_csv_float(it["sim_low"]),
            _fmt_csv_float(it["sim_high"]),
            _fmt_csv_float(it["delta_r"], allow_nan=True),
            _fmt_csv_float(it["r_low"], allow_nan=True),
            _fmt_csv_float(it["r_high"], allow_nan=True),
        ])

    specs = (
        ("bands.csv", rms.BANDS_REQUIRED_COLS, bands_rows),
        ("leads.csv", ("dataset", "lead", "season", "method", "cells", "n_years", *rms.METRIC_COLS), leads_rows),
        ("member_bands.csv", ("dataset", "band", "season", "method", "seed", "cells", "n_years", *rms.METRIC_COLS), mb_rows),
        ("paired.csv", rms.PAIRED_REQUIRED_COLS, paired_rows),
    )
    csv_meta: Dict[str, Dict[str, Any]] = {}
    for fn, hdr, rows in specs:
        p = sdir / fn
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(list(hdr))
            w.writerows(rows)
        csv_meta[fn] = {"rows": len(rows), "bytes": int(p.stat().st_size), "sha256": _sha_file(p)}

    fam_meta: Dict[str, Dict[str, Dict[str, Any]]] = {"soda": {}, "godas": {}}
    for ds_name, fam_name, pairs in rms.PAIRED_GROUPS:
        fam_meta[ds_name][fam_name] = {
            "size": len(pairs),
            "sim_half_width": float(paired_stats["sim_half_widths"][(ds_name, fam_name)]),
        }

    n_soda = int(datasets["soda"]["n_years"])
    n_godas = int(datasets["godas"]["n_years"])
    exp = expected_audit or {}
    exp_xp = exp.get("xro_vs_labels_parity")
    exp_afp = exp.get("anchored_full_parity")
    xro_parity = {
        "tol": rms.DEFAULT_ATOL,
        "all_within_tol": True,
        "soda": {
            "early": _make_parity_block_dict(exp_xp["soda"]["early"] if exp_xp else None),
            "final": _make_parity_block_dict(exp_xp["soda"]["final"] if exp_xp else None),
        },
        "godas": {
            "early": _make_parity_block_dict(exp_xp["godas"]["early"] if exp_xp else None),
            "final": _make_parity_block_dict(exp_xp["godas"]["final"] if exp_xp else None),
        },
    }
    anc_full_parity = {
        "tol": rms.DEFAULT_ATOL,
        "all_within_tol": True,
        "soda": _make_parity_block_dict(exp_afp["soda"] if exp_afp else None),
        "godas": _make_parity_block_dict(exp_afp["godas"] if exp_afp else None),
    }

    audit = {
        "script_version": "matched_score_v1",
        "schema_version": rms.SCHEMA_VERSION,
        "script_sha256": _sha_bytes(b"score_matched_steps.py"),
        "n_soda_years": n_soda,
        "soda_year_range": [rms.SODA_FIRST_YEAR, rms.SODA_FIRST_YEAR + n_soda - 1],
        "n_godas_years": n_godas,
        "godas_year_range": [rms.GODAS_FIRST_YEAR, rms.GODAS_FIRST_YEAR + n_godas - 1],
        "n_variants": len(rms.VARIANTS),
        "n_seeds": len(rms.SEEDS),
        "n_matched_runs": len(rms.VARIANTS) * len(rms.SEEDS),
        "n_horizon_runs": len(rms.VARIANTS) * len(rms.SEEDS),
        "n_anchored_runs": len(rms.ANCHORED_MODES) * len(rms.SEEDS),
        "n_soda_methods": len(rms.SODA_METHODS),
        "n_godas_methods": len(rms.GODAS_METHODS),
        "variants": list(rms.VARIANTS),
        "seeds": list(rms.SEEDS),
        "stages": list(rms.STAGES),
        "anchored_methods": list(rms.ANCHORED_EXTRA_METHODS),
        "grid_sha256": exp.get("grid_sha256", _sha_bytes(b"grid.npz")),
        "input_fingerprints": exp.get(
            "input_fingerprints",
            {"matched": _sha_bytes(b"fp-m"), "horizon": _sha_bytes(b"fp-h"), "anchored": _sha_bytes(b"fp-a")},
        ),
        "code_sha256": exp.get(
            "code_sha256",
            {
                "matched": {"train_matched_steps.py": _sha_bytes(b"c-m")},
                "horizon": {"train_horizon.py": _sha_bytes(b"c-h")},
                "anchored": {"train_anchored.py": _sha_bytes(b"c-a")},
            },
        ),
        "xro_vs_labels_parity": xro_parity,
        "anchored_full_parity": anc_full_parity,
        "bootstrap": {
            "draws": draws,
            "block_years": rms.BOOT_BLOCK,
            "seed": boot_seed,
            "band": rms.FOCAL_BAND,
            "season": "ALL",
            "synchronized_per_dataset": True,
            "families": fam_meta,
        },
        "csv_files": csv_meta,
    }
    (sdir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    return audit


@unittest.skipIf(np is None, "numpy is required for paired bootstrap and scores verification tests")
class TestPairedBootstrapAndScoresVerification(unittest.TestCase):
    """Brute-force oracle test for compute_paired_stats and strict verify_scores_dir tests."""

    def _make_synthetic_datasets(self, n_soda: int = 6, n_godas: int = 8) -> Dict[str, Any]:
        rng = np.random.default_rng(20261225)
        soda_truth = rng.normal(0.0, 1.0, size=(22, 12, n_soda)).astype(np.float64)
        godas_truth = rng.normal(0.0, 1.0, size=(22, 12, n_godas)).astype(np.float64)

        soda_seeds: Dict[str, Dict[int, Any]] = {}
        godas_seeds: Dict[str, Dict[int, Any]] = {}
        for idx, m in enumerate(rms.MULTI_SEED_METHODS):
            scale = 0.35 + 0.008 * idx
            soda_seeds[m] = {
                s: (soda_truth + rng.normal(0.0, scale, size=soda_truth.shape)).astype(np.float64)
                for s in rms.SEEDS
            }
            godas_seeds[m] = {
                s: (godas_truth + rng.normal(0.0, scale, size=godas_truth.shape)).astype(np.float64)
                for s in rms.SEEDS
            }
        soda_ens = {m: np.mean([soda_seeds[m][s] for s in rms.SEEDS], axis=0, dtype=np.float64) for m in rms.MULTI_SEED_METHODS}
        godas_ens = {m: np.mean([godas_seeds[m][s] for s in rms.SEEDS], axis=0, dtype=np.float64) for m in rms.MULTI_SEED_METHODS}
        godas_ens["old"] = godas_truth + rng.normal(0.0, 0.55, size=godas_truth.shape)
        godas_ens["ham"] = godas_truth + rng.normal(0.0, 0.60, size=godas_truth.shape)
        return {
            "soda": {"truth": soda_truth, "ens": soda_ens, "seeds": soda_seeds, "methods": rms.SODA_METHODS, "n_years": n_soda},
            "godas": {"truth": godas_truth, "ens": godas_ens, "seeds": godas_seeds, "methods": rms.GODAS_METHODS, "n_years": n_godas},
        }

    def test_compute_paired_stats_matches_bruteforce_oracle(self) -> None:
        ds = self._make_synthetic_datasets(n_soda=6, n_godas=8)
        draws, bseed = 80, 20261225
        got = rms.compute_paired_stats(
            ds["soda"]["ens"], ds["soda"]["truth"],
            ds["godas"]["ens"], ds["godas"]["truth"],
            draws=draws, boot_seed=bseed, chunk=30,
        )
        self.assertEqual(len(got["rows"]), 112)

        # Ensemble-first averaging: ensemble RMSE < mean single-seed RMSE.
        def _focal_rmse(p: Any, t: Any, yr_idx: Optional[Any] = None) -> float:
            ps, ts = p[11:22], t[11:22]
            diff = (ps[:, :, yr_idx] - ts[:, :, yr_idx]) if yr_idx is not None else (ps - ts)
            return float(np.mean(np.sqrt(np.mean(diff ** 2, axis=-1))))

        def _focal_r(p: Any, t: Any, yr_idx: Optional[Any] = None) -> float:
            ps = p[11:22, :, yr_idx] if yr_idx is not None else p[11:22]
            ts = t[11:22, :, yr_idx] if yr_idx is not None else t[11:22]
            pd = ps - ps.mean(axis=-1, keepdims=True)
            td = ts - ts.mean(axis=-1, keepdims=True)
            sdp = np.sqrt((pd * pd).mean(axis=-1))
            sdt = np.sqrt((td * td).mean(axis=-1))
            return float(np.mean((pd * td).mean(axis=-1) / (sdp * sdt)))

        ens_rmse = _focal_rmse(ds["godas"]["ens"]["xro_early"], ds["godas"]["truth"])
        mean_seed_rmse = float(np.mean([_focal_rmse(ds["godas"]["seeds"]["xro_early"][s], ds["godas"]["truth"]) for s in rms.SEEDS]))
        self.assertLess(ens_rmse, mean_seed_rmse)

        # Independent per-draw brute-force oracle across all 5 (dataset, family) groups.
        def _make_idx(n_yr: int) -> Any:
            rs = np.random.RandomState([bseed, 3])
            nb = -(-n_yr // 3)
            return ((rs.randint(0, n_yr, size=(draws, nb))[:, :, None] + np.arange(3)[None, None, :]) % n_yr).reshape(draws, nb * 3)[:, :n_yr]

        idx_by_ds = {"soda": _make_idx(6), "godas": _make_idx(8)}
        b_rmse_oracle: Dict[Tuple[str, str], Any] = {}
        b_r_oracle: Dict[Tuple[str, str], Any] = {}
        p_rmse_oracle: Dict[Tuple[str, str], float] = {}
        p_r_oracle: Dict[Tuple[str, str], float] = {}
        for dname in ("soda", "godas"):
            truth = ds[dname]["truth"]
            idx = idx_by_ds[dname]
            for m in ds[dname]["methods"]:
                pred = ds[dname]["ens"][m]
                p_rmse_oracle[(dname, m)] = _focal_rmse(pred, truth)
                p_r_oracle[(dname, m)] = _focal_r(pred, truth)
                b_rmse_oracle[(dname, m)] = np.array([_focal_rmse(pred, truth, idx[d]) for d in range(draws)], dtype=np.float64)
                b_r_oracle[(dname, m)] = np.array([_focal_r(pred, truth, idx[d]) for d in range(draws)], dtype=np.float64)

        seen_hws = []
        for dname, fam, pairs in rms.PAIRED_GROUPS:
            pt = np.array([p_rmse_oracle[(dname, a)] - p_rmse_oracle[(dname, b)] for a, b in pairs], dtype=np.float64)
            bm = np.column_stack([b_rmse_oracle[(dname, a)] - b_rmse_oracle[(dname, b)] for a, b in pairs])
            hw = float(np.percentile(np.max(np.abs(bm - pt[None, :]), axis=1), 95.0))
            seen_hws.append(hw)
            self.assertAlmostEqual(got["sim_half_widths"][(dname, fam)], hw, places=12)
            for j, (a, b) in enumerate(pairs):
                row = got["rows"][(dname, fam, a, b)]
                lo_m, hi_m = (float(x) for x in np.percentile(bm[:, j], [2.5, 97.5]))
                dr = p_r_oracle[(dname, a)] - p_r_oracle[(dname, b)]
                lo_r, hi_r = (float(x) for x in np.percentile(b_r_oracle[(dname, a)] - b_r_oracle[(dname, b)], [2.5, 97.5]))
                self.assertAlmostEqual(row["delta_rmse"], float(pt[j]), places=12)
                self.assertAlmostEqual(row["rmse_low"], lo_m, places=12)
                self.assertAlmostEqual(row["rmse_high"], hi_m, places=12)
                self.assertAlmostEqual(row["sim_low"], float(pt[j]) - hw, places=12)
                self.assertAlmostEqual(row["sim_high"], float(pt[j]) + hw, places=12)
                self.assertAlmostEqual(row["delta_r"], dr, places=12)
                self.assertAlmostEqual(row["r_low"], lo_r, places=12)
                self.assertAlmostEqual(row["r_high"], hi_r, places=12)

        # Confirm the 5 (dataset, family) groups compute independent simultaneous half-widths.
        self.assertEqual(len({round(h, 10) for h in seen_hws}), 5)

        # Constant-prediction method yields NaN delta_r / r_low / r_high cleanly.
        ds_const = copy.deepcopy(ds)
        ds_const["soda"]["ens"]["blind_early"][:] = 0.25
        got_c = rms.compute_paired_stats(
            ds_const["soda"]["ens"], ds_const["soda"]["truth"],
            ds_const["godas"]["ens"], ds_const["godas"]["truth"],
            draws=20, boot_seed=bseed, chunk=10,
        )
        r_const = got_c["rows"][("soda", "updates", "blind_early", "blind_final")]
        self.assertTrue(math.isnan(r_const["delta_r"]))
        self.assertTrue(math.isnan(r_const["r_low"]))
        self.assertTrue(math.isnan(r_const["r_high"]))
        self.assertTrue(math.isfinite(r_const["delta_rmse"]))

    def test_verify_scores_dir_positive_and_negative(self) -> None:
        ds = self._make_synthetic_datasets(n_soda=6, n_godas=8)
        draws, bseed = 40, 20261225
        paired = rms.compute_paired_stats(
            ds["soda"]["ens"], ds["soda"]["truth"],
            ds["godas"]["ens"], ds["godas"]["truth"],
            draws=draws, boot_seed=bseed, chunk=20,
        )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "scores"
            _write_full_scores_dir(base, ds, paired, draws=draws, boot_seed=bseed)
            res = rms.verify_scores_dir(base, ds, paired, draws=draws, boot_seed=bseed)
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(res["rows_verified"], {"bands.csv": 5616, "leads.csv": 1584, "member_bands.csv": 1260, "paired.csv": 112})

            def _rehash_audit(sdir: Path) -> None:
                a_path = sdir / "audit.json"
                a_obj = json.loads(a_path.read_text(encoding="utf-8"))
                for fn in ("bands.csv", "leads.csv", "member_bands.csv", "paired.csv"):
                    fpath = sdir / fn
                    if fpath.is_file():
                        a_obj["csv_files"][fn]["sha256"] = _sha_file(fpath)
                        a_obj["csv_files"][fn]["bytes"] = int(fpath.stat().st_size)
                a_path.write_text(json.dumps(a_obj, indent=2), encoding="utf-8")

            def _set_csv_cell(sdir: Path, fn: str, row_idx: int, col: str, new_val: str) -> None:
                p = sdir / fn
                with p.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                ci = rows[0].index(col)
                rows[row_idx + 1][ci] = new_val
                with p.open("w", encoding="utf-8", newline="") as fh:
                    csv.writer(fh, lineterminator="\n").writerows(rows)
                _rehash_audit(sdir)

            def _tamper_csv_cell(sdir: Path, fn: str, row_idx: int, col: str, delta: float) -> None:
                p = sdir / fn
                with p.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                ci = rows[0].index(col)
                rows[row_idx + 1][ci] = repr(float(rows[row_idx + 1][ci]) + delta)
                with p.open("w", encoding="utf-8", newline="") as fh:
                    csv.writer(fh, lineterminator="\n").writerows(rows)
                _rehash_audit(sdir)

            # 1. Extra file rejected
            with tempfile.TemporaryDirectory() as td:
                sd = Path(td) / "s"
                _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                (sd / "extra.txt").write_text("stray", encoding="utf-8")
                with self.assertRaises(ValueError):
                    rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 2. Missing file rejected
            with tempfile.TemporaryDirectory() as td:
                sd = Path(td) / "s"
                _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                (sd / "leads.csv").unlink()
                with self.assertRaises(ValueError):
                    rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 3. Tampered paired.csv metrics & CIs
            for col, bump in (
                ("delta_rmse", 1e-8),
                ("rmse_low", 1e-6),
                ("rmse_high", 1e-6),
                ("sim_low", 1e-6),
                ("sim_high", 1e-6),
            ):
                with tempfile.TemporaryDirectory() as td:
                    sd = Path(td) / "s"
                    _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                    _tamper_csv_cell(sd, "paired.csv", 0, col, bump)
                    with self.assertRaises(ValueError):
                        rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 4. Missing row or duplicate row in paired.csv
            with tempfile.TemporaryDirectory() as td:
                sd = Path(td) / "s"
                _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                p = sd / "paired.csv"
                lines = p.read_text(encoding="utf-8").splitlines()
                p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
                _rehash_audit(sd)
                with self.assertRaises(ValueError):
                    rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                # Duplicate row (replace last row with first data row -> 112 rows but duplicate key)
                lines_dup = list(lines[:-1]) + [lines[1]]
                p.write_text("\n".join(lines_dup) + "\n", encoding="utf-8")
                _rehash_audit(sd)
                with self.assertRaises(ValueError):
                    rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 5. Tampered bands.csv / leads.csv / member_bands.csv
            for fn in ("bands.csv", "leads.csv", "member_bands.csv"):
                with tempfile.TemporaryDirectory() as td:
                    sd = Path(td) / "s"
                    _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                    _tamper_csv_cell(sd, fn, 0, "rmse", 1e-8)
                    with self.assertRaises(ValueError):
                        rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 6. Strict full audit.json contract checks (all forged/tampered scenarios rejected)
            with tempfile.TemporaryDirectory() as td:
                sd = Path(td) / "s"
                audit = _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                forged_minimal = {
                    "csv_files": {fn: _sha_file(sd / fn) for fn in ("bands.csv", "leads.csv", "member_bands.csv", "paired.csv")},
                    "bootstrap": {"draws": draws, "seed": bseed, "block_years": rms.BOOT_BLOCK},
                }
                bad_audits: List[Any] = [
                    {},  # empty audit.json
                    forged_minimal,  # forged minimal audit.json with raw hash strings
                    {k: v for k, v in audit.items() if k != "script_version"},
                    {k: v for k, v in audit.items() if k != "schema_version"},
                    {k: v for k, v in audit.items() if k != "script_sha256"},
                    {k: v for k, v in audit.items() if k != "csv_files"},
                    {k: v for k, v in audit.items() if k != "bootstrap"},
                    {k: v for k, v in audit.items() if k != "grid_sha256"},
                    {k: v for k, v in audit.items() if k != "input_fingerprints"},
                    {k: v for k, v in audit.items() if k != "code_sha256"},
                    dict(audit, script_version="wrong_v0"),
                    dict(audit, schema_version="matched_v0"),
                    dict(audit, n_matched_runs=0),
                    dict(audit, n_horizon_runs=0),
                    dict(audit, n_anchored_runs=0),
                    dict(audit, n_soda_methods=34),
                    dict(audit, n_godas_methods=36),
                    dict(audit, n_godas_years=99),
                    dict(audit, godas_year_range=[2010, 2020]),
                    dict(audit, soda_year_range=[1950, 1970]),
                    dict(audit, xro_vs_labels_parity=False),
                    dict(audit, xro_vs_labels_parity=True),
                    dict(audit, anchored_full_parity=False),
                ]
                for mut in (
                    lambda a: a["csv_files"].__setitem__("paired.csv", _sha_file(sd / "paired.csv")),
                    lambda a: a["csv_files"]["paired.csv"].__setitem__("sha256", "0" * 64),
                    lambda a: a["csv_files"]["paired.csv"].pop("sha256"),
                    lambda a: a["csv_files"]["paired.csv"].pop("rows"),
                    lambda a: a["csv_files"]["paired.csv"].pop("bytes"),
                    lambda a: a["csv_files"]["paired.csv"].__setitem__("bytes", 1),
                    lambda a: a["csv_files"].__setitem__("extra.csv", {"rows": 1, "bytes": 1, "sha256": "0" * 64}),
                    lambda a: a["bootstrap"].__setitem__("draws", draws + 1),
                    lambda a: a["bootstrap"].pop("draws"),
                    lambda a: a["bootstrap"].pop("block_years"),
                    lambda a: a["bootstrap"].pop("seed"),
                    lambda a: a["bootstrap"].pop("families"),
                    lambda a: a["bootstrap"].__setitem__("band", "2-6"),
                    lambda a: a["bootstrap"].__setitem__("season", "DJF"),
                    lambda a: a["bootstrap"].__setitem__("synchronized_per_dataset", False),
                    lambda a: a["bootstrap"]["families"]["godas"]["benchmark"].__setitem__("size", 69),
                    lambda a: a["bootstrap"]["families"]["soda"]["updates"].__setitem__(
                        "sim_half_width", a["bootstrap"]["families"]["soda"]["updates"]["sim_half_width"] + 1e-6,
                    ),
                    lambda a: a["bootstrap"]["families"]["soda"].pop("updates"),
                    lambda a: a["xro_vs_labels_parity"].__setitem__("all_within_tol", False),
                    lambda a: a["xro_vs_labels_parity"]["godas"]["final"].pop("ensemble"),
                    lambda a: a["xro_vs_labels_parity"]["godas"]["final"]["S42"].__setitem__("within_tol", False),
                    lambda a: a["xro_vs_labels_parity"]["godas"]["final"]["S42"].__setitem__("max_abs_diff", 1e-4),
                    lambda a: a["anchored_full_parity"].__setitem__("all_within_tol", False),
                    lambda a: a["anchored_full_parity"]["soda"].pop("ensemble"),
                ):
                    ba = copy.deepcopy(audit)
                    mut(ba)
                    bad_audits.append(ba)
                for bad_a in bad_audits:
                    (sd / "audit.json").write_text(json.dumps(bad_a), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 7. Blank or NaN in non-r CSV columns must be rejected
            for fn, col, bad_tok in (
                ("paired.csv", "delta_rmse", ""),
                ("paired.csv", "delta_rmse", "nan"),
                ("bands.csv", "rmse", ""),
                ("bands.csv", "rmse", "NaN"),
            ):
                with tempfile.TemporaryDirectory() as td:
                    sd = Path(td) / "s"
                    _write_full_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)
                    _set_csv_cell(sd, fn, 0, col, bad_tok)
                    with self.assertRaises(ValueError):
                        rms.verify_scores_dir(sd, ds, paired, draws=draws, boot_seed=bseed)

            # 8. Positive test: blank r / delta_r / r_low / r_high for a constant-prediction method is accepted
            ds_const = copy.deepcopy(ds)
            ds_const["soda"]["ens"]["blind_early"][:] = 0.25
            for s in rms.SEEDS:
                ds_const["soda"]["seeds"]["blind_early"][s][:] = 0.25
            paired_const = rms.compute_paired_stats(
                ds_const["soda"]["ens"], ds_const["soda"]["truth"],
                ds_const["godas"]["ens"], ds_const["godas"]["truth"],
                draws=draws, boot_seed=bseed, chunk=20,
            )
            with tempfile.TemporaryDirectory() as td:
                sd = Path(td) / "s_const"
                _write_full_scores_dir(sd, ds_const, paired_const, draws=draws, boot_seed=bseed)
                res_const = rms.verify_scores_dir(sd, ds_const, paired_const, draws=draws, boot_seed=bseed)
                self.assertEqual(res_const["status"], "PASS")


def _write_synthetic_nc(data_dir: Path, source: str, rows: int, seed: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_months = 12 * rows + 24
    sst_full = rng.normal(0.0, 0.8, size=(n_months, 24, 72)).astype(np.float32)
    t300_full = rng.normal(0.0, 0.8, size=(n_months, 24, 72)).astype(np.float32)
    sst_blk = np.empty((rows, 36, 24, 72), dtype=np.float32)
    t300_blk = np.empty((rows, 36, 24, 72), dtype=np.float32)
    for r in range(rows):
        sst_blk[r] = sst_full[12 * r : 12 * r + 36]
        t300_blk[r] = t300_full[12 * r : 12 * r + 36]
    labels = rng.normal(0.0, 1.0, size=(rows, 12, 1, 1)).astype(np.float32)

    in_name = rms.FORMAL_SPEC["sources"][source]["input"]
    lbl_name = rms.FORMAL_SPEC["sources"][source]["label"]
    with netcdf_file(str(data_dir / in_name), "w") as ds:
        ds.createDimension("row", rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
        ds.createVariable("lat", "i", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.int32)
        ds.createVariable("lon", "i", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.int32)
        ds.createVariable("sst", "f", ("row", "lev", "lat", "lon"))[:] = sst_blk
        ds.createVariable("t300", "f", ("row", "lev", "lat", "lon"))[:] = t300_blk
    with netcdf_file(str(data_dir / lbl_name), "w") as ds:
        ds.createDimension("row", rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
        ds.createVariable("pr", "f", ("row", "lev", "lat", "lon"))[:] = labels


@unittest.skipIf(np is None or netcdf_file is None or torch is None, "numpy, scipy, and torch are required for end-to-end replay tests")
class TestEndToEndMatchedReplay(unittest.TestCase):
    """End-to-end synthetic 27x4 replay, real HorizonNet checks, spies, and failure modes."""

    def _make_tiny_model_cls(self) -> Any:
        class _TinyHorizonNet(nn.Module):
            def __init__(self, local: bool, state: bool, season: bool = True) -> None:
                super().__init__()
                self.local = local
                self.state = state
                self.season = season
                self.base = nn.Linear(6, 22)
                self.local_proj = nn.Linear(2, 22) if local else None
                self.state_proj = nn.Linear(10, 22) if state else None
                self.season_proj = nn.Linear(2, 22) if season else None

            def forward(self, x: Any, origin: Any, states: Any) -> Any:
                # x: [B, 3, 2, 24, 72], origin: [B], states: [B, 3, 10]
                feat = x.mean(dim=(3, 4)).reshape(x.shape[0], 6)
                out = self.base(feat)
                if self.local_proj is not None:
                    out = out + self.local_proj(x[:, -1, :, 9:14, 24:57].mean(dim=(2, 3)))
                if self.state_proj is not None:
                    out = out + self.state_proj(states[:, -1, :])
                if self.season_proj is not None:
                    ang = (origin % 12).to(dtype=x.dtype) * (2.0 * math.pi / 12.0)
                    ph = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)
                    out = out + self.season_proj(ph)
                return out

        return _TinyHorizonNet

    @unittest.skipIf(RealHorizonNet is None, "models.horizon.HorizonNet unavailable")
    def test_real_horizon_net_all_five_flag_architectures(self) -> None:
        from validation import replay_horizon as rh

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            _write_synthetic_nc(data_dir, "SODA", rows=6, seed=101)
            soda_spec = dict(rms.FORMAL_SPEC["sources"]["SODA"], rows=6)
            soda_f, soda_y, soda_s = rh.load_source_nc(data_dir, "SODA", soda_spec)
            plan = rh.build_issue_plan(int(soda_f.shape[0]), 4, 6)
            truth = np.ascontiguousarray(np.broadcast_to(soda_y[4:6].T[None, :, :], (22, 12, 2)), dtype=np.float32)

            for variant in ("blind", "shared", "local", "state", "xro"):
                torch.manual_seed(42)
                net = RealHorizonNet(*rms.VARIANT_FLAGS[variant])
                net.eval()
                exp_p = rh._count_params(net)
                wpath = root / f"{variant}.pt"
                torch.save(net.state_dict(), str(wpath))
                loaded = rms._load_and_check_weight(wpath, variant, exp_p, RealHorizonNet)
                pred = rh.replay_model_on_plan(loaded, soda_f, soda_s, plan)
                npz_path = root / f"{variant}_dev.npz"
                np.savez(str(npz_path), truth=truth, early=pred, final=pred)
                errs, _ = rms._verify_matched_npz(npz_path, "dev", truth, {"early": pred, "final": pred}, rms.DEFAULT_ATOL)
                self.assertLessEqual(max(errs.values()), 1e-6)

    def _build_full_synthetic_workspace(self, root: Path, draws: int = 30, boot_seed: int = 20261225) -> Dict[str, Any]:
        from validation import replay_anchored as ra
        from validation import replay_horizon as rh

        torch.set_num_threads(1)
        tiny_cls = self._make_tiny_model_cls()
        soda_rows, godas_rows = 10, 6
        spec: Dict[str, Any] = {
            "ft_epochs": 2,
            "ft_batch_size": 20,
            "dev_issues": 57,
            "post_issues": 141,
            "dev_val_issues": 69,
            "dev_val_valid_targets": 1056,
            "godas_issues": 69,
            "godas_valid_targets": 1056,
            "splits": {
                "soda_dev_train": [0, 3],
                "soda_dev_val": [6, 10],
                "soda_post_train": [0, 10],
                "godas_eval": [2, 6],
            },
            "updates": {
                "dev_early": 2,
                "dev_final": 6,
                "post_early": 5,
                "post_final": 16,
            },
            "sources": {
                "SODA": dict(rms.FORMAL_SPEC["sources"]["SODA"], rows=soda_rows),
                "GODAS": dict(rms.FORMAL_SPEC["sources"]["GODAS"], rows=godas_rows),
            },
        }

        data_dir = root / "data"
        horizon_root = root / "horizon-v1"
        anchored_root = root / "anchored-v1"
        matched_root = root / "matched-v1"
        scores_dir = root / "matched-scores-v1"
        grid_path = root / "grid.npz"

        _write_synthetic_nc(data_dir, "SODA", rows=soda_rows, seed=301)
        _write_synthetic_nc(data_dir, "GODAS", rows=godas_rows, seed=302)
        soda_f, soda_y, soda_s = rh.load_source_nc(data_dir, "SODA", spec["sources"]["SODA"])
        godas_f, godas_y, godas_s = rh.load_source_nc(data_dir, "GODAS", spec["sources"]["GODAS"])
        dev_plan = rh.build_issue_plan(int(soda_f.shape[0]), 6, 10)
        godas_plan = rh.build_issue_plan(int(godas_f.shape[0]), 2, 6)
        soda_truth = np.ascontiguousarray(np.broadcast_to(soda_y[6:10].T[None, :, :], (22, 12, 4)), dtype=np.float32)
        godas_truth = np.ascontiguousarray(np.broadcast_to(godas_y[2:6].T[None, :, :], (22, 12, 4)), dtype=np.float32)

        rng = np.random.default_rng(909)
        horizon_code_sha = {"train_horizon.py": _sha_bytes(b"horizon-code")}
        matched_code_sha = {"train_matched_steps.py": _sha_bytes(b"matched-code")}
        anchored_code_sha = {"train_anchored.py": _sha_bytes(b"anchored-code")}

        # 1. Build matched-v1 (real .pt weights + replayed NPZs) & horizon-v1 (dummy .pt bytes!)
        horizon_meta: Dict[Tuple[str, int], Tuple[str, str]] = {}
        xro_matched_arrays: Dict[int, Dict[str, Dict[str, Any]]] = {}
        xro_horizon_arrays: Dict[int, Dict[str, Any]] = {}

        for vi, variant in enumerate(rms.VARIANTS):
            flags = rms.VARIANT_FLAGS[variant]
            exp_p = rh._count_params(tiny_cls(*flags))
            for seed in rms.SEEDS:
                mdir = matched_root / variant / f"S{seed}"
                mdir.mkdir(parents=True, exist_ok=True)
                ckpts: Dict[str, Any] = {}
                for wi, wname in enumerate(rms.WEIGHT_FILES):
                    torch.manual_seed(1000 * vi + 10 * seed + wi)
                    net = tiny_cls(*flags)
                    net.eval()
                    torch.save(net.state_dict(), str(mdir / wname))
                    ckpts[wname[:-3]] = net

                m_dev_early = rh.replay_model_on_plan(ckpts["dev_early"], soda_f, soda_s, dev_plan)
                m_dev_final = rh.replay_model_on_plan(ckpts["dev_final"], soda_f, soda_s, dev_plan)
                m_post_early = rh.replay_model_on_plan(ckpts["post_early"], godas_f, godas_s, godas_plan)
                m_post_final = rh.replay_model_on_plan(ckpts["post_final"], godas_f, godas_s, godas_plan)
                np.savez(str(mdir / "dev.npz"), truth=soda_truth, early=m_dev_early, final=m_dev_final)
                np.savez(str(mdir / "godas.npz"), truth=godas_truth, early=m_post_early, final=m_post_final)

                if variant == "xro":
                    xro_matched_arrays[seed] = {
                        "dev": {"early": m_dev_early, "final": m_dev_final},
                        "godas": {"early": m_post_early, "final": m_post_final},
                    }

                # Upstream horizon-v1: dummy non-torch bytes in pre.pt!
                hdir = horizon_root / variant / f"S{seed}"
                hdir.mkdir(parents=True, exist_ok=True)
                (hdir / "pre.pt").write_bytes(f"NOT-A-TORCH-FILE-HORIZON-{variant}-{seed}".encode("utf-8"))
                h_pre_s = (soda_truth + rng.normal(0.0, 0.5, size=soda_truth.shape)).astype(np.float32)
                h_pre_g = (godas_truth + rng.normal(0.0, 0.5, size=godas_truth.shape)).astype(np.float32)
                # For non-physics variants, horizon dev/post MUST match matched final!
                h_dev_s = m_dev_final.copy() if variant in rms.NO_PHYS_VARIANTS else (soda_truth + rng.normal(0.0, 0.45, size=soda_truth.shape)).astype(np.float32)
                h_post_g = m_post_final.copy() if variant in rms.NO_PHYS_VARIANTS else (godas_truth + rng.normal(0.0, 0.45, size=godas_truth.shape)).astype(np.float32)
                np.savez(str(hdir / "dev.npz"), truth=soda_truth, pre=h_pre_s, dev=h_dev_s)
                np.savez(str(hdir / "godas.npz"), truth=godas_truth, pre=h_pre_g, post=h_post_g)
                if variant == "xro":
                    xro_horizon_arrays[seed] = {"dev": h_dev_s, "post": h_post_g}
                h_pre_sha = _sha_file(hdir / "pre.pt")
                h_info = {
                    "schema_version": "horizon_v1",
                    "status": "completed",
                    "smoke": False,
                    "variant": variant,
                    "distill_mode": variant if variant in rms.DISTILL_VARIANTS else None,
                    "seed": seed,
                    "model_flags": {"local": flags[0], "state": flags[1], "season": flags[2]},
                    "parameters": exp_p,
                    "sha256": {
                        "code": horizon_code_sha,
                        "weights": {"pre.pt": h_pre_sha},
                        "outputs": {"dev.npz": _sha_file(hdir / "dev.npz"), "godas.npz": _sha_file(hdir / "godas.npz")},
                    },
                    "save_before_eval_proof": {
                        "weights_saved_before_eval": True,
                        "godas_opened": True,
                        "weights_unchanged_after_eval": True,
                        "pre_eval_weight_sha256": {"pre.pt": h_pre_sha},
                        "post_eval_weight_sha256": {"pre.pt": h_pre_sha},
                    },
                }
                (hdir / "run.json").write_text(json.dumps(h_info, indent=2, sort_keys=True), encoding="utf-8")
                h_run_sha = _sha_file(hdir / "run.json")
                horizon_meta[(variant, seed)] = (h_pre_sha, h_run_sha)

                # Write matched-v1 run.json aligned with horizon-v1 hashes and actual files
                w_hashes = {fn: _sha_file(mdir / fn) for fn in rms.WEIGHT_FILES}
                o_hashes = {fn: _sha_file(mdir / fn) for fn in rms.OUTPUT_FILES}
                step_det = {
                    "dev": {"early_step": 2, "early_epoch": 1, "steps_per_epoch": 3, "total_steps": 6},
                    "post": {"early_step": 5, "early_epoch": 1, "steps_per_epoch": 8, "total_steps": 16},
                }
                m_info = {
                    "schema_version": "matched_v1",
                    "status": "completed",
                    "variant": variant,
                    "seed": seed,
                    "model_flags": {"local": flags[0], "state": flags[1], "season": flags[2]},
                    "parameters": exp_p,
                    "steps": {"dev": [2, 6], "post": [5, 16]},
                    "step_details": step_det,
                    "source": {"run.json": h_run_sha, "pre.pt": h_pre_sha},
                    "samples": {"dev_issues": 57, "post_issues": 141},
                    "epoch_losses": _make_zero_phys_losses(2),
                    "hyperparams": {
                        "ft_epochs": 2, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0,
                        "ft_batch_size": 20, "early_steps": {"dev": 2, "post": 5},
                        "order_seed": seed + 1, "lambda_schedule": {"dev": [0.0, 0.0], "post": [0.0, 0.0]},
                        "splits": {k: list(v) for k, v in spec["splits"].items()}, "threads": 1, "deterministic": True,
                    },
                    "output_keys": {"dev.npz": ["truth", "early", "final"], "godas.npz": ["truth", "early", "final"]},
                    "sha256": {"code": matched_code_sha, "weights": w_hashes, "outputs": o_hashes},
                    "weights_saved_before_eval": True,
                    "save_before_eval_proof": {
                        "weights_saved_before_eval": True, "weights_saved_at_monotonic": 10.0,
                        "dev_eval_started_at_monotonic": 11.0, "godas_opened": True,
                        "godas_opened_at_monotonic": 12.0, "pre_eval_weight_sha256": w_hashes,
                        "post_eval_weight_sha256": w_hashes, "weights_unchanged_after_eval": True,
                    },
                }
                (mdir / "run.json").write_text(json.dumps(m_info, indent=2, sort_keys=True), encoding="utf-8")

        # 2. Build anchored-v1 (4 modes x 3 seeds, dummy non-torch bytes in .pt files!)
        for mode in rms.ANCHORED_MODES:
            tot, tr = ra.MODE_PARAMS[mode]
            lam = ra.expected_lambda_schedule(mode, 2)
            for seed in rms.SEEDS:
                adir = anchored_root / mode / f"S{seed}"
                adir.mkdir(parents=True, exist_ok=True)
                aw_hashes: Dict[str, str] = {}
                for fn in rms.WEIGHT_FILES:
                    (adir / fn).write_bytes(f"NOT-A-TORCH-FILE-ANCHORED-{mode}-{seed}-{fn}".encode("utf-8"))
                    aw_hashes[fn] = _sha_file(adir / fn)

                if mode == "labels":
                    de_s = xro_matched_arrays[seed]["dev"]["early"].copy()
                    df_s = xro_matched_arrays[seed]["dev"]["final"].copy()
                    pe_g = xro_matched_arrays[seed]["godas"]["early"].copy()
                    pf_g = xro_matched_arrays[seed]["godas"]["final"].copy()
                elif mode == "full":
                    de_s = (soda_truth + rng.normal(0.0, 0.42, size=soda_truth.shape)).astype(np.float32)
                    df_s = xro_horizon_arrays[seed]["dev"].copy()
                    pe_g = (godas_truth + rng.normal(0.0, 0.42, size=godas_truth.shape)).astype(np.float32)
                    pf_g = xro_horizon_arrays[seed]["post"].copy()
                else:
                    de_s = (soda_truth + rng.normal(0.0, 0.42, size=soda_truth.shape)).astype(np.float32)
                    df_s = (soda_truth + rng.normal(0.0, 0.40, size=soda_truth.shape)).astype(np.float32)
                    pe_g = (godas_truth + rng.normal(0.0, 0.42, size=godas_truth.shape)).astype(np.float32)
                    pf_g = (godas_truth + rng.normal(0.0, 0.40, size=godas_truth.shape)).astype(np.float32)
                de_g = (godas_truth + rng.normal(0.0, 0.43, size=godas_truth.shape)).astype(np.float32)
                df_g = (godas_truth + rng.normal(0.0, 0.41, size=godas_truth.shape)).astype(np.float32)

                if mode == "full":
                    dm_s = (soda_truth + rng.normal(0.0, 0.39, size=soda_truth.shape)).astype(np.float32)
                    dm_g = (godas_truth + rng.normal(0.0, 0.39, size=godas_truth.shape)).astype(np.float32)
                    pm_g = (godas_truth + rng.normal(0.0, 0.38, size=godas_truth.shape)).astype(np.float32)
                    np.savez(str(adir / "dev.npz"), truth=soda_truth, dev_early=de_s, dev_final=df_s, dev_mid=dm_s)
                    np.savez(str(adir / "godas.npz"), truth=godas_truth, dev_early=de_g, dev_final=df_g, dev_mid=dm_g, post_early=pe_g, post_final=pf_g, post_mid=pm_g)
                else:
                    np.savez(str(adir / "dev.npz"), truth=soda_truth, dev_early=de_s, dev_final=df_s)
                    np.savez(str(adir / "godas.npz"), truth=godas_truth, dev_early=de_g, dev_final=df_g, post_early=pe_g, post_final=pf_g)

                ao_hashes = {fn: _sha_file(adir / fn) for fn in rms.OUTPUT_FILES}
                xro_pre_sha, xro_run_sha = horizon_meta[("xro", seed)]
                ep_losses = {}
                for st in ("dev", "post"):
                    rows_l = []
                    for idx_e, lv in enumerate(lam, start=1):
                        obs = 0.4 + 0.01 * idx_e
                        if mode == "labels":
                            dist, loss = None, obs
                        else:
                            dist = 0.3
                            loss = obs if lv == 0.0 else (1.0 - lv) * obs + lv * dist
                        rows_l.append({"epoch": idx_e, "lambda": float(lv), "loss": float(loss), "obs_mse": float(obs), "distill_mse": dist})
                    ep_losses[st] = rows_l
                a_info = {
                    "schema_version": "anchored_v1",
                    "status": "completed",
                    "mode": mode,
                    "seed": seed,
                    "source_xro": {"variant": "xro", "seed": seed, "pre_pt_sha256": xro_pre_sha, "run_json_sha256": xro_run_sha},
                    "parameters": {"total": tot, "trainable": tr, "frozen": tot - tr},
                    "hyperparams": {
                        "ft_epochs": 2, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0,
                        "ft_batch_size": 20, "early_steps": {"dev": 2, "post": 5},
                        "order_seed": seed + 1, "adapter_init_seed": seed + 20 if mode == "adapter" else None,
                        "lambda_schedule": {"dev": list(lam), "post": list(lam)},
                        "splits": {k: list(v) for k, v in spec["splits"].items()}, "threads": 1, "deterministic": True,
                    },
                    "samples": {
                        "dev_issues": 57, "post_issues": 141,
                        "soda_dev_phys_months": None if mode == "labels" else 24 + 12 * 3,
                        "soda_post_phys_months": None if mode == "labels" else 24 + 12 * 10,
                    },
                    "steps": {
                        "dev": {"early_step": 2, "early_epoch": 1, "steps_per_epoch": 3, "total_steps": 6},
                        "post": {"early_step": 5, "early_epoch": 1, "steps_per_epoch": 8, "total_steps": 16},
                    },
                    "epoch_losses": ep_losses,
                    "sha256": {"code": anchored_code_sha, "source": {"pre.pt": xro_pre_sha, "run.json": xro_run_sha}, "weights": aw_hashes, "outputs": ao_hashes},
                    "save_before_eval_proof": {
                        "weights_saved_before_eval": True, "weights_saved_at_monotonic": 10.0,
                        "dev_eval_started_at_monotonic": 11.0, "godas_opened": True,
                        "godas_opened_at_monotonic": 12.0, "pre_eval_weight_sha256": aw_hashes,
                        "post_eval_weight_sha256": aw_hashes, "weights_unchanged_after_eval": True,
                    },
                }
                (adir / "run.json").write_text(json.dumps(a_info, indent=2, sort_keys=True), encoding="utf-8")

        # 3. Build grid.npz (23 leads: lead 1 dummy + leads 2..23 matching godas_truth)
        pad = np.zeros((1, 12, 4), dtype=np.float32)
        g_truth23 = np.concatenate([pad, godas_truth], axis=0)
        g_post23 = np.concatenate([pad, (godas_truth + rng.normal(0.0, 0.52, size=godas_truth.shape)).astype(np.float32)], axis=0)
        g_ham23 = np.concatenate([pad, (godas_truth + rng.normal(0.0, 0.56, size=godas_truth.shape)).astype(np.float32)], axis=0)
        np.savez(str(grid_path), truth=g_truth23, post=g_post23, ham=g_ham23)

        # 4. Generate matched-scores-v1 matching the workspace
        h_data = rms.check_horizon_sources(horizon_root, soda_truth, godas_truth)
        a_data = rms.check_anchored_sources(anchored_root, h_data, soda_truth, godas_truth, spec=spec)
        gr_data = rms.load_grid_baselines(grid_path, godas_truth)
        m_data = {}
        for v in rms.VARIANTS:
            for s in rms.SEEDS:
                md = matched_root / v / f"S{s}"
                m_data[(v, s)] = {
                    "run_json_sha256": _sha_file(md / "run.json"),
                    "dev_sha256": _sha_file(md / "dev.npz"),
                    "godas_sha256": _sha_file(md / "godas.npz"),
                    "dev": rms._load_float32_npz(md / "dev.npz", rms.MATCHED_NPZ_KEYS, soda_truth, forbid_post=True),
                    "godas": rms._load_float32_npz(md / "godas.npz", rms.MATCHED_NPZ_KEYS, godas_truth),
                }
        datasets = rms.assemble_methods(h_data, a_data, m_data, gr_data, soda_truth, godas_truth)
        paired_stats = rms.compute_paired_stats(
            datasets["soda"]["ens"], soda_truth,
            datasets["godas"]["ens"], godas_truth,
            draws=draws, boot_seed=boot_seed, chunk=15,
        )
        expected_audit = {
            "grid_sha256": gr_data["grid_sha256"],
            "input_fingerprints": {
                "matched": rms._compute_fingerprint([
                    (v, f"S{s}", m["run_json_sha256"], m["dev_sha256"], m["godas_sha256"])
                    for (v, s), m in m_data.items()
                ]),
                "horizon": rms._compute_fingerprint([
                    (v, f"S{s}", h["run_json_sha256"], h["dev_sha256"], h["godas_sha256"])
                    for (v, s), h in h_data.items()
                ]),
                "anchored": rms._compute_fingerprint([
                    (mode, f"S{s}", ah["run_json_sha256"], ah["dev_sha256"], ah["godas_sha256"])
                    for (mode, s), ah in a_data["hashes"].items()
                ]),
            },
            "code_sha256": {
                "matched": matched_code_sha,
                "horizon": horizon_code_sha,
                "anchored": anchored_code_sha,
            },
            "xro_vs_labels_parity": {
                "soda": {
                    "early": rms._compute_parity_block(
                        {s: m_data[("xro", s)]["dev"]["early"] for s in rms.SEEDS},
                        {s: a_data["dev"][("labels", s)]["dev_early"] for s in rms.SEEDS},
                    ),
                    "final": rms._compute_parity_block(
                        {s: m_data[("xro", s)]["dev"]["final"] for s in rms.SEEDS},
                        {s: a_data["dev"][("labels", s)]["dev_final"] for s in rms.SEEDS},
                    ),
                },
                "godas": {
                    "early": rms._compute_parity_block(
                        {s: m_data[("xro", s)]["godas"]["early"] for s in rms.SEEDS},
                        {s: a_data["godas"][("labels", s)]["post_early"] for s in rms.SEEDS},
                    ),
                    "final": rms._compute_parity_block(
                        {s: m_data[("xro", s)]["godas"]["final"] for s in rms.SEEDS},
                        {s: a_data["godas"][("labels", s)]["post_final"] for s in rms.SEEDS},
                    ),
                },
            },
            "anchored_full_parity": {
                "soda": rms._compute_parity_block(
                    {s: a_data["dev"][("full", s)]["dev_final"] for s in rms.SEEDS},
                    {s: h_data[("xro", s)]["dev"]["dev"] for s in rms.SEEDS},
                ),
                "godas": rms._compute_parity_block(
                    {s: a_data["godas"][("full", s)]["post_final"] for s in rms.SEEDS},
                    {s: h_data[("xro", s)]["godas"]["post"] for s in rms.SEEDS},
                ),
            },
        }
        _write_full_scores_dir(
            scores_dir, datasets, paired_stats, draws=draws, boot_seed=boot_seed, expected_audit=expected_audit,
        )

        return {
            "spec": spec,
            "tiny_cls": tiny_cls,
            "data_dir": data_dir,
            "horizon_root": horizon_root,
            "anchored_root": anchored_root,
            "matched_root": matched_root,
            "scores_dir": scores_dir,
            "grid_path": grid_path,
            "draws": draws,
            "boot_seed": boot_seed,
        }

    def _update_npz_and_manifest_sha(self, rdir: Path, npz_name: str, arrays: Mapping[str, Any]) -> None:
        np.savez(str(rdir / npz_name), **arrays)
        rj = rdir / "run.json"
        info = json.loads(rj.read_text(encoding="utf-8"))
        info["sha256"]["outputs"][npz_name] = _sha_file(rdir / npz_name)
        rj.write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")

    def test_full_27x4_end_to_end_cli_spies_and_failure_modes(self) -> None:
        import scipy.io
        from validation import replay_horizon as rh

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = self._build_full_synthetic_workspace(root)

            # 1. Full end-to-end PASS + spies confirming NO CMIP5 and NO upstream torch.load!
            opened_nc: List[str] = []
            loaded_pt: List[str] = []
            real_nc = scipy.io.netcdf_file
            real_tload = torch.load

            def _spy_nc(filename: Any, *args: Any, **kwargs: Any) -> Any:
                opened_nc.append(str(filename))
                return real_nc(filename, *args, **kwargs)

            def _spy_tload(f: Any, *args: Any, **kwargs: Any) -> Any:
                loaded_pt.append(str(f))
                return real_tload(f, *args, **kwargs)

            with mock.patch.object(scipy.io, "netcdf_file", side_effect=_spy_nc), mock.patch.object(torch, "load", side_effect=_spy_tload):
                report = rms.audit_matched_steps(
                    ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                    ws["grid_path"], ws["data_dir"],
                    scores_dir=ws["scores_dir"], draws=ws["draws"], boot_seed=ws["boot_seed"],
                    spec=ws["spec"], model_cls=ws["tiny_cls"],
                )
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["totals"]["matched_tasks_verified"], 27)
            self.assertEqual(report["totals"]["weights_replayed"], 108)
            self.assertEqual(report["totals"]["paired_rows_computed"], 112)
            self.assertEqual(report["scores_check"]["status"], "PASS")

            # Verify CMIP5 was NEVER opened (only 2 SODA + 2 GODAS files).
            self.assertEqual(len(opened_nc), 4)
            self.assertTrue(all("CMIP" not in p.upper() for p in opened_nc))
            # Verify torch.load was called EXACTLY 108 times, ONLY under matched-v1 (NEVER horizon-v1 / anchored-v1).
            self.assertEqual(len(loaded_pt), 108)
            m_root_resolved = ws["matched_root"].resolve()
            for p_str in loaded_pt:
                self.assertIn(m_root_resolved, Path(p_str).resolve().parents)

            # 2. Real main() CLI invocation prints PASS: and writes ZERO files.
            before_files = sorted(str(p) for p in root.rglob("*"))
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with mock.patch.object(rms, "FORMAL_SPEC", ws["spec"]), \
                 mock.patch.object(rh, "_import_horizon_net", return_value=ws["tiny_cls"]), \
                 contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = rms.main([
                    "--runs-root", str(ws["matched_root"]),
                    "--horizon", str(ws["horizon_root"]),
                    "--anchored", str(ws["anchored_root"]),
                    "--grid", str(ws["grid_path"]),
                    "--data", str(ws["data_dir"]),
                    "--scores", str(ws["scores_dir"]),
                    "--draws", str(ws["draws"]),
                    "--boot-seed", str(ws["boot_seed"]),
                ])
            self.assertEqual(rc, 0, f"stderr={err_buf.getvalue()}")
            self.assertTrue(out_buf.getvalue().startswith("PASS:"))
            self.assertEqual(sorted(str(p) for p in root.rglob("*")), before_files)

            # 3. Replay perturbation: +1e-5 passes (atol=2e-5), +3e-5 fails!
            ro_dir = ws["matched_root"] / "ro" / "S42"
            with np.load(str(ro_dir / "godas.npz"), allow_pickle=False) as z:
                orig_ro = {k: np.array(z[k], copy=True) for k in z.files}
            try:
                p_ok = dict(orig_ro, final=(orig_ro["final"] + np.float32(1e-5)).astype(np.float32))
                self._update_npz_and_manifest_sha(ro_dir, "godas.npz", p_ok)
                rep_ok = rms.audit_matched_steps(
                    ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                    ws["grid_path"], ws["data_dir"],
                    skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                    spec=ws["spec"], model_cls=ws["tiny_cls"],
                )
                self.assertEqual(rep_ok["status"], "PASS")

                p_bad = dict(orig_ro, final=(orig_ro["final"] + np.float32(3e-5)).astype(np.float32))
                self._update_npz_and_manifest_sha(ro_dir, "godas.npz", p_bad)
                with self.assertRaisesRegex(ValueError, "max_abs_err"):
                    rms.audit_matched_steps(
                        ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                        ws["grid_path"], ws["data_dir"],
                        skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                        spec=ws["spec"], model_cls=ws["tiny_cls"],
                    )
            finally:
                self._update_npz_and_manifest_sha(ro_dir, "godas.npz", orig_ro)

            # 4. Breaking xro vs anchored-v1/labels parity (+3e-5) fails!
            lbl_dir = ws["anchored_root"] / "labels" / "S42"
            with np.load(str(lbl_dir / "godas.npz"), allow_pickle=False) as z:
                orig_lbl = {k: np.array(z[k], copy=True) for k in z.files}
            try:
                bad_lbl = dict(orig_lbl, post_final=(orig_lbl["post_final"] + np.float32(3e-5)).astype(np.float32))
                self._update_npz_and_manifest_sha(lbl_dir, "godas.npz", bad_lbl)
                with self.assertRaisesRegex(ValueError, "Cross-run parity failed"):
                    rms.audit_matched_steps(
                        ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                        ws["grid_path"], ws["data_dir"],
                        skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                        spec=ws["spec"], model_cls=ws["tiny_cls"],
                    )
            finally:
                self._update_npz_and_manifest_sha(lbl_dir, "godas.npz", orig_lbl)

            # 5. Breaking blind/shared/local/state/both final vs horizon-v1 dev/post parity (+3e-5) fails!
            h_both = ws["horizon_root"] / "both" / "S42"
            with np.load(str(h_both / "dev.npz"), allow_pickle=False) as z:
                orig_hb = {k: np.array(z[k], copy=True) for k in z.files}
            m_both_rj = ws["matched_root"] / "both" / "S42" / "run.json"
            orig_m_both_txt = m_both_rj.read_text(encoding="utf-8")
            try:
                bad_hb = dict(orig_hb, dev=(orig_hb["dev"] + np.float32(3e-5)).astype(np.float32))
                self._update_npz_and_manifest_sha(h_both, "dev.npz", bad_hb)
                # Keep source run.json sha aligned so we test parity specifically.
                m_info = json.loads(orig_m_both_txt)
                m_info["source"]["run.json"] = _sha_file(h_both / "run.json")
                m_both_rj.write_text(json.dumps(m_info, indent=2, sort_keys=True), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Cross-run parity failed"):
                    rms.audit_matched_steps(
                        ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                        ws["grid_path"], ws["data_dir"],
                        skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                        spec=ws["spec"], model_cls=ws["tiny_cls"],
                    )
            finally:
                self._update_npz_and_manifest_sha(h_both, "dev.npz", orig_hb)
                m_both_rj.write_text(orig_m_both_txt, encoding="utf-8")

            # 6. post key leakage in dev.npz fails!
            bl_dir = ws["matched_root"] / "blind" / "S42"
            with np.load(str(bl_dir / "dev.npz"), allow_pickle=False) as z:
                orig_bl = {k: np.array(z[k], copy=True) for k in z.files}
            try:
                leak_bl = dict(orig_bl, post_final=orig_bl["final"].copy())
                self._update_npz_and_manifest_sha(bl_dir, "dev.npz", leak_bl)
                with self.assertRaisesRegex(ValueError, "forbidden post"):
                    rms.audit_matched_steps(
                        ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                        ws["grid_path"], ws["data_dir"],
                        skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                        spec=ws["spec"], model_cls=ws["tiny_cls"],
                    )
            finally:
                self._update_npz_and_manifest_sha(bl_dir, "dev.npz", orig_bl)

            # 7. Truth mismatch in dev.npz fails, and truth mismatch in grid.npz fails!
            try:
                bad_truth_bl = dict(orig_bl, truth=(orig_bl["truth"] + np.float32(1e-4)).astype(np.float32))
                self._update_npz_and_manifest_sha(bl_dir, "dev.npz", bad_truth_bl)
                with self.assertRaisesRegex(ValueError, "truth mismatch"):
                    rms.audit_matched_steps(
                        ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                        ws["grid_path"], ws["data_dir"],
                        skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                        spec=ws["spec"], model_cls=ws["tiny_cls"],
                    )
            finally:
                self._update_npz_and_manifest_sha(bl_dir, "dev.npz", orig_bl)

            with np.load(str(ws["grid_path"]), allow_pickle=False) as z:
                orig_grid = {k: np.array(z[k], copy=True) for k in z.files}
            try:
                bad_grid = dict(orig_grid, truth=(orig_grid["truth"] + np.float32(1e-4)).astype(np.float32))
                np.savez(str(ws["grid_path"]), **bad_grid)
                with self.assertRaisesRegex(ValueError, "truth\\[1:\\] mismatch"):
                    rms.audit_matched_steps(
                        ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                        ws["grid_path"], ws["data_dir"],
                        skip_scores=True, draws=ws["draws"], boot_seed=ws["boot_seed"],
                        spec=ws["spec"], model_cls=ws["tiny_cls"],
                    )
            finally:
                np.savez(str(ws["grid_path"]), **orig_grid)

            # 8. End-to-end audit.json cross-check failures (grid_sha256, input_fingerprints, code_sha256, parity diff)
            audit_path = ws["scores_dir"] / "audit.json"
            orig_audit_txt = audit_path.read_text(encoding="utf-8")
            try:
                for mut in (
                    lambda a: a.__setitem__("grid_sha256", "0" * 64),
                    lambda a: a["input_fingerprints"].__setitem__("matched", "0" * 64),
                    lambda a: a["code_sha256"].__setitem__("matched", {"train_matched_steps.py": "0" * 64}),
                    lambda a: a["xro_vs_labels_parity"]["godas"]["final"]["S42"].__setitem__("max_abs_diff", 1e-6),
                ):
                    bad_a = json.loads(orig_audit_txt)
                    mut(bad_a)
                    audit_path.write_text(json.dumps(bad_a, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rms.audit_matched_steps(
                            ws["matched_root"], ws["horizon_root"], ws["anchored_root"],
                            ws["grid_path"], ws["data_dir"],
                            scores_dir=ws["scores_dir"], draws=ws["draws"], boot_seed=ws["boot_seed"],
                            spec=ws["spec"], model_cls=ws["tiny_cls"],
                        )
            finally:
                audit_path.write_text(orig_audit_txt, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
