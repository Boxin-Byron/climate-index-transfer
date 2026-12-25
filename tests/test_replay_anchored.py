"""Unit tests for validation.replay_anchored using pure synthetic inputs only.

Top-level imports are pure Python 3.9 stdlib plus validation.replay_anchored so
stdlib/AST/CLI/manifest/output-guard tests run even when numpy, scipy, torch,
or models.anchored are unavailable. Tests requiring optional packages skip
cleanly via unittest.SkipTest / @unittest.skipIf. Never accesses real data.
"""

import ast
import contextlib
import copy
import csv
from hashlib import sha256
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_anchored as ra  # noqa: E402


def _opt_import(module_name: str, attr: Optional[str] = None) -> Any:
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr) if attr is not None else mod
    except Exception:
        return None


np = _opt_import("numpy")
torch = _opt_import("torch")
nn = _opt_import("torch.nn")
F = _opt_import("torch.nn.functional")
real_build_model = _opt_import("models.anchored", "build_model")

STDLIB_TOP_ALLOWED = frozenset((
    "argparse", "collections", "contextlib", "csv", "hashlib",
    "json", "math", "os", "pathlib", "sys", "typing",
))
ALLOWED_LAZY_MODULES = frozenset((
    "numpy", "torch", "models.anchored", "models.horizon", "scripts.horizon_data",
))
FORBIDDEN_PREFIXES = ("scripts.train_", "scripts.score_", "train_", "score_")


def _sha_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _make_epoch_losses(mode: str, ft_epochs: int) -> Dict[str, List[Dict[str, Any]]]:
    lams = ra.expected_lambda_schedule(mode, ft_epochs)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for st in ("dev", "post"):
        rows: List[Dict[str, Any]] = []
        for idx, lam in enumerate(lams, start=1):
            obs = 0.4 + 0.01 * idx
            if mode == "labels":
                dist, loss = None, obs
            else:
                dist = 0.25 + 0.005 * idx
                loss = obs if lam == 0.0 else (1.0 - lam) * obs + lam * dist
            rows.append({"epoch": idx, "lambda": float(lam), "loss": float(loss), "obs_mse": float(obs), "distill_mse": dist})
        out[st] = rows
    return out


def _make_xro_dir(horizon_root: Path, seed: int) -> Tuple[Path, str, str]:
    rdir = Path(horizon_root) / "xro" / f"S{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    pre_b = f"xro-pre-{seed}".encode("utf-8")
    dev_b = f"xro-dev-{seed}".encode("utf-8")
    god_b = f"xro-godas-{seed}".encode("utf-8")
    (rdir / "pre.pt").write_bytes(pre_b)
    (rdir / "dev.npz").write_bytes(dev_b)
    (rdir / "godas.npz").write_bytes(god_b)
    pre_sha = _sha_bytes(pre_b)
    info = {
        "schema_version": "horizon_v1", "status": "completed", "smoke": False,
        "variant": "xro", "distill_mode": "xro", "seed": seed, "parameters": ra.PRE_PARAMS,
        "sha256": {
            "weights": {"pre.pt": pre_sha},
            "outputs": {"dev.npz": _sha_bytes(dev_b), "godas.npz": _sha_bytes(god_b)},
        },
        "save_before_eval_proof": {
            "weights_saved_before_eval": True, "godas_opened": True, "weights_unchanged_after_eval": True,
            "pre_eval_weight_sha256": {"pre.pt": pre_sha}, "post_eval_weight_sha256": {"pre.pt": pre_sha},
        },
    }
    rj_path = rdir / "run.json"
    rj_path.write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    return rdir, pre_sha, ra._file_sha256(rj_path)


def _make_anchored_manifest_dir(
    root: Path, mode: str = "adapter", seed: int = 42,
    pre_sha: Optional[str] = None, src_run_sha: Optional[str] = None,
    *, spec: Optional[Mapping[str, Any]] = None, code_sha: Optional[Mapping[str, str]] = None,
) -> Tuple[Path, Dict[str, Any], str, str]:
    cfg = ra.FORMAL_SPEC if spec is None else spec
    rdir = Path(root) / mode / f"S{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    p_sha = _sha_bytes(f"pre-{seed}".encode("utf-8")) if pre_sha is None else pre_sha
    r_sha = _sha_bytes(f"src-run-{seed}".encode("utf-8")) if src_run_sha is None else src_run_sha
    w_hashes: Dict[str, str] = {}
    for fn in ra.WEIGHT_FILES:
        b = f"w-{mode}-{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(b)
        w_hashes[fn] = _sha_bytes(b)
    o_hashes: Dict[str, str] = {}
    for fn in ra.OUTPUT_FILES:
        b = f"o-{mode}-{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(b)
        o_hashes[fn] = _sha_bytes(b)

    ft_ep, ft_bs = int(cfg["ft_epochs"]), int(cfg["ft_batch_size"])
    dev_bpe, post_bpe = -(-int(cfg["dev_issues"]) // ft_bs), -(-int(cfg["post_issues"]) // ft_bs)
    tot, tr = ra.MODE_PARAMS[mode]
    lam = ra.expected_lambda_schedule(mode, ft_ep)
    splits = {k: list(v) for k, v in cfg["splits"].items()}
    upd = {k: int(v) for k, v in cfg["updates"].items()}
    c_sha = {"train_anchored.py": _sha_bytes(b"code-ta"), "anchored.py": _sha_bytes(b"code-ma")} if code_sha is None else dict(code_sha)
    info: Dict[str, Any] = {
        "schema_version": "anchored_v1", "status": "completed", "mode": mode, "seed": seed,
        "source_xro": {"variant": "xro", "seed": seed, "pre_pt_sha256": p_sha, "run_json_sha256": r_sha},
        "parameters": {"total": tot, "trainable": tr, "frozen": tot - tr},
        "hyperparams": {
            "ft_epochs": ft_ep, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0,
            "ft_batch_size": ft_bs, "early_steps": {"dev": upd["dev_early"], "post": upd["post_early"]},
            "order_seed": seed + 1, "adapter_init_seed": seed + 20 if mode == "adapter" else None,
            "lambda_schedule": {"dev": list(lam), "post": list(lam)},
            "splits": splits, "threads": 1, "deterministic": True,
        },
        "samples": {
            "dev_issues": int(cfg["dev_issues"]), "post_issues": int(cfg["post_issues"]),
            "soda_dev_phys_months": None if mode == "labels" else 24 + 12 * splits["soda_dev_train"][1],
            "soda_post_phys_months": None if mode == "labels" else 24 + 12 * splits["soda_post_train"][1],
        },
        "steps": {
            "dev": {"early_step": upd["dev_early"], "early_epoch": 1, "steps_per_epoch": dev_bpe, "total_steps": upd["dev_final"]},
            "post": {"early_step": upd["post_early"], "early_epoch": 1, "steps_per_epoch": post_bpe, "total_steps": upd["post_final"]},
        },
        "epoch_losses": _make_epoch_losses(mode, ft_ep),
        "sha256": {"code": c_sha, "source": {"pre.pt": p_sha, "run.json": r_sha}, "weights": dict(w_hashes), "outputs": dict(o_hashes)},
        "save_before_eval_proof": {
            "weights_saved_before_eval": True, "weights_saved_at_monotonic": 10.0,
            "dev_eval_started_at_monotonic": 11.0, "godas_opened": True,
            "godas_opened_at_monotonic": 12.0, "pre_eval_weight_sha256": dict(w_hashes),
            "post_eval_weight_sha256": dict(w_hashes), "weights_unchanged_after_eval": True,
        },
    }
    (rdir / "run.json").write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    return rdir, info, p_sha, r_sha


def _write_scores_dir(
    sdir: Path, focal: Mapping[str, Any], draws: int, boot_seed: int,
    *, rows_override: Optional[List[List[Any]]] = None, audit_override: Optional[Dict[str, Any]] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    sdir.mkdir(parents=True, exist_ok=True)
    if rows_override is None:
        rows: List[List[Any]] = []
        for it in focal["comparisons"]:
            rows.append([
                "godas_full", "13-23", "ALL", "rmse", "adapter_final",
                ra.SCORE_BASE_ALIAS[(it["b"], it["b_stage"])],
                3, draws, int(focal["n_years"]), 132,
                repr(it["delta"]), repr(it["ci_low"]), repr(it["ci_high"]),
                4, repr(it["sim_half_width"]), repr(it["sim_low"]), repr(it["sim_high"]),
                repr(it["seed42_delta"]), repr(it["seed43_delta"]), repr(it["seed44_delta"]),
            ])
    else:
        rows = rows_override
    csv_path = sdir / "primary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(ra.PRIMARY_HEADER))
        w.writerows(rows)
    audit = {
        "script_version": "anchored_score_v1",
        "bootstrap": {
            "block_years": 3, "draws": draws, "seed": boot_seed,
            "simultaneous_dataset": "godas_full", "simultaneous_band": "13-23", "simultaneous_family_size": 4,
        },
        "csv_files": {"primary.csv": {"rows": len(rows), "sha256": ra._file_sha256(csv_path)}},
    }
    if audit_override is not None:
        audit = audit_override
    (sdir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    return rows, audit


class TestStdlibAndContracts(unittest.TestCase):
    """Pure-stdlib tests for AST import isolation, Py3.9 syntax, CLI, output guards, and manifests."""

    def test_ast_import_isolation_and_py39_compatibility(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_anchored.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], STDLIB_TOP_ALLOWED)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                self.assertIn(str(node.module).split(".")[0], STDLIB_TOP_ALLOWED)

        repo_imports: List[Tuple[str, Tuple[str, ...]]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    self.assertFalse(any(name.startswith(p) for p in FORBIDDEN_PREFIXES), f"Forbidden import {name}")
                    self.assertNotEqual(name, "models.anchored")
                    self.assertNotIn("midpoint", name)
                    self.assertIn(name.split(".")[0], STDLIB_TOP_ALLOWED | {"numpy", "torch"})
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                names = tuple(a.name for a in node.names)
                self.assertFalse(any(mod.startswith(p) for p in FORBIDDEN_PREFIXES), f"Forbidden import from {mod}")
                for nm in names:
                    self.assertFalse(any(nm.startswith(p) for p in FORBIDDEN_PREFIXES), f"Forbidden imported name {nm}")
                    self.assertNotEqual(nm, "midpoint")
                    self.assertNotEqual(nm, "*")
                if mod == "models.anchored":
                    self.assertEqual(names, ("build_model",))
                if mod.startswith(("models.", "scripts.")):
                    self.assertIn(mod, ALLOWED_LAZY_MODULES)
                    repo_imports.append((mod, names))
                else:
                    self.assertIn(mod.split(".")[0], STDLIB_TOP_ALLOWED)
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

        self.assertEqual(
            sorted(repo_imports),
            [
                ("models.anchored", ("build_model",)),
                ("models.horizon", ("HorizonNet",)),
                ("scripts.horizon_data", ("issue_index", "load_source")),
            ],
        )

    def test_cli_defaults_custom_paths_and_output_guards(self) -> None:
        parser = ra.build_arg_parser()
        d = parser.parse_args([])
        self.assertEqual(d.runs_root, Path("runs/anchored-v1"))
        self.assertEqual(d.horizon, Path("runs/horizon-v1"))
        self.assertEqual(d.data, Path("data"))
        self.assertEqual(d.scores, Path("runs/anchored-scores-v1"))
        self.assertEqual(d.out, Path("runs/anchored-audit-v1"))
        self.assertEqual(d.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertAlmostEqual(d.atol, 2e-5)
        self.assertEqual(d.draws, 10000)
        self.assertEqual(d.boot_seed, 20261225)
        self.assertFalse(d.skip_scores)

        c = parser.parse_args([
            "--runs-root", "/opt/example/runs-anchored", "--horizon", "/opt/example/horizon",
            "--data", "C:\\temp\\data", "--scores", "/opt/example/scores", "--out", "/opt/example/audit",
            "--grid", "C:\\temp\\grid.npz", "--atol", "1e-5", "--draws", "500", "--boot-seed", "99", "--skip-scores",
        ])
        self.assertEqual(c.runs_root, Path("/opt/example/runs-anchored"))
        self.assertEqual(c.data, Path("C:\\temp\\data"))
        self.assertEqual(c.draws, 500)
        self.assertEqual(c.boot_seed, 99)
        self.assertTrue(c.skip_scores)

        for bad in (Path("results"), Path("results/anchored-audit-v1"), REPO_ROOT / "results" / "sub"):
            with self.assertRaises(ValueError):
                ra.ensure_safe_out_path(bad)
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            self.assertEqual(ra.main(["--out", "results/anchored-audit-test"]), 1)
        self.assertIn("results/", err_buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                ra.ensure_safe_out_path(root / "results" / "nested", repo_root=root)
            out_dir = root / "audit-out"
            target = ra.ensure_safe_out_path(out_dir, repo_root=root)
            ra.write_json_exclusive(target, {"status": "PASS", "v": 1}, repo_root=root)
            orig = target.read_text(encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ra.write_json_exclusive(target, {"status": "OVERWRITE"}, repo_root=root)
            self.assertEqual(target.read_text(encoding="utf-8"), orig)
            err_buf2 = io.StringIO()
            with contextlib.redirect_stderr(err_buf2):
                self.assertEqual(ra.main(["--out", str(out_dir)]), 1)
            self.assertEqual(target.read_text(encoding="utf-8"), orig)

    def test_manifest_and_xro_source_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Positive across all 4 modes.
            for mode in ra.MODES:
                rdir, _, psha, rsha = _make_anchored_manifest_dir(root / f"ok_{mode}", mode, 42)
                got = ra.check_anchored_manifest(rdir, mode, 42, psha, rsha)
                self.assertEqual(got["mode"], mode)

            # Positive & negative check_xro_source (schema_version, distill_mode, parameters, proof, pre.pt sha).
            def _assert_bad_xro(mutator: Any) -> None:
                with tempfile.TemporaryDirectory() as td:
                    hroot = Path(td)
                    xdir, _, _ = _make_xro_dir(hroot, 42)
                    mf = json.loads((xdir / "run.json").read_text(encoding="utf-8"))
                    mutator(xdir, mf)
                    (xdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ra.check_xro_source(hroot, 42)

            hroot_ok = root / "horizon_ok"
            _, xsha, xrsha = _make_xro_dir(hroot_ok, 42)
            xres = ra.check_xro_source(hroot_ok, 42)
            self.assertEqual(xres["pre_sha256"], xsha)
            self.assertEqual(xres["run_json_sha256"], xrsha)
            _assert_bad_xro(lambda d, _m: (d / "pre.pt").write_bytes(b"corrupted"))
            _assert_bad_xro(lambda _d, m: m.__setitem__("schema_version", "horizon_v0"))
            _assert_bad_xro(lambda _d, m: m.__setitem__("distill_mode", None))
            _assert_bad_xro(lambda _d, m: m.__setitem__("parameters", 12345))
            _assert_bad_xro(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened", False))
            _assert_bad_xro(lambda _d, m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64))

            def _assert_bad(mutator: Any, mode: str = "adapter", spec: Optional[Mapping[str, Any]] = None) -> None:
                with tempfile.TemporaryDirectory() as td:
                    rdir, mf, psha, rsha = _make_anchored_manifest_dir(Path(td), mode, 42, spec=spec)
                    mutator(rdir, mf)
                    (rdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ra.check_anchored_manifest(rdir, mode, 42, psha, rsha, spec=spec)

            # Identity, source_xro.run_json_sha256, sha256.source, sha256.code, failed.json, missing/tampered files
            _assert_bad(lambda _d, m: m.__setitem__("schema_version", "anchored_v0"))
            _assert_bad(lambda _d, m: m.__setitem__("smoke", True))
            _assert_bad(lambda _d, m: m.__setitem__("status", "running"))
            _assert_bad(lambda _d, m: m.__setitem__("seed", 43))
            _assert_bad(lambda _d, m: m["source_xro"].__setitem__("pre_pt_sha256", "0" * 64))
            _assert_bad(lambda _d, m: m["source_xro"].__setitem__("run_json_sha256", "0" * 64))
            _assert_bad(lambda _d, m: m["sha256"]["source"].__setitem__("pre.pt", "0" * 64))
            _assert_bad(lambda _d, m: m["sha256"]["source"].__setitem__("run.json", "0" * 64))
            _assert_bad(lambda _d, m: m["sha256"].__setitem__("code", {}))
            _assert_bad(lambda d, _m: (d / "failed.json").write_text('{"status":"failed"}', encoding="utf-8"))
            _assert_bad(lambda d, _m: (d / "dev_early.pt").unlink())
            _assert_bad(lambda d, _m: (d / "post_final.pt").write_bytes(b"tampered"))
            _assert_bad(lambda d, _m: (d / "godas.npz").write_bytes(b"tampered"))

            # Missing/bad required hyperparams (no optional bypass)
            _assert_bad(lambda _d, m: m["hyperparams"].pop("ft_lr"))
            _assert_bad(lambda _d, m: m["hyperparams"].pop("order_seed"))
            _assert_bad(lambda _d, m: m["hyperparams"].pop("adapter_init_seed"))
            _assert_bad(lambda _d, m: m["hyperparams"].pop("early_steps"))
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("order_seed", 42))
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("adapter_init_seed", 42), mode="adapter")
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("adapter_init_seed", 62), mode="full")
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("deterministic", False))

            # Splits, extra split key, and 3-year causal gap violation
            _assert_bad(lambda _d, m: m["hyperparams"]["splits"].__setitem__("soda_dev_train", [0, 75]))
            _assert_bad(lambda _d, m: m["hyperparams"]["splits"].__setitem__("soda_dev_val", [76, 100]))
            _assert_bad(lambda _d, m: m["hyperparams"]["splits"].__setitem__("extra", [0, 1]))
            bad_gap_spec = copy.deepcopy(ra.FORMAL_SPEC)
            bad_gap_spec["splits"]["soda_dev_val"] = [76, 100]
            _assert_bad(lambda _d, _m: None, mode="full", spec=bad_gap_spec)

            # Samples, phys months, update steps (early must be within epoch 1), params, lambda, epoch_losses
            _assert_bad(lambda _d, m: m["samples"].pop("dev_issues"))
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", None), mode="full")
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", 912), mode="labels")
            _assert_bad(lambda _d, m: m["steps"]["dev"].__setitem__("early_step", 46))
            _assert_bad(lambda _d, m: m["steps"]["dev"].__setitem__("early_epoch", 2))
            _assert_bad(lambda _d, m: m["steps"]["post"].__setitem__("total_steps", 600))
            bad_ep_spec = copy.deepcopy(ra.FORMAL_SPEC)
            bad_ep_spec["updates"]["dev_early"] = 46
            _assert_bad(lambda _d, _m: None, mode="full", spec=bad_ep_spec)
            _assert_bad(lambda _d, m: m["parameters"].__setitem__("trainable", 65), mode="adapter")
            _assert_bad(lambda _d, m: m["parameters"].__setitem__("frozen", 0), mode="adapter")
            _assert_bad(lambda _d, m: m["hyperparams"]["lambda_schedule"]["dev"].__setitem__(0, 0.25), mode="full")
            _assert_bad(lambda _d, m: m["hyperparams"]["lambda_schedule"]["post"].__setitem__(0, 0.5), mode="labels")
            _assert_bad(lambda _d, m: m["epoch_losses"]["dev"][0].__setitem__("loss", 9.99), mode="full")
            _assert_bad(lambda _d, m: m["epoch_losses"]["dev"][0].__setitem__("distill_mse", 0.1), mode="labels")

            # Save-before-eval proof & JSON NaN constant
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_saved_before_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("dev_eval_started_at_monotonic", 9.0))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("dev_final.pt", "0" * 64))
            with tempfile.TemporaryDirectory() as td:
                rdir, mf, psha, rsha = _make_anchored_manifest_dir(Path(td), "full", 42)
                mf["save_before_eval_proof"]["godas_opened_at_monotonic"] = float("nan")
                (rdir / "run.json").write_text(json.dumps(mf, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    ra.check_anchored_manifest(rdir, "full", 42, psha, rsha)


def _make_synthetic_build_model() -> Any:
    """Self-contained synthetic build_model matching models.anchored contract."""
    from models.horizon import HorizonNet

    class _SynResidualReadout(nn.Module):
        def __init__(self, base: Any, hidden_dim: int = 8) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.down = nn.Linear(base.in_features, hidden_dim)
            self.up = nn.Linear(hidden_dim, base.out_features)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

        def forward(self, h: Any) -> Any:
            return self.base(h) + self.up(F.gelu(self.down(h)))

    def _build(mode: str, pre_state: Mapping[str, Any], seed: int) -> Any:
        net = HorizonNet(True, True, True)
        net.load_state_dict({k: v.detach().cpu().clone() for k, v in pre_state.items()}, strict=True)
        if mode in ("full", "labels"):
            for p in net.parameters():
                p.requires_grad_(True)
        elif mode == "readout":
            for p in net.parameters():
                p.requires_grad_(False)
            for p in net.decoder.fc2.parameters():
                p.requires_grad_(True)
        elif mode == "adapter":
            for p in net.parameters():
                p.requires_grad_(False)
            rng_st = torch.get_rng_state()
            try:
                torch.manual_seed(seed + 20)
                net.decoder.fc2 = _SynResidualReadout(net.decoder.fc2, 8)
            finally:
                torch.set_rng_state(rng_st)
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        net.train()
        return net

    return _build


def _syn_issue_index(n_members: int, n_rows: int, first: int, stop: int) -> Tuple[Any, Any, Any, Any, Any]:
    origins = np.arange(12 * first + 2, 12 * stop + 23, dtype=np.int64)
    member = np.repeat(np.arange(n_members, dtype=np.int64), origins.size)
    origin = np.tile(origins, n_members)
    leads = np.arange(2, 24, dtype=np.int64)
    target_abs = origin[:, None] + leads[None, :] - 1
    raw_row = (target_abs - 24) // 12
    raw_month = target_abs % 12
    valid = (raw_row >= first) & (raw_row < stop)
    row = np.where(valid, raw_row, np.int64(0))
    month = np.where(valid, raw_month, np.int64(0))
    return member, origin, row, month, valid


@unittest.skipIf(torch is None, "torch is required for midpoint and model invariance tests")
class TestMidpointAndFrozenInvariance(unittest.TestCase):
    """Test local independent_midpoint, dtype guards, and frozen-parameter invariance."""

    def test_independent_midpoint_float_complex_buffers_and_non_str_keys(self) -> None:
        pre = {
            "w_f": torch.tensor([1.0, -3.0], dtype=torch.float32),
            "w_c": torch.complex(torch.tensor([2.0, -4.0], dtype=torch.float32), torch.tensor([1.0, 5.0], dtype=torch.float32)),
            "buf_i": torch.tensor([2, 3, 4], dtype=torch.int64),
            "buf_b": torch.tensor([True, False], dtype=torch.bool),
        }
        adapted = {
            "w_f": torch.tensor([5.0, 1.0], dtype=torch.float32),
            "w_c": torch.complex(torch.tensor([6.0, 0.0], dtype=torch.float32), torch.tensor([-3.0, 1.0], dtype=torch.float32)),
            "buf_i": torch.tensor([2, 3, 4], dtype=torch.int64),
            "buf_b": torch.tensor([True, False], dtype=torch.bool),
        }
        mid = ra.independent_midpoint(pre, adapted)
        self.assertEqual(mid["w_f"].dtype, torch.float32)
        self.assertEqual(mid["w_c"].dtype, torch.complex64)
        self.assertTrue(torch.allclose(mid["w_f"], torch.tensor([3.0, -1.0], dtype=torch.float32)))
        self.assertTrue(torch.allclose(mid["w_c"], torch.complex(torch.tensor([4.0, -2.0]), torch.tensor([-1.0, 3.0]))))
        self.assertTrue(torch.equal(mid["buf_i"], pre["buf_i"]))
        self.assertTrue(torch.equal(mid["buf_b"], pre["buf_b"]))

        with self.assertRaises(ValueError):
            ra.independent_midpoint(pre, dict(adapted, buf_i=torch.tensor([2, 3, 5], dtype=torch.int64)))
        with self.assertRaises(ValueError):
            ra.independent_midpoint(pre, {k: v for k, v in adapted.items() if k != "w_f"})
        with self.assertRaises(ValueError):
            ra.independent_midpoint(pre, dict(adapted, w_f=adapted["w_f"].to(dtype=torch.float64)))
        with self.assertRaises(ValueError):
            ra.independent_midpoint(pre, dict(adapted, w_c=torch.complex(torch.tensor([float("nan"), 0.0]), torch.tensor([0.0, 0.0]))))
        # Non-string key MUST fail.
        with self.assertRaises(ValueError):
            ra.independent_midpoint({1: torch.zeros(1)}, {1: torch.zeros(1)})  # type: ignore[dict-item]

    def test_frozen_invariance_dtype_tampering_and_strict_keys(self) -> None:
        from models.horizon import HorizonNet

        torch.set_num_threads(1)
        torch.manual_seed(42)
        pre_model = HorizonNet(True, True, True)
        pre_model.eval()
        pre_sd = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}
        bm = _make_synthetic_build_model()

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for mode in ra.MODES:
                ref, frozen_n, buf_n = ra.verify_reference_model(mode, pre_sd, pre_model, 42, build_model_fn=bm)
                ref_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
                open_key = "decoder.fc2.up.bias" if mode == "adapter" else "decoder.fc2.bias"

                good_sd = {k: v.clone() for k, v in ref_sd.items()}
                good_sd[open_key] = good_sd[open_key] + 0.05
                good_pt = tdir / f"{mode}_good.pt"
                torch.save(good_sd, str(good_pt))
                ra.load_and_verify_checkpoint(good_pt, mode, pre_sd, ref_sd, frozen_n, buf_n, 42, build_model_fn=bm)

                # Silent dtype cast tampering (float64 instead of float32) MUST fail!
                bad_dtype_sd = {k: v.clone() for k, v in ref_sd.items()}
                bad_dtype_sd[open_key] = bad_dtype_sd[open_key].to(dtype=torch.float64)
                bad_dtype_pt = tdir / f"{mode}_bad_dtype.pt"
                torch.save(bad_dtype_sd, str(bad_dtype_pt))
                with self.assertRaises(ValueError):
                    ra.load_and_verify_checkpoint(bad_dtype_pt, mode, pre_sd, ref_sd, frozen_n, buf_n, 42, build_model_fn=bm)

                # Mutated buffer MUST fail.
                bad_buf_sd = {k: v.clone() for k, v in ref_sd.items()}
                bad_buf_sd["input_offsets"] = bad_buf_sd["input_offsets"] + 1
                bad_buf_pt = tdir / f"{mode}_bad_buf.pt"
                torch.save(bad_buf_sd, str(bad_buf_pt))
                with self.assertRaises(ValueError):
                    ra.load_and_verify_checkpoint(bad_buf_pt, mode, pre_sd, ref_sd, frozen_n, buf_n, 42, build_model_fn=bm)

            # Mutated frozen weight in readout -> fail; extra key -> fail.
            ref_r, fr_r, buf_r = ra.verify_reference_model("readout", pre_sd, pre_model, 42, build_model_fn=bm)
            rsd_r = {k: v.detach().cpu().clone() for k, v in ref_r.state_dict().items()}
            rsd_r["decoder.fc1_base.bias"] = rsd_r["decoder.fc1_base.bias"] + 1e-4
            p_bad_r = tdir / "readout_frozen_mutated.pt"
            torch.save(rsd_r, str(p_bad_r))
            with self.assertRaises(ValueError):
                ra.load_and_verify_checkpoint(p_bad_r, "readout", pre_sd, ref_r.state_dict(), fr_r, buf_r, 42, build_model_fn=bm)

            extra_sd = {k: v.detach().cpu().clone() for k, v in ref_r.state_dict().items()}
            extra_sd["unexpected.weight"] = torch.zeros(1)
            p_extra = tdir / "readout_extra.pt"
            torch.save(extra_sd, str(p_extra))
            with self.assertRaises(ValueError):
                ra.load_and_verify_checkpoint(p_extra, "readout", pre_sd, ref_r.state_dict(), fr_r, buf_r, 42, build_model_fn=bm)

            # Mutated frozen base weight in adapter -> fail.
            ref_a, fr_a, buf_a = ra.verify_reference_model("adapter", pre_sd, pre_model, 42, build_model_fn=bm)
            rsd_a = {k: v.detach().cpu().clone() for k, v in ref_a.state_dict().items()}
            rsd_a["decoder.fc2.base.weight"] = rsd_a["decoder.fc2.base.weight"] + 1e-4
            p_bad_a = tdir / "adapter_frozen_mutated.pt"
            torch.save(rsd_a, str(p_bad_a))
            with self.assertRaises(ValueError):
                ra.load_and_verify_checkpoint(p_bad_a, "adapter", pre_sd, ref_a.state_dict(), fr_a, buf_a, 42, build_model_fn=bm)

            # Non-zero adapter up.weight (even tiny 1e-9) MUST fail exact zero check.
            def _bad_init_bm(mode: str, ps: Mapping[str, Any], seed: int) -> Any:
                m = bm(mode, ps, seed)
                if mode == "adapter":
                    with torch.no_grad():
                        m.decoder.fc2.up.weight.fill_(1e-9)
                return m

            with self.assertRaises(ValueError):
                ra.verify_reference_model("adapter", pre_sd, pre_model, 42, build_model_fn=_bad_init_bm)

    @unittest.skipIf(real_build_model is None, "models.anchored.build_model unavailable")
    def test_real_models_anchored_build_model_contract(self) -> None:
        from models.horizon import HorizonNet

        torch.set_num_threads(1)
        torch.manual_seed(42)
        pre_model = HorizonNet(True, True, True)
        pre_model.eval()
        pre_sd = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}
        for mode in ra.MODES:
            ra.verify_reference_model(mode, pre_sd, pre_model, 42, build_model_fn=real_build_model)


@unittest.skipIf(np is None, "numpy is required for NPZ and focal bootstrap tests")
class TestNpzLeakageAndFocalBootstrap(unittest.TestCase):
    """Test NPZ guards, out-of-bounds replay indices, focal bootstrap oracle, and anchored_score_v1 CSV checks."""

    def test_npz_key_guards_and_post_leakage_prohibition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            z = np.zeros((22, 12, 4), dtype=np.float32)

            p_leak = d / "dev_leak.npz"
            np.savez(str(p_leak), truth=z, dev_early=z, dev_final=z, post_final=z)
            with self.assertRaises(ValueError):
                ra._verify_npz(p_leak, ra.expected_npz_keys("adapter", "dev"), "dev", z, {"dev_early": z, "dev_final": z}, 2e-5)

            p_miss = d / "dev_miss_mid.npz"
            np.savez(str(p_miss), truth=z, dev_early=z, dev_final=z)
            with self.assertRaises(ValueError):
                ra._verify_npz(p_miss, ra.expected_npz_keys("full", "dev"), "dev", z, {"dev_early": z, "dev_final": z}, 2e-5)

            p_extra = d / "dev_extra_mid.npz"
            np.savez(str(p_extra), truth=z, dev_early=z, dev_final=z, dev_mid=z)
            with self.assertRaises(ValueError):
                ra._verify_npz(p_extra, ra.expected_npz_keys("readout", "dev"), "dev", z, {"dev_early": z, "dev_final": z}, 2e-5)

            p_g_extra = d / "godas_extra_mid.npz"
            np.savez(str(p_g_extra), truth=z, dev_early=z, dev_final=z, post_early=z, post_final=z, post_mid=z)
            with self.assertRaises(ValueError):
                ra._verify_npz(p_g_extra, ra.expected_npz_keys("labels", "godas"), "godas", z, {}, 2e-5)

    def test_focal_bootstrap_oracle_and_strict_scores_verification(self) -> None:
        rng = np.random.default_rng(2026)
        n_years, draws, bseed = 34, 200, 20261225
        truth = rng.normal(0.0, 1.0, size=(22, 12, n_years)).astype(np.float32)
        ad_by_seed = {s: truth + rng.normal(0.0, 0.45, size=truth.shape).astype(np.float32) for s in ra.SEEDS}
        full_by_seed = {s: truth + rng.normal(0.0, 0.55, size=truth.shape).astype(np.float32) for s in ra.SEEDS}
        pre_by_seed = {s: truth + rng.normal(0.0, 0.50, size=truth.shape).astype(np.float32) for s in ra.SEEDS}
        ad_ens = np.mean([ad_by_seed[s].astype(np.float64) for s in ra.SEEDS], axis=0, dtype=np.float64)
        baselines = {
            ("full", "post_final"): np.mean([full_by_seed[s].astype(np.float64) for s in ra.SEEDS], axis=0, dtype=np.float64),
            ("xro", "pre"): np.mean([pre_by_seed[s].astype(np.float64) for s in ra.SEEDS], axis=0, dtype=np.float64),
            ("old", "post"): (truth + rng.normal(0.0, 0.60, size=truth.shape)).astype(np.float64),
            ("ham", "ref"): (truth + rng.normal(0.0, 0.65, size=truth.shape)).astype(np.float64),
        }
        bs_by_seed = {("full", "post_final"): full_by_seed, ("xro", "pre"): pre_by_seed}
        got = ra.compute_focal_stats(ad_ens, baselines, truth, draws=draws, boot_seed=bseed,
                                     adapter_by_seed=ad_by_seed, baselines_by_seed=bs_by_seed)

        # Non-finite input to compute_focal_stats MUST fail.
        bad_ad = ad_ens.copy()
        bad_ad[15, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            ra.compute_focal_stats(bad_ad, baselines, truth, draws=draws, boot_seed=bseed)

        # Independent brute-force per-draw oracle on leads 13..23 (slice(11, 22)).
        t_sub = truth[11:22].astype(np.float64)
        def _rmse(p: Any, yr_idx: Optional[Any] = None) -> float:
            ps = p[11:22].astype(np.float64)
            diff = (ps[:, :, yr_idx] - t_sub[:, :, yr_idx]) if yr_idx is not None else (ps - t_sub)
            return float(np.mean(np.sqrt(np.mean(diff ** 2, axis=-1))))

        self.assertLess(got["adapter_rmse"], float(np.mean([_rmse(ad_by_seed[s]) for s in ra.SEEDS])))
        rs = np.random.RandomState([bseed, 3])
        n_blk = -(-n_years // 3)
        idx = ((rs.randint(0, n_years, size=(draws, n_blk))[:, :, None] + np.arange(3)[None, None, :]) % n_years).reshape(draws, n_blk * 3)[:, :n_years]
        pt = np.array([_rmse(ad_ens) - _rmse(baselines[k]) for k in ra.FOCAL_BASELINES], dtype=np.float64)
        bd = np.empty((draws, 4), dtype=np.float64)
        for d_i in range(draws):
            r_ad = _rmse(ad_ens, idx[d_i])
            for j, k in enumerate(ra.FOCAL_BASELINES):
                bd[d_i, j] = r_ad - _rmse(baselines[k], idx[d_i])
        hw = float(np.percentile(np.max(np.abs(bd - pt[None, :]), axis=1), 95.0))
        self.assertAlmostEqual(got["sim_half_width"], hw, places=12)
        for j, item in enumerate(got["comparisons"]):
            lo, hi = (float(x) for x in np.percentile(bd[:, j], [2.5, 97.5]))
            self.assertAlmostEqual(item["delta"], float(pt[j]), places=13)
            self.assertAlmostEqual(item["ci_low"], lo, places=12)
            self.assertAlmostEqual(item["ci_high"], hi, places=12)
            self.assertAlmostEqual(item["sim_low"], float(pt[j]) - hw, places=12)
            self.assertAlmostEqual(item["sim_high"], float(pt[j]) + hw, places=12)

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "scores"
            rows, audit = _write_scores_dir(sdir, got, draws, bseed)
            res = ra.verify_scores_dir(sdir, got, draws=draws, boot_seed=bseed)
            self.assertEqual(res["status"], "PASS")

            # Mismatched draws or boot_seed MUST fail (no silent override!).
            with self.assertRaises(ValueError):
                ra.verify_scores_dir(sdir, got, draws=draws + 1, boot_seed=bseed)
            with self.assertRaises(ValueError):
                ra.verify_scores_dir(sdir, got, draws=draws, boot_seed=bseed + 1)

            # Wrong script_version, simultaneous_family_size, or primary.csv SHA256 MUST fail.
            for mut in (
                lambda a: a.__setitem__("script_version", "wrong"),
                lambda a: a["bootstrap"].__setitem__("simultaneous_family_size", 3),
                lambda a: a["csv_files"]["primary.csv"].__setitem__("sha256", "0" * 64),
            ):
                bad_a = copy.deepcopy(audit)
                mut(bad_a)
                _write_scores_dir(sdir, got, draws, bseed, rows_override=rows, audit_override=bad_a)
                with self.assertRaises(ValueError):
                    ra.verify_scores_dir(sdir, got, draws=draws, boot_seed=bseed)

            # Missing audit.json MUST fail.
            (sdir / "audit.json").unlink()
            with self.assertRaises(ValueError):
                ra.verify_scores_dir(sdir, got, draws=draws, boot_seed=bseed)

            # Blank metadata cell (block_years, draws, sim_half_width), tampered delta/sim_low/seed42_delta MUST fail.
            for col_idx, val in (
                (6, ""),                                          # blank block_years
                (7, ""),                                          # blank draws
                (14, ""),                                         # blank sim_half_width
                (10, repr(float(rows[0][10]) + 1e-8)),            # tampered delta > 1e-9
                (15, repr(float(rows[0][15]) + 1e-6)),            # tampered sim_low > 1e-7
                (17, repr(float(rows[0][17]) + 1e-8)),            # tampered seed42_delta > 1e-9
            ):
                bad_r = [list(r) for r in rows]
                bad_r[0][col_idx] = val
                _write_scores_dir(sdir, got, draws, bseed, rows_override=bad_r)
                with self.assertRaises(ValueError):
                    ra.verify_scores_dir(sdir, got, draws=draws, boot_seed=bseed)

            # Extra/fewer rows in primary.csv MUST fail.
            _write_scores_dir(sdir, got, draws, bseed, rows_override=rows[:3])
            with self.assertRaises(ValueError):
                ra.verify_scores_dir(sdir, got, draws=draws, boot_seed=bseed)


@unittest.skipIf(np is None or torch is None, "numpy and torch are required for end-to-end replay tests")
class TestEndToEndAnchoredReplay(unittest.TestCase):
    """End-to-end synthetic 12-task replay using real HorizonNet(True, True, True)."""

    def test_replay_on_index_rejects_out_of_bounds_coordinates(self) -> None:
        class _ConstNet(nn.Module):
            def forward(self, x: Any, origin: Any, states: Any) -> Any:
                return torch.zeros((x.shape[0], 22), dtype=torch.float32)

        f = np.zeros((1, 120, 2, 24, 72), dtype=np.float32)
        s = np.zeros((1, 120, 10), dtype=np.float32)
        y = np.zeros((1, 8, 12), dtype=np.float32)
        member, origin, row, month, valid = _syn_issue_index(1, 8, 6, 8)
        bad_row = row.copy()
        ii, jj = np.nonzero(valid)
        bad_row[ii[0], jj[0]] = 5  # < first (6) -> yy = -1
        with self.assertRaises(ValueError):
            ra._replay_on_index(_ConstNet(), f, s, y, (member, origin, bad_row, month, valid), 6, 8)
        bad_month = month.copy()
        bad_month[ii[0], jj[0]] = 12  # >= 12
        with self.assertRaises(ValueError):
            ra._replay_on_index(_ConstNet(), f, s, y, (member, origin, row, bad_month, valid), 6, 8)

    def _build_synthetic_workspace(self, root: Path) -> Dict[str, Any]:
        from models.horizon import HorizonNet

        torch.set_num_threads(1)
        bm = _make_synthetic_build_model()
        soda_rows, godas_rows = 8, 6
        spec: Dict[str, Any] = {
            "ft_epochs": 2, "ft_batch_size": 20, "dev_issues": 57, "post_issues": 117,
            "splits": {"soda_dev_train": [0, 3], "soda_dev_val": [6, 8], "soda_post_train": [0, 8], "godas_eval": [2, 6]},
            "updates": {"dev_early": 2, "dev_final": 6, "post_early": 4, "post_final": 12},
        }
        rng = np.random.default_rng(777)
        soda_f = rng.normal(0.0, 0.8, size=(1, 12 * soda_rows + 24, 2, 24, 72)).astype(np.float32)
        soda_y = rng.normal(0.0, 0.9, size=(1, soda_rows, 12)).astype(np.float32)
        soda_s = rng.normal(0.0, 0.5, size=(1, 12 * soda_rows + 24, 10)).astype(np.float32)
        godas_f = rng.normal(0.0, 0.8, size=(1, 12 * godas_rows + 24, 2, 24, 72)).astype(np.float32)
        godas_y = rng.normal(0.0, 0.9, size=(1, godas_rows, 12)).astype(np.float32)
        godas_s = rng.normal(0.0, 0.5, size=(1, 12 * godas_rows + 24, 10)).astype(np.float32)

        dev_idx = _syn_issue_index(1, soda_rows, 6, 8)
        godas_idx = _syn_issue_index(1, godas_rows, 2, 6)
        dev_truth = np.ascontiguousarray(np.broadcast_to(soda_y[0, 6:8].T[None, :, :], (22, 12, 2)), dtype=np.float32)
        godas_truth = np.ascontiguousarray(np.broadcast_to(godas_y[0, 2:6].T[None, :, :], (22, 12, 4)), dtype=np.float32)

        horizon_root, runs_root, scores_dir, grid_path = root / "horizon", root / "anchored", root / "scores", root / "grid.npz"
        pre_sds, pre_shas, src_run_shas, xro_godas_pre, full_final_sds = {}, {}, {}, {}, {}

        for seed in ra.SEEDS:
            torch.manual_seed(seed)
            pre_m = HorizonNet(True, True, True)
            pre_m.eval()
            pre_sd = {k: v.detach().cpu().clone() for k, v in pre_m.state_dict().items()}
            pre_sds[seed] = pre_sd
            dev_sd = {k: v.clone() for k, v in pre_sd.items()}
            dev_sd["decoder.fc2.bias"] = dev_sd["decoder.fc2.bias"] + 0.03 * (seed - 40)
            post_sd = {k: v.clone() for k, v in pre_sd.items()}
            post_sd["decoder.fc2.bias"] = post_sd["decoder.fc2.bias"] - 0.02 * (seed - 40)
            full_final_sds[(seed, "dev")], full_final_sds[(seed, "post")] = dev_sd, post_sd

            dev_m, post_m = HorizonNet(True, True, True), HorizonNet(True, True, True)
            dev_m.load_state_dict(dev_sd, strict=True)
            dev_m.eval()
            post_m.load_state_dict(post_sd, strict=True)
            post_m.eval()

            xdir = horizon_root / "xro" / f"S{seed}"
            xdir.mkdir(parents=True, exist_ok=True)
            torch.save(pre_sd, str(xdir / "pre.pt"))
            pre_shas[seed] = ra._file_sha256(xdir / "pre.pt")
            _, p_dev = ra._replay_on_index(pre_m, soda_f, soda_s, soda_y, dev_idx, 6, 8)
            _, d_dev = ra._replay_on_index(dev_m, soda_f, soda_s, soda_y, dev_idx, 6, 8)
            _, p_god = ra._replay_on_index(pre_m, godas_f, godas_s, godas_y, godas_idx, 2, 6)
            _, po_god = ra._replay_on_index(post_m, godas_f, godas_s, godas_y, godas_idx, 2, 6)
            xro_godas_pre[seed] = p_god
            np.savez(str(xdir / "dev.npz"), truth=dev_truth, pre=p_dev, dev=d_dev)
            np.savez(str(xdir / "godas.npz"), truth=godas_truth, pre=p_god, post=po_god)
            xinfo = {
                "schema_version": "horizon_v1", "status": "completed", "smoke": False, "variant": "xro",
                "distill_mode": "xro", "seed": seed, "parameters": ra.PRE_PARAMS,
                "sha256": {
                    "weights": {"pre.pt": pre_shas[seed]},
                    "outputs": {"dev.npz": ra._file_sha256(xdir / "dev.npz"), "godas.npz": ra._file_sha256(xdir / "godas.npz")},
                },
                "save_before_eval_proof": {
                    "weights_saved_before_eval": True, "godas_opened": True, "weights_unchanged_after_eval": True,
                    "pre_eval_weight_sha256": {"pre.pt": pre_shas[seed]}, "post_eval_weight_sha256": {"pre.pt": pre_shas[seed]},
                },
            }
            xrj = xdir / "run.json"
            xrj.write_text(json.dumps(xinfo, indent=2, sort_keys=True), encoding="utf-8")
            src_run_shas[seed] = ra._file_sha256(xrj)

        ad_post_godas, full_post_godas = {}, {}
        for mode, seed in ra.TASKS:
            rdir, mf, _, _ = _make_anchored_manifest_dir(runs_root, mode, seed, pre_shas[seed], src_run_shas[seed], spec=spec)
            ref = bm(mode, pre_sds[seed], seed)
            ref_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
            open_key = "decoder.fc2.up.bias" if mode == "adapter" else "decoder.fc2.bias"

            ck_sds: Dict[str, Dict[str, Any]] = {}
            for step_idx, tag in enumerate(("dev_early", "dev_final", "post_early", "post_final"), start=1):
                if mode == "full" and tag in ("dev_final", "post_final"):
                    sd = {k: v.clone() for k, v in full_final_sds[(seed, tag[:-6])].items()}
                else:
                    sd = {k: v.clone() for k, v in ref_sd.items()}
                    sd[open_key] = sd[open_key] + float(0.01 * step_idx * (1 if mode != "labels" else -1))
                ck_sds[tag] = sd
                torch.save(sd, str(rdir / f"{tag}.pt"))

            def _eval_sd(sd_in: Mapping[str, Any], use_mode: str = mode) -> Tuple[Any, Any]:
                m = bm(use_mode, pre_sds[seed], seed)
                m.load_state_dict(sd_in, strict=True)
                m.eval()
                return (
                    ra._replay_on_index(m, soda_f, soda_s, soda_y, dev_idx, 6, 8)[1],
                    ra._replay_on_index(m, godas_f, godas_s, godas_y, godas_idx, 2, 6)[1],
                )

            dev_out, god_out = {"truth": dev_truth}, {"truth": godas_truth}
            for tag in ("dev_early", "dev_final"):
                dev_out[tag], god_out[tag] = _eval_sd(ck_sds[tag])
            for tag in ("post_early", "post_final"):
                _, god_out[tag] = _eval_sd(ck_sds[tag])
            if mode == "full":
                dev_out["dev_mid"], god_out["dev_mid"] = _eval_sd(ra.independent_midpoint(pre_sds[seed], ck_sds["dev_final"]), "full")
                _, god_out["post_mid"] = _eval_sd(ra.independent_midpoint(pre_sds[seed], ck_sds["post_final"]), "full")
                full_post_godas[seed] = god_out["post_final"]
            if mode == "adapter":
                ad_post_godas[seed] = god_out["post_final"]

            np.savez(str(rdir / "dev.npz"), **dev_out)
            np.savez(str(rdir / "godas.npz"), **god_out)
            w_h = {fn: ra._file_sha256(rdir / fn) for fn in ra.WEIGHT_FILES}
            o_h = {fn: ra._file_sha256(rdir / fn) for fn in ra.OUTPUT_FILES}
            mf["sha256"]["weights"], mf["sha256"]["outputs"] = dict(w_h), dict(o_h)
            mf["save_before_eval_proof"]["pre_eval_weight_sha256"] = dict(w_h)
            mf["save_before_eval_proof"]["post_eval_weight_sha256"] = dict(w_h)
            (rdir / "run.json").write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")

        g23_truth = np.concatenate([np.zeros((1, 12, 4), dtype=np.float32), godas_truth], axis=0)
        g23_post = g23_truth + rng.normal(0.0, 0.3, size=g23_truth.shape).astype(np.float32)
        g23_ham = g23_truth + rng.normal(0.0, 0.4, size=g23_truth.shape).astype(np.float32)
        np.savez(str(grid_path), truth=g23_truth, post=g23_post, ham=g23_ham)

        ad_ens = np.mean([ad_post_godas[s].astype(np.float64) for s in ra.SEEDS], axis=0, dtype=np.float64)
        bs_map = {
            ("full", "post_final"): np.mean([full_post_godas[s].astype(np.float64) for s in ra.SEEDS], axis=0, dtype=np.float64),
            ("xro", "pre"): np.mean([xro_godas_pre[s].astype(np.float64) for s in ra.SEEDS], axis=0, dtype=np.float64),
            ("old", "post"): g23_post[1:].astype(np.float64),
            ("ham", "ref"): g23_ham[1:].astype(np.float64),
        }
        draws_test, bseed_test = 100, 20261225
        focal = ra.compute_focal_stats(
            ad_ens, bs_map, godas_truth, draws=draws_test, boot_seed=bseed_test,
            adapter_by_seed=ad_post_godas, baselines_by_seed={("full", "post_final"): full_post_godas, ("xro", "pre"): xro_godas_pre},
        )
        _write_scores_dir(scores_dir, focal, draws_test, bseed_test)

        requested_sources: List[str] = []
        def _load_src(_data_dir: Path, source: str) -> Tuple[Any, Any, Any]:
            requested_sources.append(source)
            if source == "SODA":
                return soda_f, soda_y, soda_s
            if source == "GODAS":
                return godas_f, godas_y, godas_s
            raise AssertionError(f"Forbidden source requested: {source!r}")

        return {
            "runs_root": runs_root, "horizon_root": horizon_root, "data_dir": root / "data",
            "grid_path": grid_path, "scores_dir": scores_dir, "spec": spec,
            "load_src": _load_src, "build_model": bm, "requested_sources": requested_sources,
        }

    @staticmethod
    def _resave_npz(run_dir: Path, npz_name: str, arrays: Mapping[str, Any]) -> None:
        p = run_dir / npz_name
        np.savez(str(p), **arrays)
        mp = run_dir / "run.json"
        mf = json.loads(mp.read_text(encoding="utf-8"))
        mf["sha256"]["outputs"][npz_name] = ra._file_sha256(p)
        mp.write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")

    def test_full_12_task_replay_parity_code_drift_and_grid_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._build_synthetic_workspace(Path(tmp))
            def _run(skip_scores: bool = True, draws: int = 50) -> Dict[str, Any]:
                return ra.audit_anchored(
                    ws["runs_root"], ws["horizon_root"], ws["data_dir"], ws["grid_path"],
                    scores_dir=ws["scores_dir"], skip_scores=skip_scores, atol=2e-5, draws=draws, boot_seed=20261225,
                    load_source_fn=ws["load_src"], issue_index_fn=_syn_issue_index,
                    build_model_fn=ws["build_model"], spec=ws["spec"],
                )

            # 1. Positive end-to-end with --scores verification & --skip-scores.
            rep = _run(skip_scores=False, draws=100)
            self.assertEqual(rep["status"], "PASS")
            self.assertEqual(rep["totals"], {"xro_sources_verified": 3, "tasks_verified": 12, "checkpoints_verified": 48, "midpoints_verified": 6})
            self.assertEqual(rep["scores_check"]["status"], "PASS")
            self.assertEqual(ws["requested_sources"], ["SODA", "GODAS"])
            self.assertEqual(_run(skip_scores=True)["scores_check"]["status"], "SKIPPED")

            # 2. atol=2e-5 boundary: +1e-5 PASSES, +3e-5 FAILS.
            ad_dir = ws["runs_root"] / "adapter" / "S42"
            with np.load(str(ad_dir / "godas.npz"), allow_pickle=False) as z:
                orig_ad = {k: np.array(z[k], copy=True) for k in z.files}
            self._resave_npz(ad_dir, "godas.npz", dict(orig_ad, post_final=(orig_ad["post_final"] + np.float32(1e-5)).astype(np.float32)))
            rep_tol = _run(skip_scores=True)
            self.assertGreater(rep_tol["max_errors"]["overall_replay"], 5e-6)
            self.assertLessEqual(rep_tol["max_errors"]["overall_replay"], 2e-5)
            self._resave_npz(ad_dir, "godas.npz", dict(orig_ad, post_final=(orig_ad["post_final"] + np.float32(3e-5)).astype(np.float32)))
            with self.assertRaises(ValueError):
                _run(skip_scores=True)
            self._resave_npz(ad_dir, "godas.npz", orig_ad)

            # 3. Cross-task sha256.code drift MUST fail.
            rj_path = ad_dir / "run.json"
            orig_rj = rj_path.read_text(encoding="utf-8")
            mf = json.loads(orig_rj)
            mf["sha256"]["code"]["anchored.py"] = "f" * 64
            rj_path.write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")
            with self.assertRaises(ValueError):
                _run(skip_scores=True)
            rj_path.write_text(orig_rj, encoding="utf-8")

            # 4. full-vs-xro parity failure (updating xro run.json + anchored source_xro.run_json_sha256 cleanly).
            xdir = ws["horizon_root"] / "xro" / "S42"
            orig_xrj = (xdir / "run.json").read_text(encoding="utf-8")
            with np.load(str(xdir / "godas.npz"), allow_pickle=False) as z:
                orig_x = {k: np.array(z[k], copy=True) for k in z.files}
            self._resave_npz(xdir, "godas.npz", dict(orig_x, post=(orig_x["post"] + np.float32(1e-4)).astype(np.float32)))
            new_xrsha = ra._file_sha256(xdir / "run.json")
            saved_rjs = {}
            for m in ra.MODES:
                p = ws["runs_root"] / m / "S42" / "run.json"
                saved_rjs[m] = p.read_text(encoding="utf-8")
                d = json.loads(saved_rjs[m])
                d["source_xro"]["run_json_sha256"] = new_xrsha
                d["sha256"]["source"]["run.json"] = new_xrsha
                p.write_text(json.dumps(d, indent=2, sort_keys=True), encoding="utf-8")
            with self.assertRaises(ValueError):
                _run(skip_scores=True)
            # Restore xro & anchored run.jsons.
            np.savez(str(xdir / "godas.npz"), **orig_x)
            (xdir / "run.json").write_text(orig_xrj, encoding="utf-8")
            for m, txt in saved_rjs.items():
                (ws["runs_root"] / m / "S42" / "run.json").write_text(txt, encoding="utf-8")

            # 5. grid.npz non-floating dtype AND truth mismatch (> 1e-6) MUST fail.
            with np.load(str(ws["grid_path"]), allow_pickle=False) as gz:
                g_arrs = {k: np.array(gz[k], copy=True) for k in gz.files}
            np.savez(str(ws["grid_path"]), truth=g_arrs["truth"].astype(np.int32), post=g_arrs["post"], ham=g_arrs["ham"])
            with self.assertRaises(ValueError):
                _run(skip_scores=True)
            np.savez(str(ws["grid_path"]), truth=(g_arrs["truth"] + np.float32(1e-4)).astype(np.float32),
                     post=g_arrs["post"], ham=g_arrs["ham"])
            with self.assertRaises(ValueError):
                _run(skip_scores=True)


if __name__ == "__main__":
    unittest.main()
