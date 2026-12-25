"""Unit tests for validation.replay_routed using synthetic inputs only.

Upstream Interaction Contracts Documented & Verified
----------------------------------------------------
1. ``models.routed_forecast.Gate(variant)``:
   - Accepts non-plain variants ``("static", "calendar", "dual", "full_only",
     "cut_only", "shrink")``.
   - Canonical ``forward(ocean, physical, origin, states) -> (yhat, weights)``
     where ``ocean`` is ``[B, 22]``, ``physical`` is ``[B, 22, 2]``
     (``[full, cut]``), ``origin`` is ``int64[B]``, ``states`` is
     ``float32[B, 3, 10]``, ``yhat`` is ``[B, 22]``, and ``weights`` is
     ``[B, 22, 4]`` on the simplex over ``[ocean, full, cut, zero]``.
   - ``replay_routed._call_gate`` also supports ``(origin, states)``,
     ``(states, origin)``, and ``(ocean, full, cut, origin, states)``
     signatures (returning ``weights`` or ``(pred, weights)``) and fails
     closed on unsupported signatures.
2. ``models.routed_forecast.crossfit_states(series, origins, folds=10)``:
   - Takes ``series`` of shape ``(T, 10)`` and ascending integer ``origins``
     in ``[2, T - 2]``, splits origins into ``folds`` contiguous blocks via
     ``np.array_split``, excludes every transition touching ``[min(o)-2,
     max(o)+24]`` without bridging the gap or shifting calendar phases, and
     returns ``float32[len(origins), 22, 2]`` (``verify_crossfit`` also
     accepts 2-tuple/list ``(full, cut)`` or ``{"full": ..., "cut": ...}``).
3. Routed checkpoints (``dev.pt`` / ``post.pt``):
   - Dict with exact keys ``{"ocean", "gate"}`` loadable with
     ``torch.load(..., map_location="cpu", weights_only=True)``.
   - ``"ocean"`` loads strictly into ``HorizonNet(True, True, True)``;
     ``"gate"`` is ``None`` for ``plain`` and loads strictly into
     ``Gate(variant)`` for all other 6 variants.
4. Routed ``run.json`` manifest:
   - Identity (``status="completed"``, ``smoke=False`` if present, exact
     ``variant`` & plain-int ``seed``), verified source ``both/S{seed}/pre.pt``
     SHA256 (plus optional ``run.json`` SHA256), actual weight/output SHA256s,
     hyperparameters (epochs=10, batch=20, ocean_lr=0.0005, gate_lr=0.005,
     weight_decay=1e-4, grad_clip=1.0, threads=1, deterministic=True, splits
     with >=3-year dev causal gap), finite non-negative dev/post epoch losses,
     timing, and monotonic save-before-eval/freeze proof with pre/post hashes.
5. Horizon source directory (``--horizon/both/S{seed}``):
   - Only ``run.json`` and ``pre.pt`` (plus absence of ``failed.json``) are
     checked; eval artifacts (``dev.npz``, ``godas.npz``, ``dev.pt``,
     ``post.pt``) and CMIP5 are NEVER opened.
6. Reference NPZs (``--reference/dev.npz``, ``godas.npz``):
   - Contain float32 ``truth``, ``xro`` (aligned to frozen ``full``), and
     ``decoupled`` (aligned to frozen ``cut``).
7. Routed NPZs (``dev.npz``, ``godas.npz``):
   - Exact float32 keys ``{"truth", "pred", "ocean", "full", "cut", "weights"}``
     matching NetCDF truth, frozen/reference physics, simplex & variant
     zero-channel masks, linear blend, and CPU replayed trajectories.

Top-level imports are Python 3.9 stdlib plus ``validation.replay_routed`` only;
optional ``numpy``, ``scipy``, and ``torch`` tests skip cleanly if unavailable.
"""

import ast
import contextlib
import copy
from hashlib import sha256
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

from validation import replay_routed as rr  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import scipy as scipy_mod
except ImportError:
    scipy_mod = None  # type: ignore[assignment]

try:
    import torch
    from torch import nn as torch_nn
except ImportError:
    torch = None  # type: ignore[assignment]
    torch_nn = None  # type: ignore[assignment]

STDLIB_TOP_ALLOWED = frozenset((
    "argparse", "contextlib", "hashlib", "inspect", "json",
    "math", "os", "pathlib", "re", "shutil", "sys", "typing",
))
FORBIDDEN_IMPORTS = frozenset((
    "train_routed", "scripts.train_routed", "score_routed", "scripts.score_routed",
    "train_horizon", "scripts.train_horizon", "score_horizon", "scripts.score_horizon",
))
ALLOWED_LAZY_IMPORTS = frozenset((
    "numpy", "torch", "models.horizon", "models.routed_forecast",
    "scripts.horizon_data", "models.recharge",
))
EXPECTED_REPO_SYMBOLS = {
    "models.horizon": {"HorizonNet"},
    "models.routed_forecast": {"Gate", "crossfit_states"},
    "scripts.horizon_data": {"load_source", "issue_index"},
    "models.recharge": {"fit_operator", "forecast", "seasonal"},
}


def _sha_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _make_horizon_seed_dir(root: Path, seed: int, pre_bytes: Optional[bytes] = None) -> Tuple[Path, Dict[str, Any]]:
    hdir = Path(root) / "both" / f"S{seed}"
    hdir.mkdir(parents=True, exist_ok=True)
    payload = f"dummy-pre-S{seed}".encode("utf-8") if pre_bytes is None else pre_bytes
    (hdir / "pre.pt").write_bytes(payload)
    pre_sha = _sha_bytes(payload)
    manifest: Dict[str, Any] = {
        "schema_version": "horizon_v1",
        "status": "completed",
        "smoke": False,
        "variant": "both",
        "seed": seed,
        "distill_mode": None,
        "model_flags": {"local": True, "state": True, "season": True},
        "sha256": {"weights": {"pre.pt": pre_sha}},
    }
    (hdir / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return hdir, {"pre_pt_sha256": pre_sha, "horizon_run_json_sha256": rr._file_sha256(hdir / "run.json")}


def _make_routed_task_dir(
    root: Path,
    variant: str,
    seed: int,
    horizon_src: Mapping[str, Any],
    *,
    spec: Optional[Mapping[str, Any]] = None,
    source_style: str = "sha256_source_dict",
    code_sha: Optional[Mapping[str, str]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    cfg = rr.FORMAL_SPEC if spec is None else spec
    rdir = Path(root) / variant / f"S{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    w_hashes: Dict[str, str] = {}
    for fn in ("dev.pt", "post.pt"):
        data = f"dummy-{variant}-S{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(data)
        w_hashes[fn] = _sha_bytes(data)
    o_hashes: Dict[str, str] = {}
    for fn in ("dev.npz", "godas.npz"):
        data = f"dummy-{variant}-S{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(data)
        o_hashes[fn] = _sha_bytes(data)

    epochs = int(cfg["epochs"])
    sha_blk: Dict[str, Any] = {"weights": dict(w_hashes), "outputs": dict(o_hashes)}
    if code_sha is not None:
        sha_blk["code"] = dict(code_sha)

    hp: Dict[str, Any] = {
        "epochs": epochs,
        "batch_size": int(cfg["batch_size"]),
        "ocean_lr": float(cfg["ocean_lr"]),
        "gate_lr": None if variant == "plain" else float(cfg["gate_lr"]),
        "weight_decay": float(cfg["weight_decay"]),
        "grad_clip": float(cfg["grad_clip"]),
        "threads": int(cfg["threads"]),
        "deterministic": True,
        "gate_seed": None if variant == "plain" else seed + 10,
        "order_seed": seed + 1,
        "folds": int(cfg["folds"]),
        "splits": {k: list(v) for k, v in cfg["splits"].items()},
    }
    manifest: Dict[str, Any] = {
        "status": "completed",
        "smoke": False,
        "variant": variant,
        "seed": seed,
        "hyperparams": hp,
        "samples": {
            "soda_dev_phys_months": int(cfg["samples"]["soda_dev_phys_months"]),
            "soda_post_phys_months": int(cfg["samples"]["soda_post_phys_months"]),
        },
        "epoch_losses": {
            "dev": [{"epoch": i, "loss": 0.4 + 0.01 * i} for i in range(1, epochs + 1)],
            "post": [0.35 + 0.01 * i for i in range(1, epochs + 1)],
        },
        "elapsed_seconds": {"dev": 1.2, "post": 1.4, "total": 2.6},
        "sha256": sha_blk,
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
    if source_style == "sha256_source_dict":
        sha_blk["source"] = {
            "pre.pt": horizon_src["pre_pt_sha256"],
            "run.json": horizon_src["horizon_run_json_sha256"],
        }
    elif source_style == "source_sha256_str":
        manifest["source_sha256"] = horizon_src["pre_pt_sha256"]
    elif source_style == "pre_sha256_str":
        manifest["pre_sha256"] = horizon_src["pre_pt_sha256"]
    elif source_style == "sha256_pre_pt":
        sha_blk["pre.pt"] = horizon_src["pre_pt_sha256"]
    else:
        raise ValueError(f"Unknown source_style {source_style!r}")

    (rdir / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return rdir, manifest


class TestStdlibContracts(unittest.TestCase):
    """Pure-stdlib tests covering AST isolation, CLI, output guards, clean JSON, horizon & routed manifests."""

    def test_ast_import_isolation_and_python39_syntax(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_routed.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

        # Top-level imports must be Python 3.9 stdlib only.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], STDLIB_TOP_ALLOWED)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                self.assertIn(str(node.module).split(".")[0], STDLIB_TOP_ALLOWED)

        # Entire AST must have zero forbidden imports and only allowed lazy repo imports.
        repo_symbols: Dict[str, set] = {}
        for node in ast.walk(tree):
            if hasattr(ast, "Match"):
                self.assertNotIsInstance(node, getattr(ast, "Match"))
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, FORBIDDEN_IMPORTS)
                    self.assertNotIn(alias.name.split(".")[0], FORBIDDEN_IMPORTS)
                    self.assertIn(alias.name, STDLIB_TOP_ALLOWED | ALLOWED_LAZY_IMPORTS)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                names = tuple(a.name for a in node.names)
                self.assertNotIn(mod, FORBIDDEN_IMPORTS)
                self.assertNotIn(mod.split(".")[0], FORBIDDEN_IMPORTS)
                for nm in names:
                    self.assertNotIn(nm, FORBIDDEN_IMPORTS)
                self.assertIn(mod, STDLIB_TOP_ALLOWED | ALLOWED_LAZY_IMPORTS)
                if mod.startswith(("models.", "scripts.", "indices.")):
                    repo_symbols.setdefault(mod, set()).update(names)

        self.assertEqual(repo_symbols, EXPECTED_REPO_SYMBOLS)

        # No PEP 604 X | Y unions in annotations.
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anns: List[Any] = [node.returns] + [a.annotation for a in node.args.args + node.args.kwonlyargs]
                for ann in anns:
                    if ann is not None:
                        for sub in ast.walk(ann):
                            self.assertFalse(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr))

    def test_cli_parser_defaults(self) -> None:
        args = rr.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/routed-v1"))
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.horizon, Path("runs/horizon-v1"))
        self.assertEqual(args.reference, Path("runs/xro-alone-v1"))
        self.assertEqual(args.out, Path("runs/routed-replay-v1"))
        self.assertEqual(args.atol, 2e-5)

        custom = rr.build_arg_parser().parse_args([
            "--runs-root", "r1", "--data", "d1", "--horizon", "h1",
            "--reference", "ref1", "--out", "o1", "--atol", "1e-4",
        ])
        self.assertEqual(custom.runs_root, Path("r1"))
        self.assertEqual(custom.out, Path("o1"))
        self.assertEqual(custom.atol, 1e-4)

    def test_output_guards_atomic_write_and_clean_json_sanitizer(self) -> None:
        # Refuse writing inside results/ archive.
        with self.assertRaises(ValueError):
            rr.check_output_paths(REPO_ROOT / "results" / "routed-replay-test")
        with self.assertRaises(ValueError):
            rr.check_output_paths(REPO_ROOT / "results")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_dir = base / "audit-out"
            out_file = rr.write_audit_atomic(out_dir, {"status": "PASS", "tasks": [{"variant": "dual", "seed": 42}]})
            self.assertEqual(out_file, out_dir / "audit.json")
            self.assertTrue(out_file.is_file())
            self.assertFalse((base / "audit-out.partial").exists())

            # Existing --out refused.
            with self.assertRaises(FileExistsError):
                rr.check_output_paths(out_dir)
            with self.assertRaises(FileExistsError):
                rr.write_audit_atomic(out_dir, {"status": "OVERWRITE"})

            # CLI main refuses existing --out immediately without overwriting.
            orig = out_file.read_text(encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = rr.main(["--out", str(out_dir)])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", err_buf.getvalue())
            self.assertEqual(out_file.read_text(encoding="utf-8"), orig)

            # Stale <out>.partial refused.
            out2 = base / "audit-stale"
            (base / "audit-stale.partial").mkdir()
            with self.assertRaises(FileExistsError):
                rr.check_output_paths(out2)

        # Clean-JSON sanitizer rejections.
        rr.sanitize_json_payload({"status": "PASS", "a": 1, "b": [0.1, 0.2, 0.3, 0.4]})
        bad_payloads: List[Any] = [
            {"path": "C:\\example\\runs\\routed\\file.json"},
            {"path": "/opt/example/runs/routed"},
            {"path": "runs/routed-v1"},
            {"path": "~/secret"},
            {"bad/key": 1},
            {"traj": [0.1] * 23},
            {"leads": [0.1] * 22},
            {"oversized": [{"i": i} for i in range(26)]},
            {"nan": float("nan")},
            {"inf": float("inf")},
        ]
        for bad in bad_payloads:
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                rr.sanitize_json_payload(bad)

    def test_horizon_manifest_verification_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = Path(tmp) / "horizon"
            for s in rr.SEEDS:
                _make_horizon_seed_dir(hroot, s)
            res = rr.verify_horizon_sources(hroot, rr.SEEDS, load_weights=False)
            self.assertEqual(set(res.keys()), set(rr.SEEDS))
            for s in rr.SEEDS:
                self.assertEqual(len(res[s]["pre_pt_sha256"]), 64)
                self.assertEqual(len(res[s]["horizon_run_json_sha256"]), 64)

            def _assert_h_bad(mutator: Any) -> None:
                with tempfile.TemporaryDirectory() as sub:
                    hr = Path(sub) / "horizon"
                    hdir, _ = _make_horizon_seed_dir(hr, 42)
                    mf = json.loads((hdir / "run.json").read_text(encoding="utf-8"))
                    mutator(hdir, mf)
                    (hdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rr.verify_horizon_sources(hr, (42,), load_weights=False)

            _assert_h_bad(lambda _d, m: m.__setitem__("status", "running"))
            _assert_h_bad(lambda _d, m: m.__setitem__("smoke", True))
            _assert_h_bad(lambda _d, m: m.__setitem__("variant", "xro"))
            _assert_h_bad(lambda _d, m: m.__setitem__("seed", 43))
            _assert_h_bad(lambda _d, m: m.__setitem__("seed", True))
            _assert_h_bad(lambda _d, m: m.__setitem__("distill_mode", "xro"))
            _assert_h_bad(lambda _d, m: m["model_flags"].__setitem__("local", False))
            _assert_h_bad(lambda _d, m: m["sha256"]["weights"].__setitem__("pre.pt", "0" * 64))
            _assert_h_bad(lambda d, _m: (d / "pre.pt").write_bytes(b"tampered"))
            _assert_h_bad(lambda d, _m: (d / "failed.json").write_text("{}", encoding="utf-8"))

            # NaN in horizon run.json rejected.
            with tempfile.TemporaryDirectory() as sub:
                hr = Path(sub) / "horizon"
                hdir, _ = _make_horizon_seed_dir(hr, 42)
                mf = json.loads((hdir / "run.json").read_text(encoding="utf-8"))
                mf["extra"] = float("nan")
                (hdir / "run.json").write_text(json.dumps(mf, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    rr.verify_horizon_sources(hr, (42,), load_weights=False)

    def test_routed_dirs_and_manifest_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "routed"
            for v in rr.VARIANTS:
                for s in rr.SEEDS:
                    (root / v / f"S{s}").mkdir(parents=True)
            rr.verify_routed_dirs(root)
            # Ignored smoke and logs dirs allowed.
            (root / "smoke").mkdir()
            (root / "logs").mkdir()
            rr.verify_routed_dirs(root)
            # Extra variant dir rejected.
            (root / "extra_var").mkdir()
            with self.assertRaises(ValueError):
                rr.verify_routed_dirs(root)
            (root / "extra_var").rmdir()
            # Stray file in runs root rejected.
            (root / "stray.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                rr.verify_routed_dirs(root)
            (root / "stray.txt").unlink()
            # Extra seed dir rejected.
            (root / "dual" / "S99").mkdir()
            with self.assertRaises(ValueError):
                rr.verify_routed_dirs(root)

        with tempfile.TemporaryDirectory() as tmp:
            hroot = Path(tmp) / "horizon"
            _, hsrc = _make_horizon_seed_dir(hroot, 42)
            code_sha = {"routed_forecast.py": _sha_bytes(b"code-rf")}

            # Positive: all 7 variants and all supported source hash schemas.
            for style in ("sha256_source_dict", "source_sha256_str", "pre_sha256_str", "sha256_pre_pt"):
                for v in rr.VARIANTS:
                    rdir, _ = _make_routed_task_dir(
                        Path(tmp) / f"ok_{style}", v, 42, hsrc, source_style=style, code_sha=code_sha,
                    )
                    res = rr.check_routed_manifest(rdir, v, 42, hsrc)
                    self.assertEqual(res["code_sha"], code_sha)

            def _assert_r_bad(mutator: Any, variant: str = "dual", spec: Optional[Mapping[str, Any]] = None) -> None:
                with tempfile.TemporaryDirectory() as sub:
                    rdir, mf = _make_routed_task_dir(Path(sub), variant, 42, hsrc, spec=spec, code_sha=code_sha)
                    mutator(rdir, mf)
                    (rdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rr.check_routed_manifest(rdir, variant, 42, hsrc, spec=spec)

            _assert_r_bad(lambda d, _m: (d / "failed.json").write_text("{}", encoding="utf-8"))
            _assert_r_bad(lambda _d, m: m.__setitem__("status", "failed"))
            _assert_r_bad(lambda _d, m: m.__setitem__("smoke", True))
            _assert_r_bad(lambda _d, m: m.__setitem__("variant", "static"))
            _assert_r_bad(lambda _d, m: m.__setitem__("seed", True))
            _assert_r_bad(lambda _d, m: m["sha256"]["source"].__setitem__("pre.pt", "0" * 64))
            _assert_r_bad(lambda _d, m: m["sha256"]["source"].__setitem__("run.json", "0" * 64))
            _assert_r_bad(lambda _d, m: m["sha256"].pop("source"))
            _assert_r_bad(lambda d, _m: (d / "dev.pt").write_bytes(b"tampered"))
            _assert_r_bad(lambda d, _m: (d / "godas.npz").write_bytes(b"tampered"))
            _assert_r_bad(lambda _d, m: m["sha256"]["code"].__setitem__("x.py", "not-hex"))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("epochs", 5))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("batch_size", 32))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("ocean_lr", 0.001))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("gate_lr", 0.01))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("gate_lr", 0.99), variant="plain")
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("weight_decay", 0.0))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("grad_clip", 2.0))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("threads", 4))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("deterministic", False))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("gate_seed", 42))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("order_seed", 42))
            _assert_r_bad(lambda _d, m: m["hyperparams"].__setitem__("folds", 5))
            _assert_r_bad(lambda _d, m: m["hyperparams"]["splits"].__setitem__("soda_dev_val", [75, 100]))
            _assert_r_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", 924))
            _assert_r_bad(lambda _d, m: m["epoch_losses"]["dev"].pop())
            _assert_r_bad(lambda _d, m: m["epoch_losses"]["post"].__setitem__(0, -0.1))
            _assert_r_bad(lambda _d, m: m["elapsed_seconds"].__setitem__("total", -1.0))
            _assert_r_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_saved_before_eval", False))
            _assert_r_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False))
            _assert_r_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened", False))
            _assert_r_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened_at_monotonic", 99.0))
            _assert_r_bad(lambda _d, m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("post.pt", "0" * 64))

            # Exact scripts/train_routed.py schema: schema_version="routed_v1", ft_epochs,
            # ft_batch_size, gate_init_seed, crossfit_folds=None on plain, no "smoke" key,
            # sha256.source={"run.json": ..., "pre.pt": ...}, loss rows with both loss & obs_mse.
            for tr_var in ("plain", "dual"):
                with tempfile.TemporaryDirectory() as sub:
                    rdir, mf = _make_routed_task_dir(Path(sub), tr_var, 42, hsrc, code_sha=code_sha)
                    mf["schema_version"] = "routed_v1"
                    mf.pop("smoke")
                    hp = mf["hyperparams"]
                    hp["ft_epochs"] = hp.pop("epochs")
                    hp["ft_batch_size"] = hp.pop("batch_size")
                    hp["gate_init_seed"] = hp.pop("gate_seed")
                    hp["crossfit_folds"] = None if tr_var == "plain" else hp.pop("folds")
                    hp.pop("folds", None)
                    mf["epoch_losses"]["dev"] = [
                        {"epoch": i, "loss": 0.4 + 0.01 * i, "obs_mse": 0.4 + 0.01 * i}
                        for i in range(1, 11)
                    ]
                    (rdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    res = rr.check_routed_manifest(rdir, tr_var, 42, hsrc)
                    self.assertEqual(res["code_sha"], code_sha)

                    # Non-plain variants MUST reject crossfit_folds=None.
                    if tr_var != "plain":
                        mf_bad = copy.deepcopy(mf)
                        mf_bad["hyperparams"]["crossfit_folds"] = None
                        (rdir / "run.json").write_text(json.dumps(mf_bad, indent=2), encoding="utf-8")
                        with self.assertRaises(ValueError):
                            rr.check_routed_manifest(rdir, tr_var, 42, hsrc)

                        # Negative obs_mse in loss row MUST be rejected even if loss >= 0.
                        mf_bad2 = copy.deepcopy(mf)
                        mf_bad2["epoch_losses"]["dev"][0]["obs_mse"] = -0.05
                        (rdir / "run.json").write_text(json.dumps(mf_bad2, indent=2), encoding="utf-8")
                        with self.assertRaises(ValueError):
                            rr.check_routed_manifest(rdir, tr_var, 42, hsrc)

            # Causal gap < 3 rejected even under custom spec.
            bad_spec = copy.deepcopy(rr.FORMAL_SPEC)
            bad_spec["splits"]["soda_dev_train"] = [0, 75]
            bad_spec["samples"]["soda_dev_phys_months"] = 24 + 12 * 75
            _assert_r_bad(lambda _d, _m: None, spec=bad_spec)

            # NaN in routed run.json rejected.
            with tempfile.TemporaryDirectory() as sub:
                rdir, mf = _make_routed_task_dir(Path(sub), "dual", 42, hsrc)
                mf["elapsed_seconds"]["total"] = float("nan")
                (rdir / "run.json").write_text(json.dumps(mf, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    rr.check_routed_manifest(rdir, "dual", 42, hsrc)


def _synth_issue_index(
    n_members: int, n_rows: int, first: int, stop: int,
) -> Tuple[Any, Any, Any, Any, Any]:
    """NumPy-only mirror of scripts.horizon_data.issue_index for SciPy-free tests."""
    o_per = np.arange(12 * first + 2, 12 * stop + 23, dtype=np.int64)
    member = np.repeat(np.arange(n_members, dtype=np.int64), o_per.size)
    origin = np.tile(o_per, n_members)
    leads = np.arange(2, 24, dtype=np.int64)
    target_abs = origin[:, None] + leads[None, :] - 1
    raw_row = (target_abs - 24) // 12
    raw_mon = target_abs % 12
    valid = (raw_row >= first) & (raw_row < stop)
    row = np.where(valid, raw_row, np.int64(0))
    mon = np.where(valid, raw_mon, np.int64(0))
    return member, origin, row, mon, valid


def _make_stable_noiseless_xro_series(n_months: int = 240) -> Tuple[Any, Any]:
    """Generate a well-conditioned noiseless 10-state seasonal XRO trajectory and its exact monthly coeff."""
    beta = np.zeros((10, 13, 5), dtype=np.float64)
    freqs = (0.9, 1.3, 1.7, 2.1, 2.5)
    for k, w in enumerate(freqs):
        a = 0.5 * (w * w / 12.0) + 0.025
        i, j = 2 * k, 2 * k + 1
        beta[i, i, 0] = -a
        beta[j, j, 0] = -a
        beta[i, j, 0] = w
        beta[j, i, 0] = -w
        # Seasonal modulation across all 4 harmonics.
        beta[i, i, 1] = 0.04 * (1.0 if k % 2 == 0 else -1.0)
        beta[j, j, 2] = 0.04 * (-1.0 if k % 2 == 0 else 1.0)
        beta[i, j, 3] = 0.03
        beta[j, i, 4] = -0.03
    # Weak cross-pair couplings between [0,1] and [2..9].
    beta[0, 2, 0] = 0.08
    beta[0, 5, 1] = -0.06
    beta[2, 0, 0] = -0.05
    beta[5, 1, 2] = 0.05
    beta[4, 7, 0] = 0.04
    beta[8, 3, 1] = -0.04
    # Active XRO nonlinearities (eq 0: T^2=10, T*H=11; eq 5: IOD^2=12).
    beta[0, 10, 0] = 0.03
    beta[0, 10, 1] = 0.015
    beta[0, 11, 0] = -0.025
    beta[0, 11, 2] = 0.01
    beta[5, 12, 0] = 0.03
    beta[5, 12, 3] = -0.015

    def _harm(th: Any) -> Any:
        return np.array([1.0, math.cos(th), math.sin(th), math.cos(2.0 * th), math.sin(2.0 * th)], dtype=np.float64)

    series = np.zeros((n_months, 10), dtype=np.float64)
    series[0] = np.array([0.8, -0.5, 0.7, 0.4, -0.6, 0.75, -0.45, 0.65, 0.55, -0.7], dtype=np.float64)
    for t in range(n_months - 1):
        th = 2.0 * math.pi * ((t % 12) + 0.5) / 12.0
        c_t = np.tensordot(beta, _harm(th), axes=([2], [0]))  # (10, 13)
        x = series[t]
        f = np.concatenate((x, np.array([x[0] * x[0], x[0] * x[1], x[5] * x[5]], dtype=np.float64)))
        series[t + 1] = x + (c_t @ f) / 12.0

    # Evaluate exact monthly operator at theta_eval = 2*pi*m/12.
    coeff_eval = np.zeros((12, 10, 13), dtype=np.float64)
    for m in range(12):
        th = 2.0 * math.pi * m / 12.0
        coeff_eval[m] = np.tensordot(beta, _harm(th), axes=([2], [0]))
    return series, coeff_eval


def _make_damped_xro_series(n_months: int, seed: int, noise_sd: float = 0.012) -> Any:
    """Generate a strongly damped seasonal XRO trajectory + small process noise (guaranteed finite Euler)."""
    beta = np.zeros((10, 13, 5), dtype=np.float64)
    freqs = (0.9, 1.3, 1.7, 2.1, 2.5)
    for k, w in enumerate(freqs):
        a = 0.5 * (w * w / 12.0) + 0.05
        i, j = 2 * k, 2 * k + 1
        beta[i, i, 0] = -a
        beta[j, j, 0] = -a
        beta[i, j, 0] = w
        beta[j, i, 0] = -w
        beta[i, i, 1] = 0.06 * (1.0 if k % 2 == 0 else -1.0)
        beta[j, j, 2] = 0.06 * (-1.0 if k % 2 == 0 else 1.0)
        beta[i, j, 3] = 0.04
        beta[j, i, 4] = -0.04
    beta[0, 2, 0] = 0.08
    beta[0, 5, 1] = -0.06
    beta[2, 0, 0] = -0.05
    beta[5, 1, 2] = 0.05
    beta[4, 7, 0] = 0.04
    beta[8, 3, 1] = -0.04
    beta[0, 10, 0] = 0.03
    beta[0, 10, 1] = 0.015
    beta[0, 11, 0] = -0.025
    beta[0, 11, 2] = 0.01
    beta[5, 12, 0] = 0.03
    beta[5, 12, 3] = -0.015

    rng = np.random.default_rng(seed)
    s = np.zeros((n_months, 10), dtype=np.float64)
    s[0] = np.array([0.8, -0.5, 0.7, 0.4, -0.6, 0.75, -0.45, 0.65, 0.55, -0.7], dtype=np.float64) + rng.normal(0.0, 0.05, size=10)
    for t in range(n_months - 1):
        th = 2.0 * math.pi * ((t % 12) + 0.5) / 12.0
        h = np.array([1.0, math.cos(th), math.sin(th), math.cos(2.0 * th), math.sin(2.0 * th)], dtype=np.float64)
        c_t = np.tensordot(beta, h, axes=([2], [0]))
        x = s[t]
        f = np.concatenate((x, np.array([x[0] * x[0], x[0] * x[1], x[5] * x[5]], dtype=np.float64)))
        s[t + 1] = x + (c_t @ f) / 12.0 + rng.normal(0.0, noise_sd, size=10)
    return s.astype(np.float32)


@unittest.skipIf(np is None, "numpy is required for independent cross-fit tests")
class TestIndependentCrossfit(unittest.TestCase):
    """NumPy-only tests for independent_crossfit_xro and verify_crossfit."""

    def test_exact_recovery_on_noiseless_seasonal_xro_and_fold_partition(self) -> None:
        from models.recharge import forecast, seasonal

        series, coeff_true = _make_stable_noiseless_xro_series(240)
        origins = np.arange(2, 239, dtype=np.int64)
        ref_full, ref_cut, stats = rr.independent_crossfit_xro(series, origins, folds=10)

        self.assertEqual(len(stats), 10)
        self.assertEqual(sum(s["n_origins"] for s in stats), int(origins.size))
        splits = np.array_split(origins, 10)
        for fi, (st, blk) in enumerate(zip(stats, splits)):
            self.assertEqual(st["fold"], fi)
            self.assertEqual(st["o_min"], int(blk[0]))
            self.assertEqual(st["o_max"], int(blk[-1]))
            self.assertEqual(st["forbidden_lo"], int(blk[0]) - 2)
            self.assertEqual(st["forbidden_hi"], int(blk[-1]) + 24)

        exp_full = seasonal(forecast(coeff_true, series[origins], origins))
        exp_cut = seasonal(forecast(rr._cut_operator(coeff_true), series[origins], origins))
        self.assertLessEqual(float(np.max(np.abs(ref_full.astype(np.float64) - exp_full.astype(np.float64)))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(ref_cut.astype(np.float64) - exp_cut.astype(np.float64)))), 1e-5)

    def test_zero_leakage_buffer_and_outside_sensitivity(self) -> None:
        series = _make_damped_xro_series(264, seed=7)
        origins = np.arange(2, 263, dtype=np.int64)
        base_full, base_cut, stats = rr.independent_crossfit_xro(series, origins, folds=10)

        # Pick interior fold 4 and mutate states strictly inside its forbidden buffer [lo, hi] \ fold_o.
        st = stats[4]
        lo, hi, o_min, o_max = st["forbidden_lo"], st["forbidden_hi"], st["o_min"], st["o_max"]
        mask_fold = (origins >= o_min) & (origins <= o_max)

        mutated = series.copy()
        mutated[lo:o_min] += np.float32(0.15)            # 2 pre-origin buffer states
        mutated[o_max + 1 : hi + 1] -= np.float32(0.15)  # 24 post-origin buffer states
        mut_full, mut_cut, _ = rr.independent_crossfit_xro(mutated, origins, folds=10)
        self.assertTrue(np.array_equal(base_full[mask_fold], mut_full[mask_fold]))
        self.assertTrue(np.array_equal(base_cut[mask_fold], mut_cut[mask_fold]))

        # Mutating a state strictly outside [lo, hi] MUST change fold 4's fitted forecast.
        outside = series.copy()
        outside[lo - 3] += np.float32(0.20)
        out_full, _, _ = rr.independent_crossfit_xro(outside, origins, folds=10)
        self.assertFalse(np.array_equal(base_full[mask_fold], out_full[mask_fold]))
        self.assertGreater(float(np.max(np.abs(base_full[mask_fold] - out_full[mask_fold]))), 1e-6)

    def test_verify_crossfit_return_formats_and_buggy_mock_rejections(self) -> None:
        from models.recharge import fit_operator, forecast, seasonal

        series = _make_damped_xro_series(264, seed=11)
        origins = np.arange(2, 263, dtype=np.int64)
        ref_full, ref_cut, _ = rr.independent_crossfit_xro(series, origins, folds=10)

        # 1. All 3 return conventions pass.
        res_arr = rr.verify_crossfit(series, origins, lambda s, o, folds=10: np.stack((ref_full, ref_cut), axis=-1))
        self.assertLessEqual(res_arr["full_max_err"], 1e-7)
        rr.verify_crossfit(series, origins, lambda s, o, folds=10: (ref_full, ref_cut))
        rr.verify_crossfit(series, origins, lambda s, o, folds=10: {"full": ref_full, "cut": ref_cut})

        # 2. Mock that shifts one entry above atol -> fails with explicit diagnostics.
        bad_full = ref_full.copy()
        bad_full[20, 5] += np.float32(1e-4)
        with self.assertRaises(ValueError) as ctx:
            rr.verify_crossfit(series, origins, lambda s, o, folds=10: (bad_full, ref_cut), atol=2e-5)
        msg = str(ctx.exception)
        self.assertIn("worst_fold=", msg)
        self.assertIn(f"worst_origin={int(origins[20])}", msg)
        self.assertIn("worst_lead=7", msg)

        # 3. Mock that bridges the gap via concatenation + fit_operator (shifts calendar phases & bridges gap) -> FAILS.
        def _bridged_mock(s: Any, o: Any, folds: int = 10) -> Any:
            s64 = np.asarray(s, dtype=np.float64)
            out_f = np.empty((len(o), 22), dtype=np.float32)
            out_c = np.empty((len(o), 22), dtype=np.float32)
            pos = 0
            for blk in np.array_split(np.asarray(o, dtype=np.int64), folds):
                lo, hi = int(blk[0]) - 2, int(blk[-1]) + 24
                glued = np.concatenate((s64[:lo], s64[hi + 1 :]), axis=0)
                cf = fit_operator(glued, variant="xro")
                end = pos + blk.size
                out_f[pos:end] = seasonal(forecast(cf, s64[blk], blk))
                out_c[pos:end] = seasonal(forecast(rr._cut_operator(cf), s64[blk], blk))
                pos = end
            return np.stack((out_f, out_c), axis=-1)

        with self.assertRaises(ValueError):
            rr.verify_crossfit(series, origins, _bridged_mock, folds=10, atol=2e-5)

        # 4. Mock that leaks boundary transition (lo - 1 -> lo) into OLS -> FAILS.
        def _leaky_mock(s: Any, o: Any, folds: int = 10) -> Any:
            s64 = np.asarray(s, dtype=np.float64)
            all_t = np.arange(s64.shape[0] - 1, dtype=np.int64)
            th_ev = 2.0 * np.pi * np.arange(12, dtype=np.float64) / 12.0
            b_ev = np.column_stack((np.ones(12), np.cos(th_ev), np.sin(th_ev), np.cos(2 * th_ev), np.sin(2 * th_ev)))
            out_f = np.empty((len(o), 22), dtype=np.float32)
            out_c = np.empty((len(o), 22), dtype=np.float32)
            pos = 0
            for blk in np.array_split(np.asarray(o, dtype=np.int64), folds):
                lo, hi = int(blk[0]) - 2, int(blk[-1]) + 24
                t_keep = all_t[(all_t < lo) | (all_t > hi)]  # BUG: includes t = lo - 1 whose x_next is lo!
                xc, xn = s64[t_keep], s64[t_keep + 1]
                th_tr = 2.0 * np.pi * ((t_keep % 12) + 0.5) / 12.0
                b_tr = np.column_stack((np.ones_like(th_tr), np.cos(th_tr), np.sin(th_tr), np.cos(2 * th_tr), np.sin(2 * th_tr)))
                cf = np.zeros((12, 10, 13), dtype=np.float64)
                for eq in range(10):
                    cols = tuple(range(10)) + ((10, 11) if eq == 0 else ((12,) if eq == 5 else ()))
                    feats = np.column_stack([xc[:, c] if c < 10 else (xc[:, 0] ** 2 if c == 10 else (xc[:, 0] * xc[:, 1] if c == 11 else xc[:, 5] ** 2)) for c in cols])
                    des = (feats[:, :, None] * b_tr[:, None, :]).reshape(len(t_keep), 5 * len(cols))
                    beta, _, _, _ = np.linalg.lstsq(des, 12.0 * (xn[:, eq] - xc[:, eq]), rcond=None)
                    m_vals = b_ev @ beta.reshape(len(cols), 5).T
                    for ci, col_i in enumerate(cols):
                        cf[:, eq, col_i] = m_vals[:, ci]
                end = pos + blk.size
                out_f[pos:end] = seasonal(forecast(cf, s64[blk], blk))
                out_c[pos:end] = seasonal(forecast(rr._cut_operator(cf), s64[blk], blk))
                pos = end
            return out_f, out_c

        with self.assertRaises(ValueError):
            rr.verify_crossfit(series, origins, _leaky_mock, folds=10, atol=2e-5)

    def test_scatter_grid_bounds_guard(self) -> None:
        _, _, row, mon, valid = _synth_issue_index(1, 24, 23, 24)
        vals = np.zeros((row.shape[0], 22), dtype=np.float32)
        bad_row = row.copy()
        idx_i, idx_l = np.nonzero(valid)
        bad_row[idx_i[0], idx_l[0]] = 22  # t_row = -1 -> out of bounds
        with self.assertRaises(ValueError):
            rr._scatter_grid(vals, bad_row, mon, valid, 23, 1)

    @unittest.skipIf(scipy_mod is None, "scipy required to compare against scripts.horizon_data.issue_index")
    def test_synth_issue_index_matches_horizon_data(self) -> None:
        from scripts.horizon_data import issue_index
        a = _synth_issue_index(1, 12, 0, 8)
        b = issue_index(1, 12, 0, 8)
        for x, y in zip(a, b):
            self.assertTrue(np.array_equal(x, y))


if torch_nn is not None:
    class _AltOriginStatesGate(torch_nn.Module):
        """Synthetic gate with (origin, states) -> weights[B, 22, 4] signature."""

        def __init__(self, variant: str) -> None:
            super().__init__()
            self.variant = variant
            self.fc1 = torch_nn.Linear(13, 12)
            self.fc2 = torch_nn.Linear(12, 4)

        def forward(self, origin: Any, states: Any) -> Any:
            bsz = int(origin.shape[0])
            leads = torch.arange(2, 24, dtype=torch.float32)
            lf = ((leads - 12.5) / 10.5).view(1, 22, 1).expand(bsz, 22, 1)
            om = torch.remainder(origin, 12).to(torch.float32) * (2.0 * math.pi / 12.0)
            op = torch.stack((torch.sin(om), torch.cos(om), torch.sin(2 * om), torch.cos(2 * om)), dim=-1).unsqueeze(1).expand(bsz, 22, 4)
            tm = torch.remainder(origin[:, None] + torch.arange(2, 24, dtype=torch.int64)[None, :], 12).to(torch.float32) * (2.0 * math.pi / 12.0)
            tp = torch.stack((torch.sin(tm), torch.cos(tm), torch.sin(2 * tm), torch.cos(2 * tm)), dim=-1)
            sf = torch.stack((states[:, -1, 0], states[:, -1, 1], states[:, -1, 0] - states[:, 0, 0], states[:, -1, 1] - states[:, 0, 1]), dim=-1).unsqueeze(1).expand(bsz, 22, 4)
            feat = torch.cat((lf, op, tp, sf), dim=-1)
            logits = self.fc2(torch.nn.functional.silu(self.fc1(feat)))
            for ch in rr.ZERO_CHANNELS[self.variant]:
                logits[:, :, ch] = float("-inf")
            return torch.softmax(logits, dim=-1)

    class _BadSigGate(torch_nn.Module):
        def forward(self, a: Any, b: Any, c: Any) -> Any:
            return a


@unittest.skipIf(np is None or torch is None, "numpy and torch are required for end-to-end replay tests")
class TestEndToEndRoutedReplay(unittest.TestCase):
    """End-to-end synthetic replay audit with real HorizonNet, Gate, recharge, and crossfit_states."""

    def _build_synthetic_suite(
        self, root: Path, tasks: Sequence[Tuple[str, int]] = rr.TASKS,
    ) -> Tuple[Path, Path, Path, Path, Dict[str, Any], Any]:
        from models.horizon import HorizonNet
        from models.routed_forecast import Gate

        soda_rows, godas_rows = 24, 3
        spec: Dict[str, Any] = {
            "epochs": 2,
            "batch_size": 20,
            "ocean_lr": 0.0005,
            "gate_lr": 0.005,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "threads": 1,
            "folds": 10,
            "splits": {
                "soda_dev_train": [0, 20],
                "soda_dev_val": [23, 24],   # 3-year causal gap [20, 23)
                "soda_post_train": [0, 24],
                "godas_eval": [2, 3],
            },
            "samples": {
                "dev_val_issues": 33,
                "dev_val_valid_targets": 264,
                "godas_issues": 33,
                "godas_valid_targets": 264,
                "soda_dev_phys_months": 24 + 12 * 20,
                "soda_post_phys_months": 24 + 12 * 24,
            },
        }
        rng = np.random.default_rng(2026)
        soda_f = rng.normal(0.0, 0.5, size=(1, 12 * soda_rows + 24, 2, 24, 72)).astype(np.float32)
        soda_y = rng.normal(0.0, 0.8, size=(1, soda_rows, 12)).astype(np.float32)
        soda_s = _make_damped_xro_series(12 * soda_rows + 24, seed=101)[None, :, :]
        godas_f = rng.normal(0.0, 0.5, size=(1, 12 * godas_rows + 24, 2, 24, 72)).astype(np.float32)
        godas_y = rng.normal(0.0, 0.8, size=(1, godas_rows, 12)).astype(np.float32)
        godas_s = _make_damped_xro_series(12 * godas_rows + 24, seed=202)[None, :, :]

        def _loader(_data: Path, src: str) -> Tuple[Any, Any, Any]:
            if src == "SODA":
                return soda_f, soda_y, soda_s
            if src == "GODAS":
                return godas_f, godas_y, godas_s
            raise AssertionError(f"Forbidden source requested: {src!r}")

        data_dir, horizon_dir, ref_dir, runs_root = (
            root / "data", root / "horizon", root / "reference", root / "routed",
        )
        for d in (data_dir, horizon_dir, ref_dir, runs_root):
            d.mkdir(parents=True, exist_ok=True)

        # Frozen physics & reference NPZs.
        _, dev_o, dev_r, dev_m, dev_v = _synth_issue_index(1, soda_rows, 23, 24)
        _, god_o, god_r, god_m, god_v = _synth_issue_index(1, godas_rows, 2, 3)
        dev_fz = rr.compute_frozen_grids(soda_s[0, :264], soda_s[0], soda_y[0], dev_o, dev_r, dev_m, dev_v, 23, 24)
        god_fz = rr.compute_frozen_grids(soda_s[0, :312], godas_s[0], godas_y[0], god_o, god_r, god_m, god_v, 2, 3)
        np.savez(str(ref_dir / "dev.npz"), truth=dev_fz["truth"], xro=dev_fz["full"], decoupled=dev_fz["cut"])
        np.savez(str(ref_dir / "godas.npz"), truth=god_fz["truth"], xro=god_fz["full"], decoupled=god_fz["cut"])

        # Horizon both/S{seed} sources + plant corrupt eval sentinels that MUST never be read.
        torch.set_num_threads(1)
        used_seeds = tuple(dict.fromkeys(s for _, s in tasks))
        h_srcs: Dict[int, Dict[str, Any]] = {}
        base_nets: Dict[int, Any] = {}
        for s in used_seeds:
            torch.manual_seed(s)
            net = HorizonNet(True, True, True)
            net.eval()
            base_nets[s] = net
            hdir = horizon_dir / "both" / f"S{s}"
            hdir.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, str(hdir / "pre.pt"))
            pre_sha = rr._file_sha256(hdir / "pre.pt")
            hmf = {
                "schema_version": "horizon_v1", "status": "completed", "smoke": False, "variant": "both",
                "seed": s, "distill_mode": None, "model_flags": {"local": True, "state": True, "season": True},
                "sha256": {"weights": {"pre.pt": pre_sha}},
            }
            (hdir / "run.json").write_text(json.dumps(hmf, indent=2, sort_keys=True), encoding="utf-8")
            for sentinel in ("dev.pt", "post.pt", "dev.npz", "godas.npz"):
                (hdir / sentinel).write_bytes(b"CORRUPT_MUST_NOT_BE_READ")
            h_srcs[s] = {"pre_pt_sha256": pre_sha, "horizon_run_json_sha256": rr._file_sha256(hdir / "run.json")}

        code_sha = {"routed_forecast.py": _sha_bytes(b"syn-rf"), "horizon.py": _sha_bytes(b"syn-hn")}
        for variant, seed in tasks:
            rdir, mf = _make_routed_task_dir(runs_root, variant, seed, h_srcs[seed], spec=spec, code_sha=code_sha)
            ocean_sd = {k: v.detach().cpu().clone() for k, v in base_nets[seed].state_dict().items()}
            if variant == "plain":
                gate_sd = None
            else:
                torch.manual_seed(seed + 10)
                g = Gate(variant)
                # Give non-zero output weights so routing weights are genuinely non-trivial.
                with torch.no_grad():
                    g.fc2.weight.normal_(0.0, 0.2)
                gate_sd = {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}

            ckpt = {"ocean": ocean_sd, "gate": gate_sd}
            torch.save(ckpt, str(rdir / "dev.pt"))
            torch.save(ckpt, str(rdir / "post.pt"))

            dev_rep, _, _ = rr.replay_checkpoint(
                rdir / "dev.pt", variant, soda_f[0], soda_s[0], dev_o, dev_r, dev_m, dev_v, 23, 24,
                dev_fz["issue_full"], dev_fz["issue_cut"], atol=2e-5, model_cls=HorizonNet, gate_cls=Gate,
            )
            god_rep, _, _ = rr.replay_checkpoint(
                rdir / "post.pt", variant, godas_f[0], godas_s[0], god_o, god_r, god_m, god_v, 2, 3,
                god_fz["issue_full"], god_fz["issue_cut"], atol=2e-5, model_cls=HorizonNet, gate_cls=Gate,
            )
            np.savez(
                str(rdir / "dev.npz"), truth=dev_fz["truth"], full=dev_fz["full"], cut=dev_fz["cut"],
                ocean=dev_rep["ocean"], weights=dev_rep["weights"], pred=dev_rep["pred"],
            )
            np.savez(
                str(rdir / "godas.npz"), truth=god_fz["truth"], full=god_fz["full"], cut=god_fz["cut"],
                ocean=god_rep["ocean"], weights=god_rep["weights"], pred=god_rep["pred"],
            )

            w_hashes = {fn: rr._file_sha256(rdir / fn) for fn in ("dev.pt", "post.pt")}
            o_hashes = {fn: rr._file_sha256(rdir / fn) for fn in ("dev.npz", "godas.npz")}
            mf["sha256"]["weights"] = dict(w_hashes)
            mf["sha256"]["outputs"] = dict(o_hashes)
            mf["save_before_eval_proof"]["pre_eval_weight_sha256"] = dict(w_hashes)
            mf["save_before_eval_proof"]["post_eval_weight_sha256"] = dict(w_hashes)
            (rdir / "run.json").write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")

        return runs_root, data_dir, horizon_dir, ref_dir, spec, _loader

    @staticmethod
    def _resave_npz_and_rehash(rdir: Path, npz_name: str, arrays: Mapping[str, Any]) -> None:
        np.savez(str(rdir / npz_name), **arrays)
        mf = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        mf["sha256"]["outputs"][npz_name] = rr._file_sha256(rdir / npz_name)
        (rdir / "run.json").write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")

    def test_full_21_task_positive_audit_weights_only_and_clean_json(self) -> None:
        from models.horizon import HorizonNet
        from models.routed_forecast import Gate, crossfit_states

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root, data_dir, horizon_dir, ref_dir, spec, loader = self._build_synthetic_suite(root, rr.TASKS)

            real_load = torch.load
            load_calls: List[bool] = []

            def _spy_load(*args: Any, **kwargs: Any) -> Any:
                load_calls.append(bool(kwargs.get("weights_only", False)))
                return real_load(*args, **kwargs)

            with mock.patch.object(torch, "load", side_effect=_spy_load):
                report = rr.audit_routed(
                    runs_root, data_dir, horizon_dir, ref_dir, atol=2e-5, spec=spec, tasks=None,
                    load_source_fn=loader, issue_index_fn=_synth_issue_index,
                    model_cls=HorizonNet, gate_cls=Gate, crossfit_fn=crossfit_states,
                )

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["totals"]["tasks_verified"], 21)
            self.assertEqual(report["totals"]["checkpoints_replayed"], 42)
            self.assertTrue(report["aggregate_checks"]["directory_layout_exact"])
            self.assertEqual(report["aggregate_checks"]["variants_checked"], 7)
            self.assertLessEqual(report["max_errors"]["overall"], 2e-5)
            # 3 horizon pre.pt + 42 routed dev/post.pt = 45 loads, ALL weights_only=True.
            self.assertEqual(len(load_calls), 45)
            self.assertTrue(all(load_calls))

            out_file = rr.write_audit_atomic(root / "audit-out", report)
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            rr.sanitize_json_payload(parsed)
            self.assertEqual(parsed["totals"]["tasks_verified"], 21)

    def test_all_negative_tampering_cases(self) -> None:
        from models.horizon import HorizonNet
        from models.routed_forecast import Gate, crossfit_states

        def _run_one(runs_root: Path, data_dir: Path, hdir: Path, ref_dir: Path, spec: Dict[str, Any], loader: Any, task: Tuple[str, int]) -> Dict[str, Any]:
            return rr.audit_routed(
                runs_root, data_dir, hdir, ref_dir, atol=2e-5, spec=spec, tasks=(task,),
                load_source_fn=loader, issue_index_fn=_synth_issue_index,
                model_cls=HorizonNet, gate_cls=Gate, crossfit_fn=crossfit_states,
            )

        real_verify_crossfit = rr.verify_crossfit
        cf_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        cf_refs: List[Any] = []

        def _memo_verify_crossfit(
            series: Any,
            origins: Any,
            crossfit_fn: Any,
            *,
            folds: int = rr.DEFAULT_FOLDS,
            atol: float = rr.DEFAULT_ATOL,
        ) -> Dict[str, Any]:
            s_arr = np.ascontiguousarray(series)
            o_arr = np.ascontiguousarray(origins)
            if not any(r is crossfit_fn for r in cf_refs):
                cf_refs.append(crossfit_fn)
            key = (
                s_arr.dtype.str, s_arr.shape, sha256(s_arr.tobytes()).hexdigest(),
                o_arr.dtype.str, o_arr.shape, sha256(o_arr.tobytes()).hexdigest(),
                id(crossfit_fn), int(folds), float(atol),
            )
            if key not in cf_cache:
                cf_cache[key] = copy.deepcopy(
                    real_verify_crossfit(series, origins, crossfit_fn, folds=folds, atol=atol)
                )
            return copy.deepcopy(cf_cache[key])

        with tempfile.TemporaryDirectory() as tmp:
            subset = (("dual", 42), ("shrink", 42), ("full_only", 42), ("cut_only", 42), ("plain", 42))
            runs_root, data_dir, hdir, ref_dir, spec, loader = self._build_synthetic_suite(Path(tmp), subset)

            with mock.patch.object(rr, "verify_crossfit", side_effect=_memo_verify_crossfit):
                # Baseline passes for every task in subset.
                for t in subset:
                    self.assertEqual(_run_one(runs_root, data_dir, hdir, ref_dir, spec, loader, t)["status"], "PASS")

                # Helper to mutate one NPZ temporarily and assert failure.
                def _assert_npz_tamper_fails(variant: str, npz_name: str, mutator: Any) -> None:
                    rdir = runs_root / variant / "S42"
                    with np.load(str(rdir / npz_name), allow_pickle=False) as z:
                        orig = {k: np.array(z[k], copy=True) for k in z.files}
                    mod = {k: np.array(v, copy=True) for k, v in orig.items()}
                    mutator(mod)
                    self._resave_npz_and_rehash(rdir, npz_name, mod)
                    try:
                        with self.assertRaises(ValueError):
                            _run_one(runs_root, data_dir, hdir, ref_dir, spec, loader, (variant, 42))
                    finally:
                        self._resave_npz_and_rehash(rdir, npz_name, orig)

                # 1. Perturbed pred, ocean, weights (> atol).
                _assert_npz_tamper_fails("dual", "godas.npz", lambda d: d["pred"].__setitem__((0, 0, 0), d["pred"][0, 0, 0] + np.float32(5e-5)))
                _assert_npz_tamper_fails("dual", "dev.npz", lambda d: d["ocean"].__setitem__((0, 0, 0), d["ocean"][0, 0, 0] + np.float32(5e-5)))
                _assert_npz_tamper_fails("dual", "godas.npz", lambda d: d["weights"].__setitem__((0, 0, 0, 0), d["weights"][0, 0, 0, 0] + np.float32(5e-5)))

                # 2. Broken simplex sum and genuinely negative weight (unit-checked directly & via full audit).
                def _break_sum(d: Dict[str, Any]) -> None:
                    d["weights"][0, 0, 0, 3] += np.float32(0.05)
                def _make_neg(d: Dict[str, Any]) -> None:
                    d["weights"][0, 0, 0, 0] += d["weights"][0, 0, 0, 3] + np.float32(0.05)
                    d["weights"][0, 0, 0, 3] = np.float32(-0.05)
                    w = d["weights"][0, 0, 0]
                    d["pred"][0, 0, 0] = w[0] * d["ocean"][0, 0, 0] + w[1] * d["full"][0, 0, 0] + w[2] * d["cut"][0, 0, 0]
                _assert_npz_tamper_fails("dual", "dev.npz", _break_sum)
                _assert_npz_tamper_fails("dual", "dev.npz", _make_neg)
                with self.assertRaises(ValueError):
                    rr._check_weights(np.array([[[1.05, 0.0, 0.0, -0.05]]], dtype=np.float32), "dual", "neg")
                with self.assertRaises(ValueError):
                    rr._check_weights(np.array([[[0.5, 0.5, 0.1, 0.0]]], dtype=np.float32), "dual", "sum")
                with self.assertRaises(ValueError):
                    rr._check_weights(np.array([[[0.5, 0.2, 0.0, 0.3]]], dtype=np.float32), "shrink", "mask")

                # 2b. Saved full/cut perturbation in NPZ caught directly.
                _assert_npz_tamper_fails("dual", "godas.npz", lambda d: d["full"].__setitem__((0, 0, 0), d["full"][0, 0, 0] + np.float32(1e-3)))
                _assert_npz_tamper_fails("dual", "godas.npz", lambda d: d["cut"].__setitem__((0, 0, 0), d["cut"][0, 0, 0] + np.float32(1e-3)))

                # 3. Forbidden zero-channel leaks in shrink, full_only, cut_only, and plain.
                def _leak_channel(ch: int) -> Any:
                    def _fn(d: Dict[str, Any]) -> None:
                        d["weights"][0, 0, 0, 0] -= np.float32(0.02)
                        d["weights"][0, 0, 0, ch] += np.float32(0.02)
                        w = d["weights"][0, 0, 0]
                        d["pred"][0, 0, 0] = w[0] * d["ocean"][0, 0, 0] + w[1] * d["full"][0, 0, 0] + w[2] * d["cut"][0, 0, 0]
                    return _fn
                _assert_npz_tamper_fails("shrink", "dev.npz", _leak_channel(1))
                _assert_npz_tamper_fails("shrink", "dev.npz", _leak_channel(2))
                _assert_npz_tamper_fails("full_only", "godas.npz", _leak_channel(2))
                _assert_npz_tamper_fails("cut_only", "godas.npz", _leak_channel(1))
                _assert_npz_tamper_fails("plain", "dev.npz", _leak_channel(3))

                # 4. Wrong NPZ key and wrong dtype/shape.
                _assert_npz_tamper_fails("dual", "dev.npz", lambda d: d.__setitem__("extra", d["pred"].copy()))
                _assert_npz_tamper_fails("dual", "dev.npz", lambda d: d.__setitem__("pred", d["pred"].astype(np.float64)))

                # 5. plain with non-None gate in checkpoint -> FAILS.
                pdir = runs_root / "plain" / "S42"
                orig_pt = (pdir / "dev.pt").read_bytes()
                orig_mf = (pdir / "run.json").read_text(encoding="utf-8")
                try:
                    ckpt = torch.load(str(pdir / "dev.pt"), map_location="cpu", weights_only=True)
                    ckpt["gate"] = Gate("static").state_dict()
                    torch.save(ckpt, str(pdir / "dev.pt"))
                    mf = json.loads(orig_mf)
                    h_new = rr._file_sha256(pdir / "dev.pt")
                    mf["sha256"]["weights"]["dev.pt"] = h_new
                    mf["save_before_eval_proof"]["pre_eval_weight_sha256"]["dev.pt"] = h_new
                    mf["save_before_eval_proof"]["post_eval_weight_sha256"]["dev.pt"] = h_new
                    (pdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        _run_one(runs_root, data_dir, hdir, ref_dir, spec, loader, ("plain", 42))
                finally:
                    (pdir / "dev.pt").write_bytes(orig_pt)
                    (pdir / "run.json").write_text(orig_mf, encoding="utf-8")

                # 6. Tampered dev.pt weights (re-hashed in run.json) caught by CPU replay.
                ddir = runs_root / "dual" / "S42"
                orig_dpt = (ddir / "dev.pt").read_bytes()
                orig_dmf = (ddir / "run.json").read_text(encoding="utf-8")
                try:
                    ckpt = torch.load(str(ddir / "dev.pt"), map_location="cpu", weights_only=True)
                    ckpt["gate"]["fc2.bias"] = ckpt["gate"]["fc2.bias"] + torch.tensor([0.0, 0.5, 0.0, 0.0])
                    torch.save(ckpt, str(ddir / "dev.pt"))
                    mf = json.loads(orig_dmf)
                    h_new = rr._file_sha256(ddir / "dev.pt")
                    mf["sha256"]["weights"]["dev.pt"] = h_new
                    mf["save_before_eval_proof"]["pre_eval_weight_sha256"]["dev.pt"] = h_new
                    mf["save_before_eval_proof"]["post_eval_weight_sha256"]["dev.pt"] = h_new
                    (ddir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        _run_one(runs_root, data_dir, hdir, ref_dir, spec, loader, ("dual", 42))
                finally:
                    (ddir / "dev.pt").write_bytes(orig_dpt)
                    (ddir / "run.json").write_text(orig_dmf, encoding="utf-8")

                # 7. full/cut mismatch vs --reference -> FAILS.
                ref_path = ref_dir / "godas.npz"
                orig_ref = ref_path.read_bytes()
                try:
                    with np.load(str(ref_path), allow_pickle=False) as z:
                        r_arrs = {k: np.array(z[k], copy=True) for k in z.files}
                    r_arrs["xro"][0, 0, 0] += np.float32(1e-3)
                    np.savez(str(ref_path), **r_arrs)
                    with self.assertRaises(ValueError):
                        _run_one(runs_root, data_dir, hdir, ref_dir, spec, loader, ("dual", 42))
                finally:
                    ref_path.write_bytes(orig_ref)

            # 8. Unpatched real verify_crossfit: in-place mutation by crossfit_fn cannot corrupt soda_s, and dt0 != 0 rejected.
            def _mutating_crossfit(s: Any, o: Any, folds: int = 10) -> Any:
                out = crossfit_states(s, o, folds=folds)
                s[:] = 999.0
                return out

            rep_iso = rr.audit_routed(
                runs_root, data_dir, hdir, ref_dir, atol=2e-5, spec=spec, tasks=(("dual", 42),),
                load_source_fn=loader, issue_index_fn=_synth_issue_index,
                model_cls=HorizonNet, gate_cls=Gate, crossfit_fn=_mutating_crossfit,
            )
            self.assertEqual(rep_iso["status"], "PASS")
            bad_dt0 = copy.deepcopy(spec)
            bad_dt0["splits"]["soda_dev_train"] = [1, 20]
            with self.assertRaises(ValueError):
                _run_one(runs_root, data_dir, hdir, ref_dir, bad_dt0, loader, ("dual", 42))

    def test_call_gate_alt_signature_and_fail_closed(self) -> None:
        g = _AltOriginStatesGate("full_only")
        g.eval()
        o_t = torch.tensor([10, 15], dtype=torch.int64)
        s_t = torch.randn(2, 3, 10, dtype=torch.float32)
        oc_t = torch.randn(2, 22, dtype=torch.float32)
        fu_t = torch.randn(2, 22, dtype=torch.float32)
        cu_t = torch.randn(2, 22, dtype=torch.float32)
        blend, w_np = rr._call_gate(g, o_t, s_t, oc_t, fu_t, cu_t, "full_only", 2e-5)
        self.assertEqual(blend.shape, (2, 22))
        self.assertEqual(w_np.shape, (2, 22, 4))
        self.assertEqual(float(np.max(np.abs(w_np[..., 2]))), 0.0)

        with self.assertRaises(ValueError):
            rr._call_gate(_BadSigGate(), o_t, s_t, oc_t, fu_t, cu_t, "dual", 2e-5)


if __name__ == "__main__":
    unittest.main()
