"""Unit tests for scripts/score_routed.py (purely synthetic inputs, Python 3.9)."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import score_routed as sr  # noqa: E402


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError:
        raise unittest.SkipTest("numpy not available")
    return np


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _make_weights(variant: str, shape3: Tuple[int, int, int], rng: Any) -> Any:
    """Create valid float32 convex routing weights respecting MASKED_COLS."""
    np = _require_numpy()
    raw = rng.uniform(0.15, 0.85, size=shape3 + (4,)).astype(np.float64)
    if variant == "plain":
        w = np.zeros(shape3 + (4,), dtype=np.float64)
        w[..., 0] = 1.0
        return w.astype(np.float32)
    for col in sr.MASKED_COLS[variant]:
        raw[..., col] = 0.0
    w = (raw / raw.sum(axis=-1, keepdims=True)).astype(np.float32)
    for col in sr.MASKED_COLS[variant]:
        w[..., col] = np.float32(0.0)
    w /= w.sum(axis=-1, keepdims=True)
    return w


def _make_routed_run_json(
    variant: str,
    seed: int,
    w_sha: Dict[str, str],
    o_sha: Dict[str, str],
    source_sha: Dict[str, str],
    code_sha: Dict[str, str],
) -> Dict[str, Any]:
    """Build run.json matching scripts/train_routed.py exact schema (omitting smoke)."""
    is_plain = variant == "plain"
    dev_losses = [{"epoch": i + 1, "loss": 0.45 - 0.01 * i, "obs_mse": 0.45 - 0.01 * i} for i in range(sr.FT_EPOCHS)]
    post_losses = [{"epoch": i + 1, "loss": 0.40 - 0.01 * i, "obs_mse": 0.40 - 0.01 * i} for i in range(sr.FT_EPOCHS)]
    return {
        "schema_version": sr.SCHEMA_VERSION,
        "status": "completed",
        "variant": variant,
        "seed": seed,
        "experts": ["neural", "full", "cut", "zero"],
        "source_both": {"variant": "both", "seed": seed, "run_json_sha256": source_sha["run.json"], "pre_pt_sha256": source_sha["pre.pt"]},
        "parameters": {"ocean": 12000, "gate": 0 if is_plain else 128, "total": 12000 if is_plain else 12128},
        "hyperparams": {
            "ft_epochs": sr.FT_EPOCHS,
            "ocean_lr": 0.0005,
            "gate_lr": None if is_plain else 0.005,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "ft_batch_size": 20,
            "crossfit_folds": None if is_plain else 10,
            "gate_init_seed": None if is_plain else seed + 10,
            "order_seed": seed + 1,
            "splits": {k: list(v) for k, v in sr.EXP_SPLITS.items()},
            "threads": 1,
            "deterministic": True,
        },
        "elapsed_seconds": {"dev": 1.2, "post": 1.5, "dev_eval": 0.2, "godas_eval": 0.2, "total": 3.1},
        "epoch_losses": {"dev": dev_losses, "post": post_losses},
        "weights": {"dev": "dev.pt", "post": "post.pt"},
        "outputs": {"dev": "dev.npz", "godas": "godas.npz"},
        "sha256": {
            "code": dict(code_sha),
            "source": dict(source_sha),
            "weights": dict(w_sha),
            "outputs": dict(o_sha),
        },
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 100.0,
            "weights_saved_at_utc": "2026-12-25T00:00:00+00:00",
            "dev_eval_started_at_monotonic": 101.0,
            "godas_opened": True,
            "godas_opened_at_monotonic": 102.0,
            "pre_eval_weight_sha256": dict(w_sha),
            "post_eval_weight_sha256": dict(w_sha),
            "weights_unchanged_after_eval": True,
        },
    }


def _build_synthetic_campaign(
    root: Path,
    cancel_dual_seeds: bool = False,
    constant_plain: bool = False,
    plain_drift_soda_s43: float = 0.0,
    plain_drift_godas_s44: float = 0.0,
) -> Dict[str, Any]:
    """Build synthetic routed-v1, horizon-v1, grid.npz, and xro-alone-v1."""
    np = _require_numpy()
    rng = np.random.RandomState(202612)
    runs_root = root / "routed_v1"
    horizon_root = root / "horizon_v1"
    ref_dir = root / "xro_alone_v1"
    grid_path = root / "grid.npz"
    runs_root.mkdir(parents=True, exist_ok=True)
    horizon_root.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    (runs_root / "smoke").mkdir()
    (runs_root / "logs").mkdir()

    grid_truth_23 = rng.normal(0.0, 1.0, size=(23, 12, sr.N_GODAS_YEARS)).astype(np.float64)
    godas_truth = grid_truth_23[1:].astype(np.float32)
    soda_truth = rng.normal(0.0, 1.0, size=(22, 12, sr.N_SODA_YEARS)).astype(np.float32)

    ref_s_xro = (soda_truth + rng.normal(0.0, 0.45, size=soda_truth.shape)).astype(np.float32)
    ref_s_cut = (soda_truth + rng.normal(0.0, 0.55, size=soda_truth.shape)).astype(np.float32)
    ref_g_xro = (godas_truth + rng.normal(0.0, 0.45, size=godas_truth.shape)).astype(np.float32)
    ref_g_cut = (godas_truth + rng.normal(0.0, 0.55, size=godas_truth.shape)).astype(np.float32)
    np.savez(str(ref_dir / "dev.npz"), truth=soda_truth, xro=ref_s_xro, decoupled=ref_s_cut,
             linear=ref_s_xro, ro=ref_s_cut)
    np.savez(str(ref_dir / "godas.npz"), truth=godas_truth, xro=ref_g_xro, decoupled=ref_g_cut,
             linear=ref_g_xro, ro=ref_g_cut)

    np.savez(
        str(grid_path),
        truth=grid_truth_23,
        pre=grid_truth_23 + rng.normal(0.0, 0.70, size=grid_truth_23.shape),
        post=grid_truth_23 + rng.normal(0.0, 0.55, size=grid_truth_23.shape),
        ham=grid_truth_23 + rng.normal(0.0, 0.50, size=grid_truth_23.shape),
        persistence=grid_truth_23 + rng.normal(0.0, 0.90, size=grid_truth_23.shape),
    )

    both_soda: Dict[int, Any] = {}
    both_godas: Dict[int, Any] = {}
    both_source_sha: Dict[int, Dict[str, str]] = {}
    for hv, sig in (("xro", 0.35), ("both", 0.48)):
        for seed in sr.SEEDS:
            hdir = horizon_root / hv / f"S{seed}"
            hdir.mkdir(parents=True, exist_ok=True)
            pre_p = hdir / "pre.pt"
            pre_p.write_bytes(f"horizon-pre-{hv}-{seed}".encode("utf-8"))
            pre_sha = _sha256_file(pre_p)
            s_pre = (soda_truth + rng.normal(0.0, sig + 0.1, size=soda_truth.shape)).astype(np.float32)
            s_dev = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
            g_pre = (godas_truth + rng.normal(0.0, sig + 0.1, size=godas_truth.shape)).astype(np.float32)
            g_post = (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32)
            dev_p, god_p = hdir / "dev.npz", hdir / "godas.npz"
            np.savez(str(dev_p), truth=soda_truth, pre=s_pre, dev=s_dev)
            np.savez(str(god_p), truth=godas_truth, pre=g_pre, post=g_post)
            hrj = {
                "schema_version": "horizon_v1",
                "status": "completed",
                "variant": hv,
                "seed": seed,
                "smoke": False,
                "sha256": {
                    "weights": {"pre.pt": pre_sha},
                    "outputs": {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(god_p)},
                },
            }
            hrj_p = hdir / "run.json"
            hrj_p.write_text(json.dumps(hrj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if hv == "both":
                both_soda[seed] = s_dev
                both_godas[seed] = g_post
                both_source_sha[seed] = {"pre.pt": pre_sha, "run.json": _sha256_file(hrj_p)}

    code_sha = {
        "train_routed.py": hashlib.sha256(b"train_routed.py").hexdigest(),
        "routed_forecast.py": hashlib.sha256(b"routed_forecast.py").hexdigest(),
    }
    dual_s_e1 = rng.normal(0.0, 0.55, size=soda_truth.shape).astype(np.float64)
    dual_s_e2 = rng.normal(0.0, 0.55, size=soda_truth.shape).astype(np.float64)
    dual_g_e1 = rng.normal(0.0, 0.55, size=godas_truth.shape).astype(np.float64)
    dual_g_e2 = rng.normal(0.0, 0.55, size=godas_truth.shape).astype(np.float64)
    var_sig = {"dual": 0.25, "calendar": 0.33, "static": 0.36, "full_only": 0.38,
               "cut_only": 0.42, "shrink": 0.44, "plain": 0.48}

    for v in sr.VARIANTS:
        sig = var_sig[v]
        for si, seed in enumerate(sr.SEEDS):
            rdir = runs_root / v / f"S{seed}"
            rdir.mkdir(parents=True, exist_ok=True)
            w_sha: Dict[str, str] = {}
            for wfn in sr.REQ_WEIGHTS:
                wp = rdir / wfn
                wp.write_bytes(f"routed-weight-{v}-{seed}-{wfn}".encode("utf-8"))
                w_sha[wfn] = _sha256_file(wp)

            ws = _make_weights(v, soda_truth.shape, rng)
            wg = _make_weights(v, godas_truth.shape, rng)
            if v == "plain":
                if constant_plain:
                    s_ocean = np.full_like(soda_truth, 0.25, dtype=np.float32)
                    g_ocean = np.full_like(godas_truth, 0.25, dtype=np.float32)
                else:
                    s_ocean = both_soda[seed].copy()
                    g_ocean = both_godas[seed].copy()
                    if seed == 43 and plain_drift_soda_s43:
                        s_ocean = (s_ocean + np.float32(plain_drift_soda_s43)).astype(np.float32)
                    if seed == 44 and plain_drift_godas_s44:
                        g_ocean = (g_ocean + np.float32(plain_drift_godas_s44)).astype(np.float32)
                s_pred = s_ocean.copy()
                g_pred = g_ocean.copy()
            elif v == "dual" and cancel_dual_seeds:
                s_target = soda_truth.astype(np.float64) + (dual_s_e1, dual_s_e2, -(dual_s_e1 + dual_s_e2))[si]
                g_target = godas_truth.astype(np.float64) + (dual_g_e1, dual_g_e2, -(dual_g_e1 + dual_g_e2))[si]
                s_ocean = ((s_target - ws[..., 1] * ref_s_xro - ws[..., 2] * ref_s_cut) / ws[..., 0]).astype(np.float32)
                g_ocean = ((g_target - wg[..., 1] * ref_g_xro - wg[..., 2] * ref_g_cut) / wg[..., 0]).astype(np.float32)
                s_pred = (ws[..., 0] * s_ocean + ws[..., 1] * ref_s_xro + ws[..., 2] * ref_s_cut).astype(np.float32)
                g_pred = (wg[..., 0] * g_ocean + wg[..., 1] * ref_g_xro + wg[..., 2] * ref_g_cut).astype(np.float32)
            else:
                s_ocean = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
                g_ocean = (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32)
                s_pred = (ws[..., 0] * s_ocean + ws[..., 1] * ref_s_xro + ws[..., 2] * ref_s_cut).astype(np.float32)
                g_pred = (wg[..., 0] * g_ocean + wg[..., 1] * ref_g_xro + wg[..., 2] * ref_g_cut).astype(np.float32)

            dev_p, god_p = rdir / "dev.npz", rdir / "godas.npz"
            np.savez(str(dev_p), truth=soda_truth, pred=s_pred, ocean=s_ocean, full=ref_s_xro, cut=ref_s_cut, weights=ws)
            np.savez(str(god_p), truth=godas_truth, pred=g_pred, ocean=g_ocean, full=ref_g_xro, cut=ref_g_cut, weights=wg)
            o_sha = {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(god_p)}
            rj = _make_routed_run_json(v, seed, w_sha, o_sha, both_source_sha[seed], code_sha)
            (rdir / "run.json").write_text(json.dumps(rj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "runs_root": runs_root, "horizon_root": horizon_root, "grid_path": grid_path,
        "ref_dir": ref_dir, "both_soda": both_soda, "both_godas": both_godas, "both_source_sha": both_source_sha,
    }


class TestStdlibOnlySurface(unittest.TestCase):
    def test_cli_defaults_and_contracts(self) -> None:
        args = sr.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/routed-v1"))
        self.assertEqual(args.horizon, Path("runs/horizon-v1"))
        self.assertEqual(args.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertEqual(args.reference, Path("runs/xro-alone-v1"))
        self.assertEqual(args.out, Path("runs/routed-scores-v1"))
        self.assertEqual(args.draws, 10000)
        self.assertEqual(args.seed, 20261225)
        self.assertEqual(args.chunk, 500)

        self.assertEqual(sr.VARIANTS, ("static", "calendar", "dual", "full_only", "cut_only", "shrink", "plain"))
        self.assertEqual(sr.SEEDS, (42, 43, 44))
        self.assertEqual(sr.MASKED_COLS["plain"], (1, 2, 3))
        self.assertEqual(sr.MASKED_COLS["shrink"], (1, 2))
        self.assertEqual(sr.MASKED_COLS["full_only"], (2,))
        self.assertEqual(sr.MASKED_COLS["cut_only"], (1,))
        for v in ("static", "calendar", "dual"):
            self.assertEqual(sr.MASKED_COLS[v], ())
        self.assertEqual(len(sr.GODAS_METHODS), 10)
        self.assertEqual(len(sr.SODA_METHODS), 8)
        self.assertEqual(len(sr.GODAS_PAIRS), 9)
        self.assertEqual(len(sr.SODA_PAIRS), 7)
        self.assertNotIn("contribution", " ".join(sr.WEIGHTS_HEADER).lower())

    def test_json_clean_and_csv_serialization_guards(self) -> None:
        sr.check_json_clean({"ok": list(range(22)), "tag": "dual:post"})
        with self.assertRaises(ValueError):
            sr.check_json_clean({"bad": "C:\\path\\file"})
        with self.assertRaises(ValueError):
            sr.check_json_clean({"bad": "runs/routed-v1"})
        with self.assertRaises(ValueError):
            sr.check_json_clean({"years": list(range(23))}, max_list=22)
        with self.assertRaises(ValueError):
            sr.check_json_clean({"nan": float("nan")})

        csv_txt = sr._serialize_csv(("a", "b", "c"), [["x", -0.0, float("nan")]], nan_cols=("c",))
        self.assertEqual(csv_txt, "a,b,c\nx,0.0,\n")
        with self.assertRaises(ValueError):
            sr._serialize_csv(("a", "b"), [["x", float("nan")]], nan_cols=())
        with self.assertRaises(ValueError):
            sr._serialize_csv(("a", "b"), [["x", True]])
        with self.assertRaises(ValueError):
            sr._serialize_csv(("a", "b"), [["dir/file", 1]])
        with self.assertRaises(ValueError):
            sr._serialize_csv(("a", "b"), [["only_one"]])

    def test_run_json_strict_contract_and_aliases_stdlib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            for fn in (*sr.REQ_WEIGHTS, *sr.REQ_OUTPUTS):
                (rdir / fn).write_bytes(f"dummy-{fn}".encode("utf-8"))
            w_sha = {fn: _sha256_file(rdir / fn) for fn in sr.REQ_WEIGHTS}
            o_sha = {fn: _sha256_file(rdir / fn) for fn in sr.REQ_OUTPUTS}
            src = {"pre.pt": hashlib.sha256(b"pre-weights").hexdigest(), "run.json": hashlib.sha256(b"src-rj").hexdigest()}
            code_sha = {"train_routed.py": hashlib.sha256(b"code").hexdigest()}

            # Alias keys (freeze_proof, weight_sha256, output_sha256, source_pre_sha256, elapsed, losses) still enforce all formal invariants.
            alias_info = {
                "schema_version": sr.SCHEMA_VERSION,
                "status": "completed",
                "variant": "dual",
                "seed": 42,
                "hyperparams": {
                    "ft_epochs": 10, "ocean_lr": 0.0005, "gate_lr": 0.005, "weight_decay": 0.0001,
                    "grad_clip": 1.0, "ft_batch_size": 20, "crossfit_folds": 10,
                    "splits": {k: list(v) for k, v in sr.EXP_SPLITS.items()}, "threads": 1, "deterministic": True,
                },
                "sha256": {"code": code_sha},
                "weight_sha256": w_sha,
                "output_sha256": o_sha,
                "source_pre_sha256": src["pre.pt"],
                "freeze_proof": {
                    "weights_saved_before_eval": True, "weights_unchanged_after_eval": True, "godas_opened": True,
                    "weights_saved_at_monotonic": 1.0, "dev_eval_started_at_monotonic": 1.5, "godas_opened_at_monotonic": 2.0,
                    "pre_eval_weight_sha256": w_sha, "post_eval_weight_sha256": w_sha,
                },
                "elapsed": {"total": 2.5},
                "losses": {"dev": [0.5] * 10, "post": [{"obs_mse": 0.3}] * 10},
            }
            self.assertEqual(sr.validate_routed_run_json(alias_info, "dual", 42, rdir, src), code_sha)

            # Top-level-only weights_saved_before_eval without proof dict is now rejected (B2).
            bad_no_proof = dict(alias_info)
            bad_no_proof.pop("freeze_proof")
            bad_no_proof["weights_saved_before_eval"] = True
            with self.assertRaises(ValueError):
                sr.validate_routed_run_json(bad_no_proof, "dual", 42, rdir, src)

            # Strict JSON rejects NaN literal on disk.
            bad_json = rdir / "nan.json"
            bad_json.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                sr._load_json_strict(bad_json)

            # Output safety stdlib checks.
            with self.assertRaises(ValueError):
                sr._ensure_safe_out(rdir / "results" / "out", rdir)
            existing = rdir / "exists"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                sr._ensure_safe_out(existing, rdir)
            stale = rdir / "fresh.partial"
            stale.mkdir()
            with self.assertRaises(FileExistsError):
                sr._ensure_safe_out(rdir / "fresh", rdir)


class TestMetricsAndCellAveraging(unittest.TestCase):
    def test_exact_metrics_and_cell_then_average_vs_pooled(self) -> None:
        np = _require_numpy()
        # Two cells with heteroscedastic variance and distinct biases/scales.
        t0 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)  # sd = sqrt(2)
        t1 = np.array([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=np.float64)  # sd = 2*sqrt(2)
        p0 = t0 + 1.0          # r=1, rmse=1, mae=1, bias=1, sd_ratio=1
        p1 = 0.5 * t1 - 2.0    # err = -0.5*t1 - 2 -> mse = 0.25*8 + 4 = 6, rmse=sqrt(6), sd_ratio=0.5
        truth = np.stack([t0, t1], axis=0)
        pred = np.stack([p0, p1], axis=0)
        m = sr.compute_metrics(pred, truth)

        np.testing.assert_allclose(m["r"], [1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(m["rmse"], [1.0, math.sqrt(6.0)], atol=1e-12)
        np.testing.assert_allclose(m["bias"], [1.0, -2.0], atol=1e-12)
        np.testing.assert_allclose(m["mae"], [1.0, float(np.abs(p1 - t1).mean())], atol=1e-12)
        np.testing.assert_allclose(m["sd_ratio"], [1.0, 0.5], atol=1e-12)

        # Cell-then-average RMSE != raw pooled RMSE.
        cell_avg_rmse = float(m["rmse"].mean())
        raw_pooled_rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
        self.assertAlmostEqual(cell_avg_rmse, 0.5 * (1.0 + math.sqrt(6.0)), places=12)
        self.assertAlmostEqual(raw_pooled_rmse, math.sqrt(3.5), places=12)
        self.assertNotAlmostEqual(cell_avg_rmse, raw_pooled_rmse, places=2)


class TestEndToEndBootstrapAndParity(unittest.TestCase):
    def test_end_to_end_outputs_weights_simultaneous_bootstrap_and_cli(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root)
            out_dir = root / "routed_scores"
            draws, seed, chunk = 60, 20261225, 23
            sr.run_scoring(
                camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"],
                out_dir, draws=draws, seed=seed, chunk=chunk, repo_root=root,
            )

            expected_files = {"bands.csv", "leads.csv", "member_bands.csv", "weights.csv", "paired.csv", "audit.json"}
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)

            exp_rows = {
                "bands.csv": 6 * 13 * (10 + 8),
                "leads.csv": 22 * (10 + 8),
                "member_bands.csv": 2 * 8 * 3 * 6,
                "weights.csv": 2 * 7 * 6 * 13,
                "paired.csv": 6 * (9 + 7),
            }
            exp_headers = {
                "bands.csv": sr.BANDS_HEADER, "leads.csv": sr.LEADS_HEADER,
                "member_bands.csv": sr.MEMBER_BANDS_HEADER, "weights.csv": sr.WEIGHTS_HEADER,
                "paired.csv": sr.PAIRED_HEADER,
            }
            for fn, cnt in exp_rows.items():
                text = (out_dir / fn).read_text(encoding="utf-8")
                self.assertIsNone(sr._PATHLIKE.search(text), fn)
                rows = _read_csv_dicts(out_dir / fn)
                self.assertEqual(len(rows), cnt, fn)
                self.assertEqual(tuple(rows[0].keys()), exp_headers[fn], fn)

            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            sr.check_json_clean(audit, max_list=22)
            self.assertEqual(audit["n_runs"], 21)
            self.assertEqual(audit["schema_version"], sr.SCHEMA_VERSION)
            self.assertTrue(audit["plain_parity"]["all_within_tol"])
            self.assertIn("NOT", audit["weights_note"])
            self.assertIn("train_routed.py", audit["code_sha256"])
            for fn, cnt in exp_rows.items():
                self.assertEqual(audit["csv_files"][fn]["rows"], cnt)

            # Verify CLI main([...]) entrypoint publishes cleanly into a new directory.
            cli_out = root / "cli_scores"
            cli_buf = io.StringIO()
            with redirect_stdout(cli_buf):
                rc = sr.main([
                    "--runs-root", str(camp["runs_root"]), "--horizon", str(camp["horizon_root"]),
                    "--grid", str(camp["grid_path"]), "--reference", str(camp["ref_dir"]),
                    "--out", str(cli_out), "--draws", "15", "--seed", str(seed), "--chunk", "7",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual({p.name for p in cli_out.iterdir()}, expected_files)
            self.assertIn("wrote 6 files", cli_buf.getvalue())

            # Verify weights.csv exact averages, sum == 1, and exact 0 on masked columns.
            g_loaded, s_loaded, _ = sr.load_all(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"])
            w_rows = _read_csv_dicts(out_dir / "weights.csv")
            w_idx = {(r["dataset"], r["band"], r["season"], r["variant"]): r for r in w_rows}
            for ds, loaded in (("godas", g_loaded), ("soda", s_loaded)):
                for v in sr.VARIANTS:
                    wa = loaded["weights"][v]
                    for bn, sl in (("2-6", slice(0, 5)), ("13-23", slice(11, 22))):
                        for season in ("ALL", "JFM", "DJF"):
                            row = w_idx[(ds, bn, season, v)]
                            got = [float(row[c]) for c in ("w_ocean", "w_full", "w_cut", "w_zero")]
                            exp = (wa[:, sl, :, :, :].mean(axis=(0, 1, 2, 3)) if season == "ALL"
                                   else wa[:, sl, sr.SEASONS_3.index(season), :, :].mean(axis=(0, 1, 2)))
                            np.testing.assert_allclose(got, exp, atol=1e-12, rtol=1e-12)
                            self.assertAlmostEqual(sum(got), 1.0, places=5)
                            for col in sr.MASKED_COLS[v]:
                                self.assertEqual(got[col], 0.0)

            # Independently verify chunked bootstrap & simultaneous 95% CI against explicit indexing.
            paired_rows = _read_csv_dicts(out_dir / "paired.csv")
            p_idx = {(r["dataset"], r["band"], r["a"], r["a_stage"], r["b"], r["b_stage"]): r for r in paired_rows}
            main_sl = dict(sr.BANDS)[sr.MAIN_BAND]
            for ds, n_yr, pairs, loaded in (
                ("godas", sr.N_GODAS_YEARS, sr.GODAS_PAIRS, g_loaded),
                ("soda", sr.N_SODA_YEARS, sr.SODA_PAIRS, s_loaded),
            ):
                idx = sr.block_indices(n_yr, 3, draws, seed)
                truth = loaded["truth"]
                pt_main = np.array([
                    float(sr.compute_metrics(loaded["ens"][(a, ast)][main_sl], truth[main_sl])["rmse"].mean()
                          - sr.compute_metrics(loaded["ens"][(b, bst)][main_sl], truth[main_sl])["rmse"].mean())
                    for a, ast, b, bst in pairs
                ], dtype=np.float64)
                bt_main = np.empty((draws, len(pairs)), dtype=np.float64)
                for bn, sl in sr.BANDS:
                    for j, (a, ast, b, bst) in enumerate(pairs):
                        pa, pb = loaded["ens"][(a, ast)][sl], loaded["ens"][(b, bst)][sl]
                        tsl = truth[sl]
                        ma, mb = sr.compute_metrics(pa, tsl), sr.compute_metrics(pb, tsl)
                        dr_ref = float(ma["r"].mean() - mb["r"].mean())
                        dm_ref = float(ma["rmse"].mean() - mb["rmse"].mean())
                        b_dr = np.empty(draws, dtype=np.float64)
                        b_dm = np.empty(draws, dtype=np.float64)
                        for d in range(draws):
                            sel = idx[d]
                            mad = sr.compute_metrics(pa[:, :, sel], tsl[:, :, sel])
                            mbd = sr.compute_metrics(pb[:, :, sel], tsl[:, :, sel])
                            b_dr[d] = float(mad["r"].mean() - mbd["r"].mean())
                            b_dm[d] = float(mad["rmse"].mean() - mbd["rmse"].mean())
                        if bn == sr.MAIN_BAND:
                            bt_main[:, j] = b_dm
                        rl_ref, rh_ref = (float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                        ml_ref, mh_ref = (float(x) for x in np.percentile(b_dm, [2.5, 97.5]))
                        row = p_idx[(ds, bn, a, ast, b, bst)]
                        self.assertAlmostEqual(float(row["delta_r"]), dr_ref, places=12)
                        self.assertAlmostEqual(float(row["r_low"]), rl_ref, places=12)
                        self.assertAlmostEqual(float(row["r_high"]), rh_ref, places=12)
                        self.assertAlmostEqual(float(row["delta_rmse"]), dm_ref, places=12)
                        self.assertAlmostEqual(float(row["rmse_low"]), ml_ref, places=12)
                        self.assertAlmostEqual(float(row["rmse_high"]), mh_ref, places=12)
                        if bn != sr.MAIN_BAND:
                            for col in ("sim_family_size", "sim_half_width", "sim_low", "sim_high"):
                                self.assertEqual(row[col], "")
                hw_ref = float(np.percentile(np.max(np.abs(bt_main - pt_main[None, :]), axis=1), 95.0))
                for j, (a, ast, b, bst) in enumerate(pairs):
                    row = p_idx[(ds, sr.MAIN_BAND, a, ast, b, bst)]
                    self.assertEqual(int(row["sim_family_size"]), len(pairs))
                    self.assertAlmostEqual(float(row["sim_half_width"]), hw_ref, places=12)
                    self.assertAlmostEqual(float(row["sim_low"]), float(pt_main[j]) - hw_ref, places=12)
                    self.assertAlmostEqual(float(row["sim_high"]), float(pt_main[j]) + hw_ref, places=12)

            # Output safety: existing out, stale .partial, results/ refusal, and .partial cleanup on error.
            with self.assertRaises(FileExistsError):
                sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], out_dir, draws=10, chunk=5, repo_root=root)
            stale = root / "fresh_out.partial"
            stale.mkdir()
            with self.assertRaises(FileExistsError):
                sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], root / "fresh_out", draws=10, chunk=5, repo_root=root)
            with self.assertRaises(ValueError):
                sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], root / "results" / "out", draws=10, chunk=5, repo_root=root)

            fail_out = root / "fail_cleanup"
            orig_check = sr.check_json_clean

            def _boom(*args: Any, **kwargs: Any) -> None:
                if args and isinstance(args[0], dict) and "csv_files" in args[0]:
                    raise RuntimeError("injected publish failure")
                orig_check(*args, **kwargs)

            sr.check_json_clean = _boom  # type: ignore[assignment]
            try:
                with self.assertRaises(RuntimeError):
                    sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], fail_out, draws=10, chunk=5, repo_root=root)
            finally:
                sr.check_json_clean = orig_check  # type: ignore[assignment]
            self.assertFalse(fail_out.exists())
            self.assertFalse(fail_out.with_name(fail_out.name + ".partial").exists())

    def test_seed_averaging_before_metrics(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, cancel_dual_seeds=True)
            out_dir = root / "scores_cancel"
            sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], out_dir, draws=20, chunk=10, repo_root=root)
            bands = _read_csv_dicts(out_dir / "bands.csv")
            mbands = _read_csv_dicts(out_dir / "member_bands.csv")
            for ds, st in (("godas", "post"), ("soda", "dev")):
                ens_row = [r for r in bands if r["dataset"] == ds and r["band"] == "13-23" and r["season"] == "ALL" and r["method"] == "dual" and r["stage"] == st]
                self.assertEqual(len(ens_row), 1)
                self.assertAlmostEqual(float(ens_row[0]["rmse"]), 0.0, places=4)
                seed_rmses = [float(r["rmse"]) for r in mbands if r["dataset"] == ds and r["band"] == "13-23" and r["method"] == "dual" and r["stage"] == st]
                self.assertEqual(len(seed_rmses), 3)
                self.assertGreater(sum(seed_rmses) / 3.0, 0.35)

    def test_plain_parity_within_tol_and_drift_reported_without_tampering(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp_ok = _build_synthetic_campaign(root, plain_drift_soda_s43=1.0e-5, plain_drift_godas_s44=1.0e-5)
            out_ok = root / "scores_ok"
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                sr.run_scoring(camp_ok["runs_root"], camp_ok["horizon_root"], camp_ok["grid_path"], camp_ok["ref_dir"], out_ok, draws=20, chunk=10, repo_root=root)
            self.assertNotIn("WARNING:", buf_ok.getvalue())
            audit_ok = json.loads((out_ok / "audit.json").read_text(encoding="utf-8"))
            self.assertTrue(audit_ok["plain_parity"]["all_within_tol"])
            self.assertGreater(audit_ok["plain_parity"]["soda"]["S43"]["max_abs_diff"], 5.0e-6)
            self.assertLessEqual(audit_ok["plain_parity"]["soda"]["S43"]["max_abs_diff"], sr.PLAIN_TOL)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            drift_s, drift_g = 6.0e-4, 8.0e-4
            camp = _build_synthetic_campaign(root, plain_drift_soda_s43=drift_s, plain_drift_godas_s44=drift_g)
            out_dir = root / "scores_drift"
            buf = io.StringIO()
            with redirect_stdout(buf):
                sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], out_dir, draws=20, chunk=10, repo_root=root)
            self.assertIn("WARNING: plain vs horizon/both exceeded", buf.getvalue())

            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            pp = audit["plain_parity"]
            self.assertFalse(pp["all_within_tol"])
            self.assertTrue(pp["soda"]["S42"]["within_tol"])
            self.assertFalse(pp["soda"]["S43"]["within_tol"])
            self.assertAlmostEqual(pp["soda"]["S43"]["max_abs_diff"], drift_s, places=5)
            self.assertFalse(pp["godas"]["S44"]["within_tol"])
            self.assertAlmostEqual(pp["godas"]["S44"]["max_abs_diff"], drift_g, places=5)

            with redirect_stdout(io.StringIO()):
                g_loaded, _, _ = sr.load_all(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"])
            bands = _read_csv_dicts(out_dir / "bands.csv")
            p_g_row = [r for r in bands if r["dataset"] == "godas" and r["band"] == "2-23" and r["season"] == "ALL" and r["method"] == "plain"][0]
            own_bias = float(sr.compute_metrics(g_loaded["ens"][("plain", "post")], g_loaded["truth"])["bias"].mean())
            both_ens = np.stack([camp["both_godas"][sd].astype(np.float64) for sd in sr.SEEDS], axis=0).mean(axis=0)
            both_bias = float(sr.compute_metrics(both_ens, g_loaded["truth"])["bias"].mean())
            self.assertAlmostEqual(float(p_g_row["bias"]), own_bias, places=12)
            self.assertGreater(abs(float(p_g_row["bias"]) - both_bias), 2.0e-4)

    def test_constant_forecast_blanks_r_preserves_rmse_and_boot_guard(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, constant_plain=True)
            out_dir = root / "scores_const"
            with redirect_stdout(io.StringIO()):
                sr.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], camp["ref_dir"], out_dir, draws=25, chunk=10, repo_root=root)

            bands = _read_csv_dicts(out_dir / "bands.csv")
            plain_b = [r for r in bands if r["method"] == "plain"]
            self.assertTrue(len(plain_b) > 0)
            for r in plain_b:
                self.assertEqual(r["r"], "")
                self.assertTrue(math.isfinite(float(r["rmse"])))
                self.assertAlmostEqual(float(r["sd_ratio"]), 0.0, places=12)

            paired = _read_csv_dicts(out_dir / "paired.csv")
            dp = [r for r in paired if r["b"] == "plain"]
            self.assertEqual(len(dp), 12)
            for r in dp:
                self.assertEqual(r["delta_r"], "")
                self.assertEqual(r["r_low"], "")
                self.assertEqual(r["r_high"], "")
                self.assertTrue(math.isfinite(float(r["delta_rmse"])))
                self.assertTrue(math.isfinite(float(r["rmse_low"])))
                self.assertTrue(math.isfinite(float(r["rmse_high"])))
            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["undefined_r_cells"]["godas"]["plain:post"], 264)
            self.assertEqual(audit["undefined_r_cells"]["soda"]["plain:dev"], 264)

        rng = np.random.RandomState(5)
        t = rng.normal(0.0, 1.0, size=(2, 12, 23))
        p = t + 0.1
        bad_idx = np.zeros((3, 23), dtype=np.intp)
        with self.assertRaises(ValueError):
            sr.boot_band_stats({"a": p}, t, bad_idx, (("b", slice(0, 2)),), chunk=3, need_r=True)


class TestCorruptionAndRejectionCases(unittest.TestCase):
    def test_all_corruption_cases_rejected(self) -> None:
        np = _require_numpy()
        cases = [
            "smoke_true", "status_running", "synthetic_true", "error_non_null", "wrong_schema_version",
            "failed_json", "missing_variant_dir", "extra_top_dir", "smoke_as_file", "missing_seed_dir", "extra_seed_dir",
            "ft_epochs_not_10", "losses_len_not_10", "wrong_splits", "wrong_crossfit_folds_dual",
            "wrong_crossfit_folds_plain", "wrong_gate_lr_plain", "deterministic_false", "wrong_threads",
            "reversed_monotonic_timestamps", "missing_freeze_proof", "stripped_proof_timestamp",
            "weights_unchanged_false", "partial_proof_weight_sha",
            "partial_weight_sha_map", "partial_output_sha_map", "missing_sha256_source",
            "tampered_weight_sha", "tampered_output_sha", "tampered_source_pre_sha", "tampered_source_run_json_sha",
            "empty_sha256_code", "inconsistent_sha256_code_across_runs",
            "nan_in_routed_npz", "bad_routed_keys", "negative_weight", "weight_sum_not_one",
            "masked_col_nonzero_plain_1", "masked_col_nonzero_plain_2", "masked_col_nonzero_plain_3",
            "masked_col_nonzero_shrink_1", "masked_col_nonzero_shrink_2",
            "masked_col_nonzero_full_only_2", "masked_col_nonzero_cut_only_1",
            "pred_recon_mismatch", "truth_ref_mismatch", "full_ref_mismatch", "cut_ref_mismatch",
            "grid_truth_mismatch", "horizon_truth_mismatch", "horizon_smoke_true",
            "horizon_tampered_output", "partial_horizon_output_sha", "missing_horizon_both_pre_pt",
            "zero_variance_truth", "bad_losses_empty", "bad_elapsed_negative",
        ]
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    camp = _build_synthetic_campaign(root)
                    runs_root, horizon_root = camp["runs_root"], camp["horizon_root"]
                    grid_path, ref_dir = camp["grid_path"], camp["ref_dir"]
                    rdir = runs_root / "dual" / "S42"
                    rj_path = rdir / "run.json"
                    info = json.loads(rj_path.read_text(encoding="utf-8"))

                    def _save_rj(path: Path = rj_path, payload: Dict[str, Any] = info) -> None:
                        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

                    def _resave_routed_npz(vdir: Path, fname: str, mutator: Any) -> None:
                        p = vdir / fname
                        with np.load(str(p), allow_pickle=False) as z:
                            arrs = {k: z[k].copy() for k in z.files}
                        mutator(arrs)
                        np.savez(str(p), **arrs)
                        vrj = vdir / "run.json"
                        vinfo = json.loads(vrj.read_text(encoding="utf-8"))
                        vinfo["sha256"]["outputs"][fname] = _sha256_file(p)
                        _save_rj(vrj, vinfo)

                    if case == "smoke_true":
                        info["smoke"] = True; _save_rj()
                    elif case == "status_running":
                        info["status"] = "running"; _save_rj()
                    elif case == "synthetic_true":
                        info["synthetic"] = True; _save_rj()
                    elif case == "error_non_null":
                        info["error"] = "oom"; _save_rj()
                    elif case == "wrong_schema_version":
                        info["schema_version"] = "routed_v0"; _save_rj()
                    elif case == "failed_json":
                        (rdir / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                    elif case == "missing_variant_dir":
                        shutil.rmtree(str(runs_root / "static"))
                    elif case == "extra_top_dir":
                        (runs_root / "unexpected").mkdir()
                    elif case == "smoke_as_file":
                        shutil.rmtree(str(runs_root / "smoke"))
                        (runs_root / "smoke").write_text("file", encoding="utf-8")
                    elif case == "missing_seed_dir":
                        shutil.rmtree(str(runs_root / "dual" / "S44"))
                    elif case == "extra_seed_dir":
                        (runs_root / "dual" / "S45").mkdir()
                    elif case == "ft_epochs_not_10":
                        info["hyperparams"]["ft_epochs"] = 1
                        info["epoch_losses"]["dev"] = info["epoch_losses"]["dev"][:1]
                        info["epoch_losses"]["post"] = info["epoch_losses"]["post"][:1]
                        _save_rj()
                    elif case == "losses_len_not_10":
                        info["epoch_losses"]["dev"] = info["epoch_losses"]["dev"][:9]; _save_rj()
                    elif case == "wrong_splits":
                        info["hyperparams"]["splits"]["godas_eval"] = [1, 36]; _save_rj()
                    elif case == "wrong_crossfit_folds_dual":
                        info["hyperparams"]["crossfit_folds"] = 5; _save_rj()
                    elif case == "wrong_crossfit_folds_plain":
                        prj = runs_root / "plain" / "S42" / "run.json"
                        pinfo = json.loads(prj.read_text(encoding="utf-8"))
                        pinfo["hyperparams"]["crossfit_folds"] = 10
                        _save_rj(prj, pinfo)
                    elif case == "wrong_gate_lr_plain":
                        prj = runs_root / "plain" / "S42" / "run.json"
                        pinfo = json.loads(prj.read_text(encoding="utf-8"))
                        pinfo["hyperparams"]["gate_lr"] = 0.005
                        _save_rj(prj, pinfo)
                    elif case == "deterministic_false":
                        info["hyperparams"]["deterministic"] = False; _save_rj()
                    elif case == "wrong_threads":
                        info["hyperparams"]["threads"] = 4; _save_rj()
                    elif case == "reversed_monotonic_timestamps":
                        info["save_before_eval_proof"]["godas_opened_at_monotonic"] = 99.0; _save_rj()
                    elif case == "missing_freeze_proof":
                        info.pop("save_before_eval_proof"); _save_rj()
                    elif case == "stripped_proof_timestamp":
                        info["save_before_eval_proof"].pop("dev_eval_started_at_monotonic"); _save_rj()
                    elif case == "weights_unchanged_false":
                        info["save_before_eval_proof"]["weights_unchanged_after_eval"] = False; _save_rj()
                    elif case == "partial_proof_weight_sha":
                        info["save_before_eval_proof"]["pre_eval_weight_sha256"].pop("post.pt"); _save_rj()
                    elif case == "partial_weight_sha_map":
                        info["sha256"]["weights"].pop("post.pt"); _save_rj()
                    elif case == "partial_output_sha_map":
                        info["sha256"]["outputs"].pop("godas.npz"); _save_rj()
                    elif case == "missing_sha256_source":
                        info["sha256"].pop("source"); _save_rj()
                    elif case == "tampered_weight_sha":
                        (rdir / "dev.pt").write_bytes(b"corrupted-weight")
                    elif case == "tampered_output_sha":
                        (rdir / "godas.npz").write_bytes(b"corrupted-output")
                    elif case == "tampered_source_pre_sha":
                        info["sha256"]["source"]["pre.pt"] = "0" * 64; _save_rj()
                    elif case == "tampered_source_run_json_sha":
                        info["sha256"]["source"]["run.json"] = "0" * 64; _save_rj()
                    elif case == "empty_sha256_code":
                        info["sha256"]["code"] = {}; _save_rj()
                    elif case == "inconsistent_sha256_code_across_runs":
                        info["sha256"]["code"]["train_routed.py"] = "a" * 64; _save_rj()
                    elif case == "nan_in_routed_npz":
                        _resave_routed_npz(rdir, "godas.npz", lambda a: a["pred"].__setitem__((0, 0, 0), np.nan))
                    elif case == "bad_routed_keys":
                        _resave_routed_npz(rdir, "dev.npz", lambda a: a.__setitem__("extra", a["pred"].copy()))
                    elif case == "negative_weight":
                        def _neg_w(a: Dict[str, Any]) -> None:
                            old_w0 = float(a["weights"][0, 0, 0, 0])
                            a["weights"][0, 0, 0, 0] = -0.1
                            a["weights"][0, 0, 0, 1] += old_w0 + 0.1
                            a["pred"] = (a["weights"][..., 0] * a["ocean"] + a["weights"][..., 1] * a["full"] + a["weights"][..., 2] * a["cut"]).astype(np.float32)
                        _resave_routed_npz(rdir, "godas.npz", _neg_w)
                    elif case == "weight_sum_not_one":
                        _resave_routed_npz(rdir, "dev.npz", lambda a: a["weights"].__setitem__((0, 0, 0, 3), a["weights"][0, 0, 0, 3] + 0.01))
                    elif case.startswith("masked_col_nonzero_"):
                        rest = case[len("masked_col_nonzero_"):]
                        vname, col_s = rest.rsplit("_", 1)
                        bad_col = int(col_s)
                        def _unmask(a: Dict[str, Any], bc: int = bad_col) -> None:
                            a["weights"][0, 0, 0, 0] -= 0.05
                            a["weights"][0, 0, 0, bc] = 0.05
                            a["pred"] = (a["weights"][..., 0] * a["ocean"] + a["weights"][..., 1] * a["full"] + a["weights"][..., 2] * a["cut"]).astype(np.float32)
                        _resave_routed_npz(runs_root / vname / "S42", "godas.npz", _unmask)
                    elif case == "pred_recon_mismatch":
                        _resave_routed_npz(rdir, "godas.npz", lambda a: a["pred"].__setitem__((0, 0, 0), a["pred"][0, 0, 0] + 0.01))
                    elif case == "truth_ref_mismatch":
                        _resave_routed_npz(rdir, "dev.npz", lambda a: a["truth"].__setitem__((0, 0, 0), a["truth"][0, 0, 0] + 0.01))
                    elif case == "full_ref_mismatch":
                        def _bad_full(a: Dict[str, Any]) -> None:
                            a["full"][0, 0, 0] += 0.01
                            a["pred"] = (a["weights"][..., 0] * a["ocean"] + a["weights"][..., 1] * a["full"] + a["weights"][..., 2] * a["cut"]).astype(np.float32)
                        _resave_routed_npz(rdir, "godas.npz", _bad_full)
                    elif case == "cut_ref_mismatch":
                        def _bad_cut(a: Dict[str, Any]) -> None:
                            a["cut"][0, 0, 0] += 0.01
                            a["pred"] = (a["weights"][..., 0] * a["ocean"] + a["weights"][..., 1] * a["full"] + a["weights"][..., 2] * a["cut"]).astype(np.float32)
                        _resave_routed_npz(rdir, "godas.npz", _bad_cut)
                    elif case == "grid_truth_mismatch":
                        with np.load(str(grid_path), allow_pickle=False) as z:
                            ga = {k: z[k].copy() for k in z.files}
                        ga["truth"][1, 0, 0] += 0.01
                        np.savez(str(grid_path), **ga)
                    elif case == "horizon_truth_mismatch":
                        hp = horizon_root / "xro" / "S42" / "godas.npz"
                        with np.load(str(hp), allow_pickle=False) as z:
                            ha = {k: z[k].copy() for k in z.files}
                        ha["truth"][0, 0, 0] += 0.01
                        np.savez(str(hp), **ha)
                        hrj = horizon_root / "xro" / "S42" / "run.json"
                        hinfo = json.loads(hrj.read_text(encoding="utf-8"))
                        hinfo["sha256"]["outputs"]["godas.npz"] = _sha256_file(hp)
                        _save_rj(hrj, hinfo)
                    elif case == "horizon_smoke_true":
                        hrj = horizon_root / "both" / "S42" / "run.json"
                        hinfo = json.loads(hrj.read_text(encoding="utf-8"))
                        hinfo["smoke"] = True
                        _save_rj(hrj, hinfo)
                    elif case == "horizon_tampered_output":
                        (horizon_root / "xro" / "S42" / "dev.npz").write_bytes(b"corrupted-horizon")
                    elif case == "partial_horizon_output_sha":
                        hrj = horizon_root / "xro" / "S42" / "run.json"
                        hinfo = json.loads(hrj.read_text(encoding="utf-8"))
                        hinfo["sha256"]["outputs"].pop("godas.npz")
                        _save_rj(hrj, hinfo)
                    elif case == "missing_horizon_both_pre_pt":
                        (horizon_root / "both" / "S42" / "pre.pt").unlink()
                    elif case == "zero_variance_truth":
                        rp = ref_dir / "dev.npz"
                        with np.load(str(rp), allow_pickle=False) as z:
                            ra = {k: z[k].copy() for k in z.files}
                        ra["truth"][0, 0, :] = 1.0
                        np.savez(str(rp), **ra)
                    elif case == "bad_losses_empty":
                        info["epoch_losses"]["dev"] = []; _save_rj()
                    elif case == "bad_elapsed_negative":
                        info["elapsed_seconds"]["dev"] = -1.0; _save_rj()

                    with self.assertRaises(ValueError, msg=f"case {case} was not rejected"):
                        sr.load_all(runs_root, horizon_root, grid_path, ref_dir)


if __name__ == "__main__":
    unittest.main()
