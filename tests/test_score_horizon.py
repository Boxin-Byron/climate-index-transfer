"""Unit tests for scripts/score_horizon.py (strictly synthetic inputs, Python 3.9)."""
import copy
import csv
import hashlib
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

import score_horizon as sh  # noqa: E402


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError:
        raise unittest.SkipTest("numpy not available")
    return np


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_run_json(
    variant: str,
    seed: int,
    params: int,
    code_sha: Dict[str, str],
    w_sha: Dict[str, str],
    o_sha: Dict[str, str],
) -> Dict[str, Any]:
    dm = variant if variant in sh.DISTILL_VARIANTS else None
    lams = {
        s: sh.expected_lambda_schedule(variant, s, sh.PRE_EPOCHS if s == "pre" else sh.FT_EPOCHS)
        for s in ("pre", "dev", "post")
    }
    el = {}
    for stage, n_ep in (("pre", sh.PRE_EPOCHS), ("dev", sh.FT_EPOCHS), ("post", sh.FT_EPOCHS)):
        el[stage] = [
            {
                "epoch": i + 1,
                "lambda": lams[stage][i],
                "loss": 0.5 - 0.01 * i,
                "obs_mse": 0.45 - 0.008 * i,
                "distill_mse": (0.2 if dm is not None else None),
            }
            for i in range(n_ep)
        ]
    return {
        "schema_version": sh.SCHEMA_VERSION,
        "status": "completed",
        "variant": variant,
        "seed": seed,
        "smoke": False,
        "distill_mode": dm,
        "parameters": params,
        "model_flags": dict(sh.VARIANT_FLAGS[variant]),
        "hyperparams": {
            "pre_epochs": sh.PRE_EPOCHS,
            "ft_epochs": sh.FT_EPOCHS,
            "pre_lr": 0.002,
            "ft_lr": 0.0005,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "pre_batch_size": 128,
            "ft_batch_size": 20,
            "lambda_schedule": lams,
            "splits": copy.deepcopy(sh.EXP_SPLITS),
            "threads": 1,
            "deterministic": True,
        },
        "samples": dict(
            sh.EXP_SAMPLES,
            **{k: (w if variant in sh.PHYSICS_VARIANTS else None) for k, w in sh.EXP_PHYS_SAMPLES.items()},
        ),
        "epoch_losses": el,
        "elapsed_seconds": {k: 1.5 for k in sh.ELAPSED_KEYS},
        "weights": dict(sh.EXP_WEIGHTS),
        "outputs": dict(sh.EXP_OUTPUTS),
        "sha256": {
            "code": dict(code_sha),
            "weights": dict(w_sha),
            "outputs": dict(o_sha),
        },
        "versions": {"python": "3.9.0", "numpy": "1.24.0"},
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 100.0,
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
    inject_outlier: bool = False,
    cancel_xro_seeds: bool = False,
    constant_blind_post: bool = False,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Build a valid 9x3 synthetic runs-root and matching grid.npz."""
    np = _require_numpy()
    rng = np.random.RandomState(12345)
    runs_root = root / "runs_horizon"
    runs_root.mkdir(parents=True, exist_ok=True)
    # Allowed optional ignored top-level dirs.
    (runs_root / "smoke").mkdir()
    (runs_root / "logs").mkdir()

    grid_truth_23 = rng.normal(0.0, 1.0, size=(23, 12, sh.N_GODAS_YEARS)).astype(np.float64)
    godas_truth = grid_truth_23[1:].astype(np.float32)  # float32 round-trip
    soda_truth = rng.normal(0.0, 1.0, size=(22, 12, sh.N_SODA_YEARS)).astype(np.float32)

    grid_path = root / "grid.npz"
    grid_arrays = {
        "truth": grid_truth_23,
        "pre": grid_truth_23 + rng.normal(0.0, 0.70, size=grid_truth_23.shape),
        "post": grid_truth_23 + rng.normal(0.0, 0.55, size=grid_truth_23.shape),
        "scratch": grid_truth_23 + rng.normal(0.0, 0.80, size=grid_truth_23.shape),
        "ham": grid_truth_23 + rng.normal(0.0, 0.50, size=grid_truth_23.shape),
        "persistence": grid_truth_23 + rng.normal(0.0, 0.90, size=grid_truth_23.shape),
    }
    np.savez(str(grid_path), **grid_arrays)

    code_sha = {fn: _sha256_bytes(fn.encode("utf-8")) for fn in sh.REQUIRED_CODE_FILES}
    noise_scale = {
        "blind": 0.65, "shared": 0.52, "local": 0.48, "state": 0.47,
        "both": 0.44, "shrink": 0.43, "ro": 0.42, "linear": 0.41, "xro": 0.30,
    }
    params_map = {v: 10000 + 100 * i for i, v in enumerate(sh.VARIANTS)}

    xro_g_e1 = rng.normal(0.0, 0.6, size=(22, 12, sh.N_GODAS_YEARS)).astype(np.float32)
    xro_g_e2 = rng.normal(0.0, 0.6, size=(22, 12, sh.N_GODAS_YEARS)).astype(np.float32)
    xro_s_e1 = rng.normal(0.0, 0.6, size=(22, 12, sh.N_SODA_YEARS)).astype(np.float32)
    xro_s_e2 = rng.normal(0.0, 0.6, size=(22, 12, sh.N_SODA_YEARS)).astype(np.float32)

    for v in sh.VARIANTS:
        sig = noise_scale[v]
        for si, seed in enumerate(sh.SEEDS):
            rdir = runs_root / v / f"S{seed}"
            rdir.mkdir(parents=True, exist_ok=True)
            w_sha: Dict[str, str] = {}
            for wname in sh.EXP_WEIGHTS.values():
                wp = rdir / wname
                wp.write_bytes(f"weights-{v}-{seed}-{wname}".encode("utf-8"))
                w_sha[wname] = _sha256_file(wp)

            g_pre = (godas_truth + rng.normal(0.0, sig + 0.15, size=godas_truth.shape)).astype(np.float32)
            s_pre = (soda_truth + rng.normal(0.0, sig + 0.15, size=soda_truth.shape)).astype(np.float32)
            if v == "xro" and cancel_xro_seeds:
                g_err = (xro_g_e1, xro_g_e2, -(xro_g_e1 + xro_g_e2))[si]
                s_err = (xro_s_e1, xro_s_e2, -(xro_s_e1 + xro_s_e2))[si]
                g_post = (godas_truth + g_err).astype(np.float32)
                s_dev = (soda_truth + s_err).astype(np.float32)
            elif v == "blind" and constant_blind_post:
                g_post = np.full_like(godas_truth, 0.25, dtype=np.float32)
                s_dev = np.full_like(soda_truth, 0.25, dtype=np.float32)
            else:
                g_post = (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32)
                s_dev = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
                if v == "xro" and inject_outlier:
                    # Inject huge error on GODAS year idx 10 (1994) and SODA year idx 5 (1955).
                    g_post[:, :, 10] += 8.0
                    s_dev[:, :, 5] += 8.0

            dev_p, godas_p = rdir / "dev.npz", rdir / "godas.npz"
            np.savez(str(dev_p), truth=soda_truth, pre=s_pre, dev=s_dev)
            np.savez(str(godas_p), truth=godas_truth, pre=g_pre, post=g_post)
            o_sha = {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(godas_p)}

            rj = _make_run_json(v, seed, params_map[v], code_sha, w_sha, o_sha)
            (rdir / "run.json").write_text(json.dumps(rj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return runs_root, grid_path, {"code_sha": code_sha, "godas_truth": godas_truth, "soda_truth": soda_truth}


def _read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestStdlibOnlySurface(unittest.TestCase):
    def test_lambda_schedule_and_json_clean(self) -> None:
        self.assertEqual(sh.expected_lambda_schedule("both", "pre", 24), [0.0] * 24)
        self.assertEqual(sh.expected_lambda_schedule("xro", "pre", 24), [0.5] * 24)
        self.assertEqual(
            sh.expected_lambda_schedule("xro", "dev", 10),
            [0.5, 0.375, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        sh.check_json_clean({"a": [1, 2, 3], "b": "xro:post"})
        with self.assertRaises(ValueError):
            sh.check_json_clean({"bad": "C:\\path\\file"})
        with self.assertRaises(ValueError):
            sh.check_json_clean({"bad": "a/b"})
        with self.assertRaises(ValueError):
            sh.check_json_clean({"years": list(range(23))}, max_list=22)
        with self.assertRaises(ValueError):
            sh._serialize_csv(("a", "b"), [["only_one"]])

    def test_cli_defaults(self) -> None:
        args = sh.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/horizon-v1"))
        self.assertEqual(args.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertEqual(args.out, Path("runs/horizon-scores-v1"))
        self.assertEqual(args.draws, 10000)
        self.assertEqual(args.seed, 20261225)
        self.assertEqual(args.chunk, 500)


class TestMetricsAndBootstrap(unittest.TestCase):
    def test_murphy_identity_and_zero_variance_guards(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(7)
        truth = rng.normal(0.5, 1.2, size=(5, 4, 34))
        pred = 0.7 * truth + 0.3 + rng.normal(0.0, 0.5, size=(5, 4, 34))
        m = sh.compute_metrics(pred, truth)
        lhs = m["murphy_bias"] + m["murphy_scale"] + m["murphy_unexplained"]
        np.testing.assert_allclose(lhs, m["rmse"] ** 2, atol=1e-12, rtol=1e-12)

        # Zero-variance forecast -> r, murphy_scale, murphy_unexplained are NaN; others finite.
        const_pred = np.full_like(truth, 0.42)
        mc = sh.compute_metrics(const_pred, truth)
        self.assertTrue(np.isnan(mc["r"]).all())
        self.assertTrue(np.isnan(mc["murphy_scale"]).all())
        self.assertTrue(np.isnan(mc["murphy_unexplained"]).all())
        for col in ("rmse", "bias", "mae", "sd_ratio", "obs_sd", "pred_sd", "murphy_bias"):
            self.assertTrue(np.isfinite(mc[col]).all(), col)
        np.testing.assert_allclose(mc["pred_sd"], 0.0, atol=1e-15)
        np.testing.assert_allclose(mc["sd_ratio"], 0.0, atol=1e-15)

        # Zero-variance truth -> hard ValueError.
        bad_truth = truth.copy()
        bad_truth[2, 1, :] = 1.5
        with self.assertRaises(ValueError):
            sh.compute_metrics(pred, bad_truth)

    def test_cell_then_average_vs_raw_pooling_and_plain_mean(self) -> None:
        np = _require_numpy()
        # 2 cells with identical unit-variance truth, constant errors +1 and +3.
        t0 = np.linspace(-1.0, 1.0, 20)
        truth = np.stack([t0, t0], axis=0)
        pred = np.stack([t0 + 1.0, t0 + 3.0], axis=0)
        m = sh.compute_metrics(pred, truth)
        cell_avg_rmse = float(m["rmse"].mean())
        raw_pooled_rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
        self.assertAlmostEqual(cell_avg_rmse, 2.0, places=12)
        self.assertAlmostEqual(raw_pooled_rmse, math.sqrt(5.0), places=12)
        self.assertNotAlmostEqual(cell_avg_rmse, raw_pooled_rmse, places=3)

        # Plain mean propagates NaN when one cell has constant prediction (never nanmean).
        pred_nan = np.stack([t0 + 1.0, np.zeros_like(t0)], axis=0)
        m_nan = sh.compute_metrics(pred_nan, truth)
        self.assertTrue(math.isnan(float(m_nan["r"].mean())))
        self.assertTrue(math.isfinite(float(m_nan["rmse"].mean())))

    def test_moment_matrix_bootstrap_exact_equivalence_and_guards(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(99)
        truth = rng.normal(0.2, 1.1, size=(6, 12, 34))
        pred_a = truth + rng.normal(0.0, 0.25, size=truth.shape)
        pred_b = truth + rng.normal(0.0, 0.85, size=truth.shape)
        pred_const = np.full_like(truth, 0.1)
        bands = (("b1", slice(0, 3)), ("b2", slice(3, 6)), ("all", slice(0, 6)))
        idx = sh.block_indices(34, 3, 55, 20261225)
        br, bm = sh.boot_band_stats(
            {"a": pred_a, "b": pred_b, "c": pred_const}, truth, idx, bands, chunk=17, need_r=True,
        )

        # Explicit indexing reference.
        for key, pred in (("a", pred_a), ("b", pred_b), ("c", pred_const)):
            for d in range(55):
                sel = idx[d]
                m_d = sh.compute_metrics(pred[:, :, sel], truth[:, :, sel])
                for bn, sl in bands:
                    exp_rmse = float(m_d["rmse"][sl, :].mean())
                    exp_r = float(m_d["r"][sl, :].mean())
                    self.assertAlmostEqual(float(bm[key][bn][d]), exp_rmse, places=12)
                    if math.isnan(exp_r):
                        self.assertTrue(math.isnan(float(br[key][bn][d])))
                    else:
                        self.assertAlmostEqual(float(br[key][bn][d]), exp_r, places=12)

        # Synchronized pairing & sign direction (a better than b -> delta_rmse < 0, delta_r > 0).
        self.assertTrue(np.all(bm["a"]["all"] - bm["b"]["all"] < 0.0))
        self.assertTrue(np.all(br["a"]["all"] - br["b"]["all"] > 0.0))
        # Identical methods -> exact 0.0 delta across every draw.
        _, bm_dup = sh.boot_band_stats({"a1": pred_a, "a2": pred_a}, truth, idx, bands, chunk=20, need_r=False)
        np.testing.assert_array_equal(bm_dup["a1"]["all"] - bm_dup["a2"]["all"], np.zeros(55))

        # Zero-variance truth in a resample raises ValueError.
        bad_idx = np.zeros((3, 34), dtype=np.intp)
        with self.assertRaises(ValueError):
            sh.boot_band_stats({"a": pred_a}, truth, bad_idx, bands, chunk=3, need_r=True)


class TestEndToEndAndValidation(unittest.TestCase):
    def test_ensemble_before_metrics_vs_seed_mean(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_root, grid_path, _ = _build_synthetic_campaign(root, cancel_xro_seeds=True)
            out_dir = root / "scores"
            sh.run_scoring(runs_root, grid_path, out_dir, draws=40, seed=20261225, chunk=15, repo_root=root)

            bands = _read_csv_dicts(out_dir / "bands.csv")
            xro_ens = [r for r in bands if r["dataset"] == "godas" and r["band"] == "13-23"
                       and r["season"] == "ALL" and r["method"] == "xro" and r["stage"] == "post"]
            self.assertEqual(len(xro_ens), 1)
            self.assertAlmostEqual(float(xro_ens[0]["rmse"]), 0.0, places=5)

            mbands = _read_csv_dicts(out_dir / "member_bands.csv")
            xro_seeds = [float(r["rmse"]) for r in mbands if r["dataset"] == "godas"
                         and r["band"] == "13-23" and r["variant"] == "xro" and r["stage"] == "post"]
            self.assertEqual(len(xro_seeds), 3)
            self.assertGreater(sum(xro_seeds) / 3.0, 0.4)

    def test_full_end_to_end_outputs_simultaneous_ci_loyo_and_guards(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_root, grid_path, _ = _build_synthetic_campaign(root, inject_outlier=True)
            out_dir = root / "scores"
            sh.run_scoring(runs_root, grid_path, out_dir, draws=60, seed=20261225, chunk=25, repo_root=root)

            expected_files = {
                "godas_cells.csv", "soda_cells.csv", "leads.csv", "bands.csv",
                "member_bands.csv", "member_leads.csv", "primary.csv", "paired.csv", "audit.json",
            }
            self.assertEqual(set(p.name for p in out_dir.iterdir()), expected_files)

            # Row counts & CSV size limit <= 1,850,000 bytes.
            exp_rows = {
                "godas_cells.csv": 22 * 12 * 22,
                "soda_cells.csv": 22 * 12 * 18,
                "leads.csv": 22 * (22 + 18),
                "bands.csv": 6 * 13 * (22 + 18),
                "member_bands.csv": 6 * 3 * 9 * 4,
                "member_leads.csv": 22 * 3 * 9 * 4,
                "primary.csv": 12,
                "paired.csv": 6 * (20 + 13),
            }
            for fn, cnt in exp_rows.items():
                p = out_dir / fn
                self.assertLessEqual(p.stat().st_size, sh.MAX_CSV_BYTES, fn)
                self.assertEqual(len(_read_csv_dicts(p)), cnt, fn)

            # Pre/post co-location in godas_cells & bands; pre/dev in soda_cells & bands.
            g_cells = _read_csv_dicts(out_dir / "godas_cells.csv")
            self.assertEqual({(r["method"], r["stage"]) for r in g_cells}, set(sh.GODAS_METHODS))
            s_cells = _read_csv_dicts(out_dir / "soda_cells.csv")
            self.assertEqual({(r["method"], r["stage"]) for r in s_cells}, set(sh.SODA_METHODS))

            # Paired coverage: exact 20 GODAS + 13 SODA across all 6 bands.
            paired = _read_csv_dicts(out_dir / "paired.csv")
            g_pairs = {(r["a"], r["a_stage"], r["b"], r["b_stage"]) for r in paired if r["dataset"] == "godas"}
            s_pairs = {(r["a"], r["a_stage"], r["b"], r["b_stage"]) for r in paired if r["dataset"] == "soda"}
            self.assertEqual(g_pairs, set(sh.GODAS_PAIRED))
            self.assertEqual(s_pairs, set(sh.SODA_PAIRED))

            # Primary checks: blocks 3/2/5, simultaneous 95% CI, LOYO outlier years, seed deltas.
            primary = _read_csv_dicts(out_dir / "primary.csv")
            for blk in (3, 2, 5):
                g_blk = [r for r in primary if r["dataset"] == "godas" and int(r["block_years"]) == blk]
                self.assertEqual(len(g_blk), 3)
                hws = [float(r["sim_half_width"]) for r in g_blk]
                self.assertAlmostEqual(hws[0], hws[1], places=12)
                self.assertAlmostEqual(hws[1], hws[2], places=12)
                for r in g_blk:
                    d0, hw = float(r["delta"]), float(r["sim_half_width"])
                    self.assertAlmostEqual(float(r["sim_low"]), d0 - hw, places=12)
                    self.assertAlmostEqual(float(r["sim_high"]), d0 + hw, places=12)
                    self.assertEqual(int(r["loyo_min_year"]), 1984 + 10)
                    self.assertLess(float(r["loyo_min"]), float(r["loyo_max"]))
                s_blk = [r for r in primary if r["dataset"] == "soda" and int(r["block_years"]) == blk]
                self.assertEqual(len(s_blk), 1)
                self.assertEqual(s_blk[0]["sim_half_width"], "")
                self.assertEqual(s_blk[0]["sim_low"], "")
                self.assertEqual(s_blk[0]["sim_high"], "")
                self.assertEqual(int(s_blk[0]["loyo_min_year"]), 1950 + 5)

            # Independently recompute simultaneous 95% CI for block=3 via explicit indexing.
            g_loaded, _, _ = sh.load_all(runs_root, grid_path)
            main_sl = dict(sh.BANDS)[sh.MAIN_BAND]
            idx3 = sh.block_indices(sh.N_GODAS_YEARS, 3, 60, 20261225)
            truth_main = g_loaded["truth"][main_sl]
            pt3_ref = np.array([
                float(sh.compute_metrics(g_loaded["ens"][(a, ast)][main_sl], truth_main)["rmse"].mean()
                      - sh.compute_metrics(g_loaded["ens"][(b, bst)][main_sl], truth_main)["rmse"].mean())
                for a, ast, b, bst in sh.PRIMARY_GODAS_PAIRS
            ], dtype=np.float64)
            bt3_ref = np.empty((60, 3), dtype=np.float64)
            for d in range(60):
                sel = idx3[d]
                t_sel = truth_main[:, :, sel]
                for j, (a, ast, b, bst) in enumerate(sh.PRIMARY_GODAS_PAIRS):
                    ra = float(sh.compute_metrics(g_loaded["ens"][(a, ast)][main_sl][:, :, sel], t_sel)["rmse"].mean())
                    rb = float(sh.compute_metrics(g_loaded["ens"][(b, bst)][main_sl][:, :, sel], t_sel)["rmse"].mean())
                    bt3_ref[d, j] = ra - rb
            hw_ref = float(np.percentile(np.max(np.abs(bt3_ref - pt3_ref[None, :]), axis=1), 95.0))
            g_blk3 = [r for r in primary if r["dataset"] == "godas" and int(r["block_years"]) == 3]
            for j, r in enumerate(g_blk3):
                self.assertAlmostEqual(float(r["delta"]), float(pt3_ref[j]), places=12)
                self.assertAlmostEqual(float(r["sim_half_width"]), hw_ref, places=12)
                self.assertAlmostEqual(float(r["sim_low"]), float(pt3_ref[j]) - hw_ref, places=12)
                self.assertAlmostEqual(float(r["sim_high"]), float(pt3_ref[j]) + hw_ref, places=12)

            # Bit-for-bit agreement between primary(block=3) and paired(13-23).
            p3_map = {(r["dataset"], r["a"], r["a_stage"], r["b"], r["b_stage"]): r
                      for r in primary if int(r["block_years"]) == 3}
            for r in paired:
                key = (r["dataset"], r["a"], r["a_stage"], r["b"], r["b_stage"])
                if r["band"] == "13-23" and key in p3_map:
                    pr = p3_map[key]
                    self.assertEqual(r["delta_rmse"], pr["delta"])
                    self.assertEqual(r["rmse_low"], pr["ci_low"])
                    self.assertEqual(r["rmse_high"], pr["ci_high"])
                    self.assertEqual(r["loyo_rmse_min"], pr["loyo_min"])
                    self.assertEqual(r["loyo_rmse_max"], pr["loyo_max"])

            # Per-seed deltas in primary.csv match member_bands.csv and bands.csv.
            mbands = _read_csv_dicts(out_dir / "member_bands.csv")
            bands_csv = _read_csv_dicts(out_dir / "bands.csv")
            mb_idx = {(r["dataset"], r["band"], r["variant"], r["stage"], int(r["seed"])): float(r["rmse"]) for r in mbands}
            eb_idx = {(r["dataset"], r["band"], r["season"], r["method"], r["stage"]): float(r["rmse"]) for r in bands_csv}
            for r in primary:
                if int(r["block_years"]) != 3:
                    continue
                ds, a, ast, b, bst = r["dataset"], r["a"], r["a_stage"], r["b"], r["b_stage"]
                for sd in sh.SEEDS:
                    ra = mb_idx[(ds, "13-23", a, ast, sd)]
                    rb = mb_idx.get((ds, "13-23", b, bst, sd), eb_idx[(ds, "13-23", "ALL", b, bst)])
                    self.assertAlmostEqual(float(r[f"seed{sd}_delta"]), ra - rb, places=12)

            # Verify audit.json cleanliness & metadata.
            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            sh.check_json_clean(audit, max_list=22)
            self.assertEqual(audit["n_runs"], 27)
            for fn, cnt in exp_rows.items():
                self.assertEqual(audit["csv_files"][fn]["rows"], cnt)

            # Output safety: reject existing out, stale .partial, under results/, and clean up .partial on failure.
            with self.assertRaises(FileExistsError):
                sh.run_scoring(runs_root, grid_path, out_dir, draws=20, chunk=10, repo_root=root)
            stale = root / "fresh.partial"
            stale.mkdir()
            with self.assertRaises(FileExistsError):
                sh.run_scoring(runs_root, grid_path, root / "fresh", draws=20, chunk=10, repo_root=root)
            with self.assertRaises(ValueError):
                sh.run_scoring(runs_root, grid_path, root / "results" / "out", draws=20, chunk=10, repo_root=root)
            fail_out = root / "fail_cleanup"
            with self.assertRaises(ValueError):
                sh.run_scoring(runs_root, grid_path, fail_out, draws=10, chunk=5, repo_root=root, max_csv_bytes=50)
            self.assertFalse(fail_out.exists())
            self.assertFalse(fail_out.with_name(fail_out.name + ".partial").exists())

    def test_constant_forecast_blanks_r_and_auto_split_guard(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_root, grid_path, _ = _build_synthetic_campaign(root, constant_blind_post=True)
            out_dir = root / "scores_const"
            sh.run_scoring(runs_root, grid_path, out_dir, draws=30, chunk=15, repo_root=root)
            paired = _read_csv_dicts(out_dir / "paired.csv")
            sb = [r for r in paired if r["a"] == "shared" and r["b"] == "blind"]
            self.assertEqual(len(sb), 12)  # 6 GODAS + 6 SODA
            for r in sb:
                self.assertEqual(r["delta_r"], "")
                self.assertEqual(r["r_low"], "")
                self.assertEqual(r["r_high"], "")
                self.assertNotEqual(r["delta_rmse"], "")
            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["undefined_r_cells"]["godas"]["blind:post"], 264)
            self.assertEqual(audit["undefined_r_cells"]["soda"]["blind:dev"], 264)

            # Test CSV write-time size guard auto-splitting.
            split_dir = root / "split_test"
            split_dir.mkdir()
            rows = [["godas", 2, m, "JFM", "xro", "post", 34] + [0.5] * 10 for m in range(1, 13)]
            meta = sh._write_csv_guarded(split_dir, "tiny.csv", sh.CELLS_HEADER, rows, sh.NAN_METRIC_COLS, max_bytes=450)
            self.assertGreater(len(meta), 1)
            total_rows = 0
            for pname, info in meta.items():
                self.assertLessEqual(info["bytes"], 450)
                total_rows += len(_read_csv_dicts(split_dir / pname))
            self.assertEqual(total_rows, 12)

    def test_corruption_and_rejection_cases(self) -> None:
        np = _require_numpy()
        cases = [
            "smoke_true", "status_running", "failed_json", "missing_run_json",
            "missing_variant_dir", "extra_top_dir", "smoke_as_file", "missing_seed_dir",
            "extra_seed_dir", "wrong_model_flags", "int_model_flag", "wrong_distill_mode",
            "param_mismatch", "wrong_splits", "wrong_lambda_schedule", "wrong_samples",
            "phys_months_non_null_on_non_physics", "phys_months_null_on_physics",
            "distill_mse_null_on_distill", "distill_mse_non_null_on_plain",
            "bad_timing_order", "tampered_weight", "tampered_output", "bad_npz_shape",
            "bad_npz_keys", "nan_in_npz", "soda_truth_mismatch", "godas_truth_mismatch",
            "grid_truth_mismatch", "code_sha_mismatch",
        ]
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    runs_root, grid_path, _ = _build_synthetic_campaign(root)
                    rdir = runs_root / "xro" / "S42"
                    rj_path = rdir / "run.json"
                    info = json.loads(rj_path.read_text(encoding="utf-8"))

                    def _save_rj() -> None:
                        rj_path.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

                    def _resave_npz(path: Path, arrays: Dict[str, Any], update_sha: bool = True) -> None:
                        np.savez(str(path), **arrays)
                        if update_sha:
                            info["sha256"]["outputs"][path.name] = _sha256_file(path)
                            _save_rj()

                    if case == "smoke_true":
                        info["smoke"] = True; _save_rj()
                    elif case == "status_running":
                        info["status"] = "running"; _save_rj()
                    elif case == "failed_json":
                        (rdir / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                    elif case == "missing_run_json":
                        rj_path.unlink()
                    elif case == "missing_variant_dir":
                        shutil.rmtree(str(runs_root / "blind"))
                    elif case == "extra_top_dir":
                        (runs_root / "unexpected").mkdir()
                    elif case == "smoke_as_file":
                        shutil.rmtree(str(runs_root / "smoke"))
                        (runs_root / "smoke").write_text("not a dir", encoding="utf-8")
                    elif case == "missing_seed_dir":
                        shutil.rmtree(str(runs_root / "xro" / "S44"))
                    elif case == "extra_seed_dir":
                        (runs_root / "xro" / "S45").mkdir()
                    elif case == "wrong_model_flags":
                        info["model_flags"]["local"] = False; _save_rj()
                    elif case == "int_model_flag":
                        info["model_flags"]["local"] = 1; _save_rj()
                    elif case == "wrong_distill_mode":
                        info["distill_mode"] = None; _save_rj()
                    elif case == "param_mismatch":
                        info["parameters"] = int(info["parameters"]) + 1; _save_rj()
                    elif case == "wrong_splits":
                        info["hyperparams"]["splits"]["godas_eval"] = [1, 36]; _save_rj()
                    elif case == "wrong_lambda_schedule":
                        info["hyperparams"]["lambda_schedule"]["dev"][0] = 0.25; _save_rj()
                    elif case == "wrong_samples":
                        info["samples"]["godas_issues"] = 430; _save_rj()
                    elif case == "phys_months_non_null_on_non_physics":
                        sh_rj = runs_root / "shrink" / "S42" / "run.json"
                        sh_info = json.loads(sh_rj.read_text(encoding="utf-8"))
                        sh_info["samples"]["cmip_phys_months"] = 1716
                        sh_rj.write_text(json.dumps(sh_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    elif case == "phys_months_null_on_physics":
                        info["samples"]["cmip_phys_months"] = None; _save_rj()
                    elif case == "distill_mse_null_on_distill":
                        info["epoch_losses"]["pre"][0]["distill_mse"] = None; _save_rj()
                    elif case == "distill_mse_non_null_on_plain":
                        b_rj = runs_root / "both" / "S42" / "run.json"
                        b_info = json.loads(b_rj.read_text(encoding="utf-8"))
                        b_info["epoch_losses"]["pre"][0]["distill_mse"] = 0.1
                        b_rj.write_text(json.dumps(b_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    elif case == "bad_timing_order":
                        info["save_before_eval_proof"]["godas_opened_at_monotonic"] = 99.0; _save_rj()
                    elif case == "tampered_weight":
                        (rdir / "pre.pt").write_bytes(b"corrupted-weight-bytes")
                    elif case == "tampered_output":
                        (rdir / "godas.npz").write_bytes(b"corrupted-npz-bytes")
                    elif case == "bad_npz_shape":
                        with np.load(str(rdir / "godas.npz"), allow_pickle=False) as z:
                            arrs = {k: z[k][:, :, :33] for k in z.files}
                        _resave_npz(rdir / "godas.npz", arrs)
                    elif case == "bad_npz_keys":
                        with np.load(str(rdir / "dev.npz"), allow_pickle=False) as z:
                            arrs = {k: z[k].copy() for k in z.files}
                        arrs["extra"] = arrs["dev"].copy()
                        _resave_npz(rdir / "dev.npz", arrs)
                    elif case == "nan_in_npz":
                        with np.load(str(rdir / "godas.npz"), allow_pickle=False) as z:
                            arrs = {k: z[k].copy() for k in z.files}
                        arrs["post"][0, 0, 0] = np.nan
                        _resave_npz(rdir / "godas.npz", arrs)
                    elif case == "soda_truth_mismatch":
                        with np.load(str(rdir / "dev.npz"), allow_pickle=False) as z:
                            arrs = {k: z[k].copy() for k in z.files}
                        arrs["truth"][0, 0, 0] += 0.01
                        _resave_npz(rdir / "dev.npz", arrs)
                    elif case == "godas_truth_mismatch":
                        r43 = runs_root / "xro" / "S43"
                        info43 = json.loads((r43 / "run.json").read_text(encoding="utf-8"))
                        with np.load(str(r43 / "godas.npz"), allow_pickle=False) as z:
                            arrs = {k: z[k].copy() for k in z.files}
                        arrs["truth"][0, 0, 0] += 0.01
                        np.savez(str(r43 / "godas.npz"), **arrs)
                        info43["sha256"]["outputs"]["godas.npz"] = _sha256_file(r43 / "godas.npz")
                        (r43 / "run.json").write_text(json.dumps(info43, indent=2) + "\n", encoding="utf-8")
                    elif case == "grid_truth_mismatch":
                        with np.load(str(grid_path), allow_pickle=False) as z:
                            arrs = {k: z[k].copy() for k in z.files}
                        arrs["truth"][1, 0, 0] += 0.01
                        np.savez(str(grid_path), **arrs)
                    elif case == "code_sha_mismatch":
                        info["sha256"]["code"]["horizon.py"] = "0" * 64; _save_rj()

                    with self.assertRaises(ValueError, msg=f"case {case} was not rejected"):
                        sh.load_all(runs_root, grid_path)


if __name__ == "__main__":
    unittest.main()
