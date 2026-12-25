"""Unit tests for scripts/score_matched_steps.py (purely synthetic inputs, Python 3.9)."""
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
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import score_anchored as sa  # noqa: E402
import score_horizon as sh  # noqa: E402
import score_matched_steps as sm  # noqa: E402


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


def _make_horizon_run_json(
    variant: str, seed: int, n_params: int,
    w_sha: Dict[str, str], o_sha: Dict[str, str], code_sha: Dict[str, str],
) -> Dict[str, Any]:
    is_dist = variant in sh.DISTILL_VARIANTS
    ls = {st: sh.expected_lambda_schedule(variant, st, sh.PRE_EPOCHS if st == "pre" else sh.FT_EPOCHS)
          for st in ("pre", "dev", "post")}
    el = {
        st: [{"loss": 0.45 - 0.005 * i, "obs_mse": 0.40 - 0.004 * i,
              "distill_mse": (0.10 - 0.002 * i) if is_dist else None}
             for i in range(n_ep)]
        for st, n_ep in (("pre", sh.PRE_EPOCHS), ("dev", sh.FT_EPOCHS), ("post", sh.FT_EPOCHS))
    }
    return {
        "schema_version": sh.SCHEMA_VERSION,
        "status": "completed",
        "smoke": False,
        "variant": variant,
        "seed": seed,
        "model_flags": dict(sh.VARIANT_FLAGS[variant]),
        "distill_mode": variant if is_dist else None,
        "parameters": n_params,
        "hyperparams": {
            **sh.EXP_HYPER_INTS,
            **sh.EXP_HYPER_FLOATS,
            "deterministic": True,
            "lambda_schedule": ls,
            "splits": {k: list(v) for k, v in sh.EXP_SPLITS.items()},
        },
        "samples": {
            **sh.EXP_SAMPLES,
            **{k: (w if variant in sh.PHYSICS_VARIANTS else None) for k, w in sh.EXP_PHYS_SAMPLES.items()},
        },
        "epoch_losses": el,
        "elapsed_seconds": {k: 1.0 for k in sh.ELAPSED_KEYS},
        "weights": dict(sh.EXP_WEIGHTS),
        "outputs": dict(sh.EXP_OUTPUTS),
        "sha256": {"code": dict(code_sha), "weights": dict(w_sha), "outputs": dict(o_sha)},
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 10.0,
            "dev_eval_started_at_monotonic": 11.0,
            "godas_opened": True,
            "godas_opened_at_monotonic": 12.0,
            "pre_eval_weight_sha256": dict(w_sha),
            "post_eval_weight_sha256": dict(w_sha),
            "weights_unchanged_after_eval": True,
        },
    }


def _make_anchored_run_json(
    mode: str, seed: int, base_total: int,
    w_sha: Dict[str, str], o_sha: Dict[str, str], source_sha: Dict[str, str], code_sha: Dict[str, str],
) -> Dict[str, Any]:
    is_labels = mode == "labels"
    want_ls = list(sa.EXP_LAMBDA_LABELS if is_labels else sa.EXP_LAMBDA_PHYS)
    if mode in ("full", "labels"):
        params = {"total": base_total, "trainable": base_total, "frozen": 0}
    elif mode == "readout":
        params = {"total": base_total, "trainable": 65, "frozen": base_total - 65}
    else:
        params = {"total": base_total + 529, "trainable": 529, "frozen": base_total}
    losses = {
        st: [{"epoch": i + 1, "lambda": want_ls[i], "loss": 0.44 - 0.01 * i, "obs_mse": 0.41 - 0.01 * i,
              "distill_mse": None if is_labels else 0.11 - 0.004 * i} for i in range(sa.FT_EPOCHS)]
        for st in ("dev", "post")
    }
    return {
        "schema_version": sa.SCHEMA_VERSION,
        "status": "completed",
        "mode": mode,
        "seed": seed,
        "source_xro": {"variant": "xro", "seed": seed, "run_json_sha256": source_sha["run.json"], "pre_pt_sha256": source_sha["pre.pt"]},
        "parameters": params,
        "steps": {
            "dev": {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
            "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620},
        },
        "samples": {"dev_issues": 909, "dev_valid_targets": 19536, "soda_dev_phys_months": None if is_labels else 912,
                    "post_issues": 1221, "post_valid_targets": 26400, "soda_post_phys_months": None if is_labels else 1224},
        "hyperparams": {
            "ft_epochs": sa.FT_EPOCHS, "ft_lr": sa.FT_LR, "weight_decay": sa.WEIGHT_DECAY, "grad_clip": sa.GRAD_CLIP,
            "ft_batch_size": sa.FT_BATCH_SIZE, "early_steps": {"dev": 40, "post": 50}, "order_seed": seed + 1,
            "adapter_init_seed": seed + 20 if mode == "adapter" else None,
            "lambda_schedule": {"dev": list(want_ls), "post": list(want_ls)},
            "splits": {k: list(v) for k, v in sa.EXP_SPLITS.items()}, "threads": 1, "deterministic": True,
        },
        "elapsed_seconds": {"dev": 1.0, "post": 1.2, "dev_eval": 0.2, "godas_eval": 0.2, "total": 2.6},
        "epoch_losses": losses,
        "weights": {"dev_early": "dev_early.pt", "dev_final": "dev_final.pt", "post_early": "post_early.pt", "post_final": "post_final.pt"},
        "outputs": {"dev": "dev.npz", "godas": "godas.npz"},
        "output_keys": {
            "dev.npz": list(sa.DEV_KEYS_FULL if mode == "full" else sa.DEV_KEYS_OTHER),
            "godas.npz": list(sa.GODAS_KEYS_FULL if mode == "full" else sa.GODAS_KEYS_OTHER),
        },
        "sha256": {"code": dict(code_sha), "source": dict(source_sha), "weights": dict(w_sha), "outputs": dict(o_sha)},
        "save_before_eval_proof": {
            "weights_saved_before_eval": True, "weights_saved_at_monotonic": 50.0,
            "dev_eval_started_at_monotonic": 51.0, "godas_opened": True, "godas_opened_at_monotonic": 52.0,
            "pre_eval_weight_sha256": dict(w_sha), "post_eval_weight_sha256": dict(w_sha), "weights_unchanged_after_eval": True,
        },
    }


def _make_matched_run_json(
    variant: str, seed: int, n_params: int,
    w_sha: Dict[str, str], o_sha: Dict[str, str], source_sha: Dict[str, str], code_sha: Dict[str, str],
) -> Dict[str, Any]:
    zeros = [0.0] * sa.FT_EPOCHS
    losses = {
        st: [{"epoch": i + 1, "lambda": 0.0, "loss": 0.46 - 0.01 * i, "obs_mse": 0.46 - 0.01 * i, "distill_mse": None}
             for i in range(sa.FT_EPOCHS)]
        for st in ("dev", "post")
    }
    return {
        "schema_version": sm.SCHEMA_VERSION,
        "status": "completed",
        "variant": variant,
        "seed": seed,
        "model_flags": dict(sh.VARIANT_FLAGS[variant]),
        "parameters": n_params,
        "steps": {"dev": [40, 460], "post": [50, 620]},
        "step_details": {
            "dev": {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
            "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620},
        },
        "source": dict(source_sha),
        "hyperparams": {
            "ft_epochs": sa.FT_EPOCHS, "ft_lr": sa.FT_LR, "weight_decay": sa.WEIGHT_DECAY,
            "grad_clip": sa.GRAD_CLIP, "ft_batch_size": sa.FT_BATCH_SIZE,
            "early_steps": {"dev": 40, "post": 50}, "order_seed": seed + 1,
            "lambda_schedule": {"dev": list(zeros), "post": list(zeros)},
            "splits": {k: list(v) for k, v in sa.EXP_SPLITS.items()}, "threads": 1, "deterministic": True,
        },
        "elapsed_seconds": {"dev": 1.1, "post": 1.3, "dev_eval": 0.2, "godas_eval": 0.2, "total": 2.8},
        "epoch_losses": losses,
        "weights": {"dev_early": "dev_early.pt", "dev_final": "dev_final.pt", "post_early": "post_early.pt", "post_final": "post_final.pt"},
        "outputs": {"dev": "dev.npz", "godas": "godas.npz"},
        "output_keys": {"dev.npz": list(sm.NPZ_KEYS), "godas.npz": list(sm.NPZ_KEYS)},
        "sha256": {"code": dict(code_sha), "weights": dict(w_sha), "outputs": dict(o_sha)},
        "weights_saved_before_eval": True,
        "save_before_eval_proof": {
            "weights_saved_before_eval": True, "weights_saved_at_monotonic": 100.0,
            "dev_eval_started_at_monotonic": 101.0, "godas_opened": True, "godas_opened_at_monotonic": 102.0,
            "pre_eval_weight_sha256": dict(w_sha), "post_eval_weight_sha256": dict(w_sha), "weights_unchanged_after_eval": True,
        },
    }


def _build_synthetic_campaign(
    root: Path,
    cancel_both_seeds: bool = False,
    constant_shrink: bool = False,
    xro_drift_soda_early: float = 0.0,
    xro_drift_soda_final: float = 0.0,
    xro_drift_godas_early: float = 0.0,
    xro_drift_godas_final: float = 0.0,
) -> Dict[str, Any]:
    """Build complete synthetic matched-v1, horizon-v1, anchored-v1, and grid.npz."""
    np = _require_numpy()
    rng = np.random.RandomState(20261225)
    matched_root, horizon_root, anchored_root = root / "matched_v1", root / "horizon_v1", root / "anchored_v1"
    grid_path = root / "grid.npz"
    for d in (matched_root, horizon_root, anchored_root):
        d.mkdir(parents=True, exist_ok=True)
        (d / "smoke").mkdir()
        (d / "logs").mkdir()

    grid_truth_23 = rng.normal(0.0, 1.0, size=(23, 12, sh.N_GODAS_YEARS)).astype(np.float64)
    godas_truth = grid_truth_23[1:].astype(np.float32)
    soda_truth = rng.normal(0.0, 1.0, size=(22, 12, sh.N_SODA_YEARS)).astype(np.float32)
    np.savez(
        str(grid_path),
        truth=grid_truth_23,
        pre=grid_truth_23 + rng.normal(0.0, 0.72, size=grid_truth_23.shape),
        post=grid_truth_23 + rng.normal(0.0, 0.56, size=grid_truth_23.shape),
        ham=grid_truth_23 + rng.normal(0.0, 0.51, size=grid_truth_23.shape),
        persistence=grid_truth_23 + rng.normal(0.0, 0.90, size=grid_truth_23.shape),
    )

    h_code_sha = {fn: hashlib.sha256(f"horizon-{fn}".encode("utf-8")).hexdigest() for fn in sh.REQUIRED_CODE_FILES}
    a_code_sha = {"train_anchored.py": hashlib.sha256(b"train_anchored.py").hexdigest()}
    m_code_sha = {"train_matched_steps.py": hashlib.sha256(b"train_matched_steps.py").hexdigest()}
    params_by_var = {v: 12000 + (0 if v == "xro" else 100 * (i + 1)) for i, v in enumerate(sm.VARIANTS)}

    xro_s_pre, xro_s_dev, xro_g_pre, xro_g_post = {}, {}, {}, {}
    h_source_sha: Dict[Any, Dict[str, str]] = {}
    for vi, v in enumerate(sm.VARIANTS):
        sig = 0.55 - 0.02 * vi
        for seed in sm.SEEDS:
            hdir = horizon_root / v / f"S{seed}"
            hdir.mkdir(parents=True, exist_ok=True)
            hw_sha: Dict[str, str] = {}
            for wfn in sh.EXP_WEIGHTS.values():
                wp = hdir / wfn
                wp.write_bytes(f"h-weight-{v}-{seed}-{wfn}".encode("utf-8"))
                hw_sha[wfn] = _sha256_file(wp)
            s_pre = (soda_truth + rng.normal(0.0, sig + 0.12, size=soda_truth.shape)).astype(np.float32)
            s_dev = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
            g_pre = (godas_truth + rng.normal(0.0, sig + 0.12, size=godas_truth.shape)).astype(np.float32)
            g_post = (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32)
            dev_p, god_p = hdir / "dev.npz", hdir / "godas.npz"
            np.savez(str(dev_p), truth=soda_truth, pre=s_pre, dev=s_dev)
            np.savez(str(god_p), truth=godas_truth, pre=g_pre, post=g_post)
            ho_sha = {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(god_p)}
            rj_p = hdir / "run.json"
            rj_p.write_text(json.dumps(_make_horizon_run_json(v, seed, params_by_var[v], hw_sha, ho_sha, h_code_sha), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            h_source_sha[(v, seed)] = {"run.json": _sha256_file(rj_p), "pre.pt": hw_sha["pre.pt"]}
            if v == "xro":
                xro_s_pre[seed], xro_s_dev[seed], xro_g_pre[seed], xro_g_post[seed] = s_pre, s_dev, g_pre, g_post

    labels_s_early, labels_s_final, labels_g_early, labels_g_final = {}, {}, {}, {}
    mode_sig = {"full": 0.35, "labels": 0.40, "readout": 0.31, "adapter": 0.27}
    for mode in sa.MODES:
        sig = mode_sig[mode]
        for seed in sm.SEEDS:
            adir = anchored_root / mode / f"S{seed}"
            adir.mkdir(parents=True, exist_ok=True)
            aw_sha: Dict[str, str] = {}
            for wfn in sa.REQ_WEIGHTS:
                wp = adir / wfn
                wp.write_bytes(f"a-weight-{mode}-{seed}-{wfn}".encode("utf-8"))
                aw_sha[wfn] = _sha256_file(wp)
            if mode == "full":
                s_e = (soda_truth + rng.normal(0.0, sig + 0.05, size=soda_truth.shape)).astype(np.float32)
                s_f = xro_s_dev[seed].copy()
                s_m = (0.5 * xro_s_pre[seed] + 0.5 * s_f + 0.11).astype(np.float32)
                gd_e = (godas_truth + rng.normal(0.0, sig + 0.07, size=godas_truth.shape)).astype(np.float32)
                gd_f = (godas_truth + rng.normal(0.0, sig + 0.03, size=godas_truth.shape)).astype(np.float32)
                gd_m = (0.5 * xro_g_pre[seed] + 0.5 * gd_f - 0.08).astype(np.float32)
                gp_e = (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32)
                gp_f = xro_g_post[seed].copy()
                gp_m = (0.5 * xro_g_pre[seed] + 0.5 * gp_f + 0.13).astype(np.float32)
                dev_pl = {"truth": soda_truth, "dev_early": s_e, "dev_final": s_f, "dev_mid": s_m}
                god_pl = {"truth": godas_truth, "dev_early": gd_e, "dev_final": gd_f, "dev_mid": gd_m, "post_early": gp_e, "post_final": gp_f, "post_mid": gp_m}
            else:
                s_e = (soda_truth + rng.normal(0.0, sig + 0.05, size=soda_truth.shape)).astype(np.float32)
                s_f = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
                gd_e = (godas_truth + rng.normal(0.0, sig + 0.06, size=godas_truth.shape)).astype(np.float32)
                gd_f = (godas_truth + rng.normal(0.0, sig + 0.02, size=godas_truth.shape)).astype(np.float32)
                gp_e = (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32)
                gp_f = (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32)
                dev_pl = {"truth": soda_truth, "dev_early": s_e, "dev_final": s_f}
                god_pl = {"truth": godas_truth, "dev_early": gd_e, "dev_final": gd_f, "post_early": gp_e, "post_final": gp_f}
                if mode == "labels":
                    labels_s_early[seed], labels_s_final[seed] = s_e.copy(), s_f.copy()
                    labels_g_early[seed], labels_g_final[seed] = gp_e.copy(), gp_f.copy()
            dev_p, god_p = adir / "dev.npz", adir / "godas.npz"
            np.savez(str(dev_p), **dev_pl)
            np.savez(str(god_p), **god_pl)
            ao_sha = {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(god_p)}
            arj = _make_anchored_run_json(mode, seed, params_by_var["xro"], aw_sha, ao_sha, h_source_sha[("xro", seed)], a_code_sha)
            (adir / "run.json").write_text(json.dumps(arj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    b_s_e1 = rng.normal(0.0, 0.55, size=soda_truth.shape).astype(np.float64)
    b_s_e2 = rng.normal(0.0, 0.55, size=soda_truth.shape).astype(np.float64)
    b_g_e1 = rng.normal(0.0, 0.55, size=godas_truth.shape).astype(np.float64)
    b_g_e2 = rng.normal(0.0, 0.55, size=godas_truth.shape).astype(np.float64)

    for vi, v in enumerate(sm.VARIANTS):
        sig = 0.52 - 0.02 * vi
        for si, seed in enumerate(sm.SEEDS):
            mdir = matched_root / v / f"S{seed}"
            mdir.mkdir(parents=True, exist_ok=True)
            mw_sha: Dict[str, str] = {}
            for wfn in sa.REQ_WEIGHTS:
                wp = mdir / wfn
                wp.write_bytes(f"m-weight-{v}-{seed}-{wfn}".encode("utf-8"))
                mw_sha[wfn] = _sha256_file(wp)
            if v == "xro":
                se = labels_s_early[seed].astype(np.float64) + (xro_drift_soda_early if seed == 43 else 0.0)
                sf = labels_s_final[seed].astype(np.float64) + (xro_drift_soda_final if seed == 44 else 0.0)
                ge = labels_g_early[seed].astype(np.float64) + (xro_drift_godas_early if seed == 42 else 0.0)
                gf = labels_g_final[seed].astype(np.float64) + (xro_drift_godas_final if seed == 44 else 0.0)
                if not any((xro_drift_soda_early, xro_drift_soda_final, xro_drift_godas_early, xro_drift_godas_final)):
                    se, sf, ge, gf = se.astype(np.float32), sf.astype(np.float32), ge.astype(np.float32), gf.astype(np.float32)
            elif v == "shrink" and constant_shrink:
                se = np.full_like(soda_truth, 0.25, dtype=np.float32)
                sf = np.full_like(soda_truth, 0.25, dtype=np.float32)
                ge = np.full_like(godas_truth, 0.25, dtype=np.float32)
                gf = np.full_like(godas_truth, 0.25, dtype=np.float32)
            elif v == "both" and cancel_both_seeds:
                es = (b_s_e1, b_s_e2, -(b_s_e1 + b_s_e2))[si]
                eg = (b_g_e1, b_g_e2, -(b_g_e1 + b_g_e2))[si]
                se = (soda_truth + rng.normal(0.0, sig + 0.04, size=soda_truth.shape)).astype(np.float32)
                sf = (soda_truth.astype(np.float64) + es).astype(np.float32)
                ge = (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32)
                gf = (godas_truth.astype(np.float64) + eg).astype(np.float32)
            else:
                se = (soda_truth + rng.normal(0.0, sig + 0.04, size=soda_truth.shape)).astype(np.float32)
                sf = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
                ge = (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32)
                gf = (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32)
            dev_p, god_p = mdir / "dev.npz", mdir / "godas.npz"
            np.savez(str(dev_p), truth=soda_truth, early=se, final=sf)
            np.savez(str(god_p), truth=godas_truth, early=ge, final=gf)
            mo_sha = {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(god_p)}
            mrj = _make_matched_run_json(v, seed, params_by_var[v], mw_sha, mo_sha, h_source_sha[(v, seed)], m_code_sha)
            (mdir / "run.json").write_text(json.dumps(mrj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {"runs_root": matched_root, "horizon_root": horizon_root, "anchored_root": anchored_root, "grid_path": grid_path}


class TestStdlibOnlySurface(unittest.TestCase):
    def test_cli_defaults_constants_and_pair_counts(self) -> None:
        args = sm.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/matched-v1"))
        self.assertEqual(args.horizon, Path("runs/horizon-v1"))
        self.assertEqual(args.anchored, Path("runs/anchored-v1"))
        self.assertEqual(args.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertEqual(args.out, Path("runs/matched-scores-v1"))
        self.assertEqual(args.draws, 10000)
        self.assertEqual(args.seed, 20261225)
        self.assertEqual(args.chunk, 500)

        self.assertEqual(sm.VARIANTS, ("blind", "shared", "local", "state", "both", "shrink", "ro", "linear", "xro"))
        self.assertEqual(sm.SEEDS, (42, 43, 44))
        self.assertEqual(sm.STAGES, ("pre", "early", "final"))
        self.assertEqual(len(sm.VARIANT_METHODS), 27)
        self.assertEqual(len(sm.ANCHORED_METHODS), 8)
        self.assertEqual(len(sm.MULTI_SEED_METHODS), 35)
        self.assertEqual(len(set(sm.MULTI_SEED_METHODS)), 35)
        self.assertEqual(len(sm.SODA_METHODS), 35)
        self.assertEqual(len(sm.GODAS_METHODS), 37)

        self.assertEqual(len(sm.BENCHMARK_PAIRS), 70)
        self.assertEqual(len(sm.TEACHER_PAIRS), 12)
        self.assertEqual(len(sm.UPDATE_PAIRS), 9)
        total_pairs = sum(len(pairs) for fams in sm.PAIRED_FAMILIES.values() for _, pairs in fams)
        self.assertEqual(total_pairs, 70 + 24 + 18)
        self.assertEqual(total_pairs, 112)
        self.assertEqual(sm.PAIRED_HEADER, (
            "dataset", "family", "a", "b", "cells", "n_years", "draws", "block_years",
            "delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high", "delta_r", "r_low", "r_high",
        ))

    def test_validate_matched_run_json_valid_aliases_and_rejections_stdlib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            for fn in (*sa.REQ_WEIGHTS, *sa.REQ_OUTPUTS):
                (rdir / fn).write_bytes(f"dummy-{fn}".encode("utf-8"))
            w_sha = {fn: _sha256_file(rdir / fn) for fn in sa.REQ_WEIGHTS}
            o_sha = {fn: _sha256_file(rdir / fn) for fn in sa.REQ_OUTPUTS}
            src = {"run.json": hashlib.sha256(b"h-rj").hexdigest(), "pre.pt": hashlib.sha256(b"h-pre").hexdigest()}
            code_sha = {"train_matched_steps.py": hashlib.sha256(b"code").hexdigest()}

            canon = _make_matched_run_json("xro", 42, 12000, w_sha, o_sha, src, code_sha)
            self.assertEqual(sm.validate_matched_run_json(canon, "xro", 42, rdir, src, expected_params=12000), code_sha)

            # Alias schema: config, epochs/lr/batch_size, nested steps, sha256.source, save_proof,
            # train_curves, dict parameters, no elapsed_seconds.
            alias: Dict[str, Any] = {
                "schema_version": sm.SCHEMA_VERSION,
                "status": "completed",
                "smoke": False,
                "synthetic": False,
                "error": None,
                "variant": "both",
                "seed": 43,
                "parameters": {"total": 12500, "trainable": 12500, "frozen": 0},
                "steps": {
                    "dev": {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
                    "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620},
                },
                "config": {
                    "epochs": 10, "lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0, "batch_size": 20,
                    "order_seed": 44, "deterministic": True, "threads": 1,
                    "splits": {k: list(v) for k, v in sa.EXP_SPLITS.items()},
                    "lambda_schedule": {"dev": [0.0] * 10, "post": [0.0] * 10},
                },
                "sha256": {"code": code_sha, "source": dict(src), "weights": w_sha, "outputs": o_sha},
                "weights_saved_before_eval": True,
                "save_proof": {
                    "godas_opened": True, "weights_unchanged_after_eval": True,
                    "weights_saved_at_monotonic": 1.0, "dev_eval_started_at_monotonic": 2.0, "godas_opened_at_monotonic": 3.0,
                    "pre_eval_weight_sha256": w_sha, "post_eval_weight_sha256": w_sha,
                },
                "train_curves": {
                    "dev": [{"epoch": i + 1, "lambda": 0.0, "loss": 0.4, "obs_mse": 0.4, "distill_mse": None} for i in range(10)],
                    "post": [{"epoch": i + 1, "lambda": 0.0, "loss": 0.3, "obs_mse": 0.3, "distill_mse": None} for i in range(10)],
                },
            }
            self.assertEqual(sm.validate_matched_run_json(alias, "both", 43, rdir, src, expected_params=12500), code_sha)

            # Matching top-level source + sha256.source passes; optional model_flags/parameters omitted passes.
            both_src = json.loads(json.dumps(alias))
            both_src["source"] = dict(src)
            both_src.pop("parameters")
            self.assertEqual(sm.validate_matched_run_json(both_src, "both", 43, rdir, src, expected_params=12500), code_sha)

            # Rejections.
            for name, mut in (
                ("bad_schema", lambda d: d.__setitem__("schema_version", "matched_v2")),
                ("bad_status", lambda d: d.__setitem__("status", "running")),
                ("smoke_true", lambda d: d.__setitem__("smoke", True)),
                ("synthetic_true", lambda d: d.__setitem__("synthetic", True)),
                ("error_str", lambda d: d.__setitem__("error", "oom")),
                ("bool_seed", lambda d: d.__setitem__("seed", True)),
                ("bool_step_list", lambda d: d.__setitem__("steps", {"dev": [True, 460], "post": [50, 620]})),
                ("bad_early_epoch", lambda d: d["steps"]["dev"].__setitem__("early_epoch", 2)),
                ("bad_steps_per_ep", lambda d: d["steps"]["post"].__setitem__("steps_per_epoch", 61)),
                ("missing_post_step", lambda d: d["steps"].pop("post")),
                ("source_disagree", lambda d: d.__setitem__("source", {"run.json": "0" * 64, "pre.pt": src["pre.pt"]})),
                ("missing_source", lambda d: d["sha256"].pop("source")),
                ("missing_run_json_src", lambda d: d["sha256"]["source"].pop("run.json")),
                ("missing_pre_pt_src", lambda d: d["sha256"]["source"].pop("pre.pt")),
                ("top_saved_false", lambda d: d.__setitem__("weights_saved_before_eval", False)),
                ("proof_saved_false", lambda d: d["save_proof"].__setitem__("weights_saved_before_eval", False)),
                ("no_proof", lambda d: d.pop("save_proof")),
                ("bad_params_frozen", lambda d: d["parameters"].__setitem__("frozen", 1)),
                ("bad_params_tr", lambda d: d["parameters"].__setitem__("trainable", 12499)),
                ("nonzero_lambda", lambda d: d["config"]["lambda_schedule"]["dev"].__setitem__(0, 0.5)),
                ("missing_lambda_schedule", lambda d: d["config"].pop("lambda_schedule")),
                ("flat_lambda_schedule", lambda d: d["config"].__setitem__("lambda_schedule", [0.0] * 10)),
                ("bool_in_lambda_schedule", lambda d: d["config"]["lambda_schedule"]["dev"].__setitem__(0, False)),
                ("bare_float_epoch_loss", lambda d: d["train_curves"]["dev"].__setitem__(0, 0.4)),
                ("missing_epoch_lambda", lambda d: d["train_curves"]["dev"][0].pop("lambda")),
                ("nonzero_epoch_lambda", lambda d: d["train_curves"]["dev"][0].__setitem__("lambda", 0.1)),
                ("missing_epoch_distill_mse", lambda d: d["train_curves"]["post"][0].pop("distill_mse")),
                ("missing_epoch_loss", lambda d: d["train_curves"]["dev"][0].pop("loss")),
                ("missing_epoch_obs_mse", lambda d: d["train_curves"]["post"][0].pop("obs_mse")),
                ("tampered_loss_plus_0p2", lambda d: d["train_curves"]["dev"][0].__setitem__("loss", d["train_curves"]["dev"][0]["obs_mse"] + 0.2)),
                ("subtle_loss_mismatch", lambda d: d["train_curves"]["post"][0].__setitem__("loss", d["train_curves"]["post"][0]["obs_mse"] + 1e-6)),
                ("wrong_epoch_num", lambda d: d["train_curves"]["dev"][0].__setitem__("epoch", 2)),
                ("bad_distill_mse", lambda d: d["train_curves"]["post"][0].__setitem__("distill_mse", 0.01)),
                ("negative_loss", lambda d: d["train_curves"]["dev"][0].update({"loss": -0.1, "obs_mse": -0.1})),
                ("extra_weight_key", lambda d: d["sha256"]["weights"].__setitem__("extra.pt", "a" * 64)),
                ("extra_output_key", lambda d: d["sha256"]["outputs"].__setitem__("extra.npz", "a" * 64)),
            ):
                with self.subTest(mut=name):
                    cand = json.loads(json.dumps(alias))
                    mut(cand)
                    with self.assertRaises(ValueError):
                        sm.validate_matched_run_json(cand, "both", 43, rdir, src, expected_params=12500)

            # Output safety stdlib checks.
            with self.assertRaises(ValueError):
                sa._ensure_safe_out(rdir / "results" / "out", rdir)
            (rdir / "exists").mkdir()
            with self.assertRaises(FileExistsError):
                sa._ensure_safe_out(rdir / "exists", rdir)
            (rdir / "fresh.partial").mkdir()
            with self.assertRaises(FileExistsError):
                sa._ensure_safe_out(rdir / "fresh", rdir)


class TestEndToEndBootstrapAndParity(unittest.TestCase):
    def test_end_to_end_cli_recomputed_bootstrap_and_simultaneous_families(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root)
            out_dir = root / "matched_scores"
            draws, seed, chunk = 30, 20261225, 13
            sm.run_scoring(
                camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"],
                out_dir, draws=draws, seed=seed, chunk=chunk, repo_root=root,
            )

            expected_files = {"bands.csv", "leads.csv", "member_bands.csv", "paired.csv", "audit.json"}
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)
            exp_rows = {"bands.csv": 5616, "leads.csv": 1584, "member_bands.csv": 1260, "paired.csv": 112}
            exp_headers = {
                "bands.csv": sm.BANDS_HEADER, "leads.csv": sm.LEADS_HEADER,
                "member_bands.csv": sm.MEMBER_BANDS_HEADER, "paired.csv": sm.PAIRED_HEADER,
            }
            for fn, cnt in exp_rows.items():
                txt = (out_dir / fn).read_text(encoding="utf-8")
                self.assertIsNone(sa._PATHLIKE.search(txt), fn)
                rows = _read_csv_dicts(out_dir / fn)
                self.assertEqual(len(rows), cnt, fn)
                self.assertEqual(tuple(rows[0].keys()), exp_headers[fn], fn)

            audit_txt = (out_dir / "audit.json").read_text(encoding="utf-8")
            self.assertIsNone(sa._PATHLIKE.search(audit_txt))
            audit = json.loads(audit_txt)
            sa.check_json_clean(audit, max_list=22)
            self.assertEqual(audit["script_version"], sm.SCRIPT_VERSION)
            self.assertEqual(audit["schema_version"], sm.SCHEMA_VERSION)
            self.assertEqual(audit["n_matched_runs"], 27)
            self.assertEqual(audit["n_horizon_runs"], 27)
            self.assertEqual(audit["n_anchored_runs"], 12)
            self.assertEqual(audit["n_soda_methods"], 35)
            self.assertEqual(audit["n_godas_methods"], 37)
            self.assertTrue(audit["xro_vs_labels_parity"]["all_within_tol"])
            self.assertTrue(audit["anchored_full_parity"]["all_within_tol"])
            for fn, cnt in exp_rows.items():
                self.assertEqual(audit["csv_files"][fn]["rows"], cnt)

            # CLI main([...]) smoke verification.
            cli_out = root / "cli_scores"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sm.main([
                    "--runs-root", str(camp["runs_root"]), "--horizon", str(camp["horizon_root"]),
                    "--anchored", str(camp["anchored_root"]), "--grid", str(camp["grid_path"]),
                    "--out", str(cli_out), "--draws", "12", "--seed", str(seed), "--chunk", "5",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual({p.name for p in cli_out.iterdir()}, expected_files)
            self.assertIn("wrote 5 files to cli_scores", buf.getvalue())

            # Independent direct-indexing recomputation of paired.csv across all 5 (dataset, family) groups.
            datasets, _ = sm.load_all(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"])
            for ds in ("soda", "godas"):
                sd_d, ens_d = datasets[ds]["seeds"], datasets[ds]["ens"]
                exp_out_mid = 0.5 * sd_d["xro_pre"] + 0.5 * sd_d["anc_full_final"]
                np.testing.assert_allclose(sd_d["anc_out_mid"], exp_out_mid, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(ens_d["anc_out_mid"], exp_out_mid.mean(axis=0), atol=1e-12, rtol=1e-12)
                self.assertGreater(float(np.abs(ens_d["anc_out_mid"] - ens_d["anc_full_mid"]).max()), 0.05)

            paired_rows = _read_csv_dicts(out_dir / "paired.csv")
            p_idx = {(r["dataset"], r["family"], r["a"], r["b"]): r for r in paired_rows}
            self.assertEqual(len(p_idx), 112)
            main_sl = dict(sh.BANDS)[sh.MAIN_BAND]
            idx_by_ds = {
                "godas": sh.block_indices(sh.N_GODAS_YEARS, 3, draws, seed),
                "soda": sh.block_indices(sh.N_SODA_YEARS, 3, draws, seed),
            }
            for ds, fams in sm.PAIRED_FAMILIES.items():
                tsl, idx = datasets[ds]["truth"][main_sl], idx_by_ds[ds]
                for fam, pairs in fams:
                    pt_m = np.empty(len(pairs), dtype=np.float64)
                    pt_r = np.empty(len(pairs), dtype=np.float64)
                    bt_m = np.empty((draws, len(pairs)), dtype=np.float64)
                    bt_r = np.empty((draws, len(pairs)), dtype=np.float64)
                    for j, (a, b) in enumerate(pairs):
                        pa, pb = datasets[ds]["ens"][a][main_sl], datasets[ds]["ens"][b][main_sl]
                        ma, mb = sa.compute_metrics(pa, tsl), sa.compute_metrics(pb, tsl)
                        pt_m[j] = float(ma["rmse"].mean() - mb["rmse"].mean())
                        pt_r[j] = float(ma["r"].mean() - mb["r"].mean())
                        for d in range(draws):
                            sel = idx[d]
                            mad, mbd = sa.compute_metrics(pa[:, :, sel], tsl[:, :, sel]), sa.compute_metrics(pb[:, :, sel], tsl[:, :, sel])
                            bt_m[d, j] = float(mad["rmse"].mean() - mbd["rmse"].mean())
                            bt_r[d, j] = float(mad["r"].mean() - mbd["r"].mean())
                    hw_ref = float(np.percentile(np.max(np.abs(bt_m - pt_m[None, :]), axis=1), 95.0))
                    self.assertEqual(audit["bootstrap"]["families"][ds][fam]["size"], len(pairs))
                    self.assertAlmostEqual(audit["bootstrap"]["families"][ds][fam]["sim_half_width"], hw_ref, places=12)
                    for j, (a, b) in enumerate(pairs):
                        row = p_idx[(ds, fam, a, b)]
                        self.assertEqual(int(row["cells"]), 132)
                        self.assertEqual(int(row["block_years"]), 3)
                        self.assertEqual(int(row["draws"]), draws)
                        self.assertAlmostEqual(float(row["delta_rmse"]), float(pt_m[j]), places=12)
                        self.assertAlmostEqual(float(row["rmse_low"]), float(np.percentile(bt_m[:, j], 2.5)), places=12)
                        self.assertAlmostEqual(float(row["rmse_high"]), float(np.percentile(bt_m[:, j], 97.5)), places=12)
                        self.assertAlmostEqual(float(row["sim_low"]), float(pt_m[j]) - hw_ref, places=12)
                        self.assertAlmostEqual(float(row["sim_high"]), float(pt_m[j]) + hw_ref, places=12)
                        self.assertAlmostEqual(float(row["delta_r"]), float(pt_r[j]), places=12)
                        self.assertAlmostEqual(float(row["r_low"]), float(np.percentile(bt_r[:, j], 2.5)), places=12)
                        self.assertAlmostEqual(float(row["r_high"]), float(np.percentile(bt_r[:, j], 97.5)), places=12)

            # Output safety runtime checks & .partial cleanup on injected publish error.
            with self.assertRaises(FileExistsError):
                sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], out_dir, draws=10, chunk=5, repo_root=root)
            (root / "fresh_out.partial").mkdir()
            with self.assertRaises(FileExistsError):
                sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], root / "fresh_out", draws=10, chunk=5, repo_root=root)
            with self.assertRaises(ValueError):
                sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], root / "results" / "out", draws=10, chunk=5, repo_root=root)

            fail_out = root / "fail_cleanup"
            orig_check = sa.check_json_clean

            def _boom(*args: Any, **kwargs: Any) -> None:
                if args and isinstance(args[0], dict) and "csv_files" in args[0]:
                    raise RuntimeError("injected publish failure")
                orig_check(*args, **kwargs)

            sa.check_json_clean = _boom  # type: ignore[assignment]
            try:
                with self.assertRaises(RuntimeError):
                    sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], fail_out, draws=10, chunk=5, repo_root=root)
            finally:
                sa.check_json_clean = orig_check  # type: ignore[assignment]
            self.assertFalse(fail_out.exists())
            self.assertFalse(fail_out.with_name(fail_out.name + ".partial").exists())

    def test_ensemble_averaging_before_metrics(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, cancel_both_seeds=True)
            out_dir = root / "scores_cancel"
            sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], out_dir, draws=20, chunk=10, repo_root=root)
            bands = _read_csv_dicts(out_dir / "bands.csv")
            mbands = _read_csv_dicts(out_dir / "member_bands.csv")
            for ds in ("soda", "godas"):
                ens_row = [r for r in bands if r["dataset"] == ds and r["band"] == "13-23" and r["season"] == "ALL" and r["method"] == "both_final"]
                self.assertEqual(len(ens_row), 1)
                self.assertAlmostEqual(float(ens_row[0]["rmse"]), 0.0, places=5)
                seed_rmses = [float(r["rmse"]) for r in mbands if r["dataset"] == ds and r["band"] == "13-23" and r["method"] == "both_final"]
                self.assertEqual(len(seed_rmses), 3)
                self.assertGreater(sum(seed_rmses) / 3.0, 0.35)

    def test_constant_forecast_blanks_r_and_keeps_rmse_finite(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, constant_shrink=True)
            out_dir = root / "scores_const"
            sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], out_dir, draws=20, chunk=10, repo_root=root)

            for fn in ("bands.csv", "leads.csv", "member_bands.csv"):
                rows = [r for r in _read_csv_dicts(out_dir / fn) if r["method"] in ("shrink_early", "shrink_final")]
                self.assertTrue(len(rows) > 0)
                for r in rows:
                    self.assertEqual(r["r"], "")
                    self.assertTrue(math.isfinite(float(r["rmse"])))
                    self.assertAlmostEqual(float(r["sd_ratio"]), 0.0, places=12)

            paired = [r for r in _read_csv_dicts(out_dir / "paired.csv")
                      if r["a"] in ("shrink_early", "shrink_final") or r["b"] in ("shrink_early", "shrink_final")]
            # godas benchmark: 4 (shrink_early/final vs old/ham), teacher: 4 (early/final x 2 ds), updates: 2 (2 ds) -> 10 rows.
            self.assertEqual(len(paired), 10)
            for r in paired:
                self.assertEqual(r["delta_r"], "")
                self.assertEqual(r["r_low"], "")
                self.assertEqual(r["r_high"], "")
                for col in ("delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high"):
                    self.assertTrue(math.isfinite(float(r[col])), col)

            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            for ds in ("soda", "godas"):
                self.assertEqual(audit["undefined_r_cells"][ds]["shrink_final"], 264)
                self.assertEqual(audit["undefined_r_seed_cells"][ds]["shrink_final"], 264 * 3)

    def test_xro_vs_anchored_labels_parity_passes_and_fails_hard(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, xro_drift_soda_early=1.1e-5, xro_drift_godas_final=1.6e-5)
            out_dir = root / "scores_parity_ok"
            sm.run_scoring(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"], out_dir, draws=15, chunk=8, repo_root=root)
            p = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))["xro_vs_labels_parity"]
            self.assertTrue(p["all_within_tol"])
            self.assertTrue(p["soda"]["early"]["S43"]["within_tol"])
            self.assertGreater(p["soda"]["early"]["S43"]["max_abs_diff"], 9.0e-6)
            self.assertLessEqual(p["soda"]["early"]["S43"]["max_abs_diff"], sm.PARITY_TOL)
            self.assertTrue(p["godas"]["final"]["S44"]["within_tol"])
            self.assertGreater(p["godas"]["final"]["S44"]["max_abs_diff"], 1.3e-5)
            self.assertLessEqual(p["godas"]["final"]["S44"]["max_abs_diff"], sm.PARITY_TOL)

        for kw in (
            {"xro_drift_soda_early": 3.0e-5},
            {"xro_drift_soda_final": 3.0e-5},
            {"xro_drift_godas_early": 3.0e-5},
            {"xro_drift_godas_final": 3.0e-5},
        ):
            with self.subTest(drift=kw), tempfile.TemporaryDirectory() as td:
                camp = _build_synthetic_campaign(Path(td), **kw)
                with self.assertRaises(ValueError):
                    sm.load_all(camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"])


class TestCorruptionAndRejectionCases(unittest.TestCase):
    def test_all_corruption_cases_rejected(self) -> None:
        np = _require_numpy()
        cases = [
            "missing_variant_dir", "extra_top_dir", "smoke_as_file", "logs_as_file", "missing_seed_dir", "extra_seed_dir",
            "failed_json", "missing_run_json", "wrong_schema_version", "status_running", "smoke_true", "synthetic_true",
            "error_non_null", "weights_saved_false", "proof_saved_false", "godas_opened_false", "weights_unchanged_false",
            "reversed_timestamps", "proof_weight_sha_mismatch", "missing_proof",
            "bad_steps_early", "bad_steps_final", "bool_step", "bad_step_details_epoch", "bad_step_details_spe", "bad_early_steps_hp",
            "wrong_splits", "wrong_epochs", "wrong_lr", "wrong_weight_decay", "wrong_grad_clip", "wrong_batch_size",
            "wrong_order_seed", "deterministic_false", "wrong_threads", "nonzero_lambda_schedule",
            "missing_lambda_schedule", "flat_lambda_schedule",
            "wrong_model_flags", "wrong_parameters", "source_run_json_mismatch", "source_pre_pt_mismatch",
            "missing_source", "source_disagree_sha", "tampered_weight", "tampered_output", "extra_weight_sha_key",
            "empty_code_sha", "inconsistent_code_sha", "bad_losses_len", "negative_loss", "distill_mse_float",
            "missing_epoch_lambda", "nonzero_epoch_lambda", "missing_epoch_distill_mse",
            "tampered_loss_vs_obs_mse", "bad_epoch_index", "scalar_epoch_loss",
            "extra_pre_in_dev_npz", "extra_pre_in_godas_npz", "wrong_npz_shape", "nan_in_npz", "int_dtype_in_npz",
            "soda_truth_mismatch", "godas_truth_mismatch", "zero_variance_truth",
            "horizon_failed_json", "anchored_failed_json",
        ]
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                camp = _build_synthetic_campaign(root)
                runs_root, horizon_root, anchored_root, grid_path = (
                    camp["runs_root"], camp["horizon_root"], camp["anchored_root"], camp["grid_path"]
                )
                rdir = runs_root / "both" / "S42"
                rj_path = rdir / "run.json"
                info = json.loads(rj_path.read_text(encoding="utf-8"))

                def _save_rj(path: Path = rj_path, payload: Dict[str, Any] = info) -> None:
                    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

                def _resave_npz(target_dir: Path, fname: str, mutator: Any) -> None:
                    p = target_dir / fname
                    with np.load(str(p), allow_pickle=False) as z:
                        arrs = {k: z[k].copy() for k in z.files}
                    mutator(arrs)
                    np.savez(str(p), **arrs)
                    vrj = target_dir / "run.json"
                    vinfo = json.loads(vrj.read_text(encoding="utf-8"))
                    vinfo["sha256"]["outputs"][fname] = _sha256_file(p)
                    _save_rj(vrj, vinfo)

                if case == "missing_variant_dir":
                    shutil.rmtree(str(runs_root / "linear"))
                elif case == "extra_top_dir":
                    (runs_root / "extra").mkdir()
                elif case == "smoke_as_file":
                    shutil.rmtree(str(runs_root / "smoke"))
                    (runs_root / "smoke").write_text("file", encoding="utf-8")
                elif case == "logs_as_file":
                    shutil.rmtree(str(runs_root / "logs"))
                    (runs_root / "logs").write_text("file", encoding="utf-8")
                elif case == "missing_seed_dir":
                    shutil.rmtree(str(runs_root / "both" / "S44"))
                elif case == "extra_seed_dir":
                    (runs_root / "both" / "S45").mkdir()
                elif case == "failed_json":
                    (rdir / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                elif case == "missing_run_json":
                    rj_path.unlink()
                elif case == "wrong_schema_version":
                    info["schema_version"] = "matched_v2"; _save_rj()
                elif case == "status_running":
                    info["status"] = "running"; _save_rj()
                elif case == "smoke_true":
                    info["smoke"] = True; _save_rj()
                elif case == "synthetic_true":
                    info["synthetic"] = True; _save_rj()
                elif case == "error_non_null":
                    info["error"] = "failed"; _save_rj()
                elif case == "weights_saved_false":
                    info["weights_saved_before_eval"] = False; _save_rj()
                elif case == "proof_saved_false":
                    info["save_before_eval_proof"]["weights_saved_before_eval"] = False; _save_rj()
                elif case == "godas_opened_false":
                    info["save_before_eval_proof"]["godas_opened"] = False; _save_rj()
                elif case == "weights_unchanged_false":
                    info["save_before_eval_proof"]["weights_unchanged_after_eval"] = False; _save_rj()
                elif case == "reversed_timestamps":
                    info["save_before_eval_proof"]["godas_opened_at_monotonic"] = 99.0; _save_rj()
                elif case == "proof_weight_sha_mismatch":
                    info["save_before_eval_proof"]["post_eval_weight_sha256"]["dev_final.pt"] = "0" * 64; _save_rj()
                elif case == "missing_proof":
                    info.pop("save_before_eval_proof"); _save_rj()
                elif case == "bad_steps_early":
                    info["steps"]["dev"][0] = 41; _save_rj()
                elif case == "bad_steps_final":
                    info["steps"]["post"][1] = 621; _save_rj()
                elif case == "bool_step":
                    info["steps"]["dev"][0] = True; _save_rj()
                elif case == "bad_step_details_epoch":
                    info["step_details"]["dev"]["early_epoch"] = 2; _save_rj()
                elif case == "bad_step_details_spe":
                    info["step_details"]["post"]["steps_per_epoch"] = 61; _save_rj()
                elif case == "bad_early_steps_hp":
                    info["hyperparams"]["early_steps"]["post"] = 49; _save_rj()
                elif case == "wrong_splits":
                    info["hyperparams"]["splits"]["godas_eval"] = [1, 36]; _save_rj()
                elif case == "wrong_epochs":
                    info["hyperparams"]["ft_epochs"] = 9; _save_rj()
                elif case == "wrong_lr":
                    info["hyperparams"]["ft_lr"] = 0.001; _save_rj()
                elif case == "wrong_weight_decay":
                    info["hyperparams"]["weight_decay"] = 0.001; _save_rj()
                elif case == "wrong_grad_clip":
                    info["hyperparams"]["grad_clip"] = 2.0; _save_rj()
                elif case == "wrong_batch_size":
                    info["hyperparams"]["ft_batch_size"] = 32; _save_rj()
                elif case == "wrong_order_seed":
                    info["hyperparams"]["order_seed"] = 99; _save_rj()
                elif case == "deterministic_false":
                    info["hyperparams"]["deterministic"] = False; _save_rj()
                elif case == "wrong_threads":
                    info["hyperparams"]["threads"] = 2; _save_rj()
                elif case == "nonzero_lambda_schedule":
                    info["hyperparams"]["lambda_schedule"]["dev"][0] = 0.5; _save_rj()
                elif case == "missing_lambda_schedule":
                    info["hyperparams"].pop("lambda_schedule"); _save_rj()
                elif case == "flat_lambda_schedule":
                    info["hyperparams"]["lambda_schedule"] = [0.0] * 10; _save_rj()
                elif case == "wrong_model_flags":
                    info["model_flags"]["local"] = False; _save_rj()
                elif case == "wrong_parameters":
                    info["parameters"] = info["parameters"] + 1; _save_rj()
                elif case == "source_run_json_mismatch":
                    info["source"]["run.json"] = "0" * 64; _save_rj()
                elif case == "source_pre_pt_mismatch":
                    info["source"]["pre.pt"] = "0" * 64; _save_rj()
                elif case == "missing_source":
                    info.pop("source"); _save_rj()
                elif case == "source_disagree_sha":
                    info["sha256"]["source"] = {"run.json": "0" * 64, "pre.pt": info["source"]["pre.pt"]}; _save_rj()
                elif case == "tampered_weight":
                    (rdir / "dev_early.pt").write_bytes(b"corrupted")
                elif case == "tampered_output":
                    (rdir / "godas.npz").write_bytes(b"corrupted")
                elif case == "extra_weight_sha_key":
                    info["sha256"]["weights"]["extra.pt"] = "a" * 64; _save_rj()
                elif case == "empty_code_sha":
                    info["sha256"]["code"] = {}; _save_rj()
                elif case == "inconsistent_code_sha":
                    info["sha256"]["code"]["train_matched_steps.py"] = "b" * 64; _save_rj()
                elif case == "bad_losses_len":
                    info["epoch_losses"]["dev"] = info["epoch_losses"]["dev"][:9]; _save_rj()
                elif case == "negative_loss":
                    info["epoch_losses"]["post"][0]["loss"] = -0.01; _save_rj()
                elif case == "distill_mse_float":
                    info["epoch_losses"]["dev"][0]["distill_mse"] = 0.05; _save_rj()
                elif case == "missing_epoch_lambda":
                    info["epoch_losses"]["dev"][0].pop("lambda"); _save_rj()
                elif case == "nonzero_epoch_lambda":
                    info["epoch_losses"]["post"][0]["lambda"] = 0.1; _save_rj()
                elif case == "missing_epoch_distill_mse":
                    info["epoch_losses"]["dev"][0].pop("distill_mse"); _save_rj()
                elif case == "tampered_loss_vs_obs_mse":
                    info["epoch_losses"]["dev"][0]["loss"] = info["epoch_losses"]["dev"][0]["obs_mse"] + 0.2; _save_rj()
                elif case == "bad_epoch_index":
                    info["epoch_losses"]["post"][0]["epoch"] = 2; _save_rj()
                elif case == "scalar_epoch_loss":
                    info["epoch_losses"]["dev"][0] = 0.4; _save_rj()
                elif case == "extra_pre_in_dev_npz":
                    _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("pre", a["early"].copy()))
                elif case == "extra_pre_in_godas_npz":
                    _resave_npz(rdir, "godas.npz", lambda a: a.__setitem__("pre", a["early"].copy()))
                elif case == "wrong_npz_shape":
                    _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("final", a["final"][:21]))
                elif case == "nan_in_npz":
                    _resave_npz(rdir, "godas.npz", lambda a: a["final"].__setitem__((0, 0, 0), np.nan))
                elif case == "int_dtype_in_npz":
                    _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("early", np.zeros_like(a["early"], dtype=np.int32)))
                elif case == "soda_truth_mismatch":
                    _resave_npz(rdir, "dev.npz", lambda a: a["truth"].__setitem__((0, 0, 0), a["truth"][0, 0, 0] + 0.01))
                elif case == "godas_truth_mismatch":
                    _resave_npz(rdir, "godas.npz", lambda a: a["truth"].__setitem__((0, 0, 0), a["truth"][0, 0, 0] + 0.01))
                elif case == "zero_variance_truth":
                    with np.load(str(grid_path), allow_pickle=False) as z:
                        ga = {k: z[k].copy() for k in z.files}
                    ga["truth"][1, 0, :] = 1.0
                    np.savez(str(grid_path), **ga)
                elif case == "horizon_failed_json":
                    (horizon_root / "blind" / "S42" / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                elif case == "anchored_failed_json":
                    (anchored_root / "readout" / "S42" / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                else:
                    self.fail(f"unhandled case {case}")

                with self.assertRaises(ValueError, msg=f"case {case} was not rejected"):
                    sm.load_all(runs_root, horizon_root, anchored_root, grid_path)


if __name__ == "__main__":
    unittest.main()
