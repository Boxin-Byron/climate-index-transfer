"""Unit tests for scripts/score_anchored.py (purely synthetic inputs, Python 3.9)."""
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


def _make_anchored_run_json(
    mode: str,
    seed: int,
    w_sha: Dict[str, str],
    o_sha: Dict[str, str],
    source_sha: Dict[str, str],
    code_sha: Dict[str, str],
) -> Dict[str, Any]:
    """Build synthetic anchored run.json matching exact scripts/train_anchored.py schema."""
    is_labels = mode == "labels"
    want_ls = list(sa.EXP_LAMBDA_LABELS if is_labels else sa.EXP_LAMBDA_PHYS)
    base_total = 12000
    if mode in ("full", "labels"):
        params = {"total": base_total, "trainable": base_total, "frozen": 0}
    elif mode == "readout":
        params = {"total": base_total, "trainable": 65, "frozen": base_total - 65}
    else:
        params = {"total": base_total + 529, "trainable": 529, "frozen": base_total}
    dev_losses = [
        {"epoch": i + 1, "lambda": want_ls[i], "loss": 0.48 - 0.01 * i, "obs_mse": 0.45 - 0.01 * i,
         "distill_mse": None if is_labels else 0.12 - 0.005 * i}
        for i in range(sa.FT_EPOCHS)
    ]
    post_losses = [
        {"epoch": i + 1, "lambda": want_ls[i], "loss": 0.42 - 0.01 * i, "obs_mse": 0.40 - 0.01 * i,
         "distill_mse": None if is_labels else 0.10 - 0.004 * i}
        for i in range(sa.FT_EPOCHS)
    ]
    dev_keys = list(sa.DEV_KEYS_FULL if mode == "full" else sa.DEV_KEYS_OTHER)
    god_keys = list(sa.GODAS_KEYS_FULL if mode == "full" else sa.GODAS_KEYS_OTHER)
    return {
        "schema_version": sa.SCHEMA_VERSION,
        "status": "completed",
        "mode": mode,
        "seed": seed,
        "source_xro": {
            "variant": "xro", "seed": seed,
            "run_json_sha256": source_sha["run.json"], "pre_pt_sha256": source_sha["pre.pt"],
        },
        "parameters": params,
        "steps": {
            "dev": {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
            "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620},
        },
        "samples": {
            "dev_issues": 909, "dev_valid_targets": 19536, "soda_dev_phys_months": None if is_labels else 912,
            "post_issues": 1221, "post_valid_targets": 26400, "soda_post_phys_months": None if is_labels else 1224,
            "dev_val_issues": 297, "dev_val_valid_targets": 6072, "godas_issues": 429, "godas_valid_targets": 8976,
        },
        "hyperparams": {
            "ft_epochs": sa.FT_EPOCHS,
            "ft_lr": sa.FT_LR,
            "weight_decay": sa.WEIGHT_DECAY,
            "grad_clip": sa.GRAD_CLIP,
            "ft_batch_size": sa.FT_BATCH_SIZE,
            "early_steps": {"dev": 40, "post": 50},
            "early_snapshot_note": "update-matched optimizer step snapshot captured mid-epoch without altering trajectory",
            "order_seed": seed + 1,
            "adapter_init_seed": seed + 20 if mode == "adapter" else None,
            "lambda_schedule": {"dev": list(want_ls), "post": list(want_ls)},
            "splits": {k: list(v) for k, v in sa.EXP_SPLITS.items()},
            "threads": 1,
            "deterministic": True,
        },
        "elapsed_seconds": {"dev": 1.1, "post": 1.4, "dev_eval": 0.2, "godas_eval": 0.2, "total": 2.9},
        "epoch_losses": {"dev": dev_losses, "post": post_losses},
        "weights": {"dev_early": "dev_early.pt", "dev_final": "dev_final.pt", "post_early": "post_early.pt", "post_final": "post_final.pt"},
        "outputs": {"dev": "dev.npz", "godas": "godas.npz"},
        "output_keys": {"dev.npz": dev_keys, "godas.npz": god_keys},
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
    cancel_adapter_seeds: bool = False,
    constant_labels: bool = False,
    full_drift_soda_s43: float = 0.0,
    full_drift_godas_s44: float = 0.0,
) -> Dict[str, Any]:
    """Build synthetic anchored-v1, horizon-v1 (xro/both), and grid.npz."""
    np = _require_numpy()
    rng = np.random.RandomState(20261225)
    runs_root = root / "anchored_v1"
    horizon_root = root / "horizon_v1"
    grid_path = root / "grid.npz"
    runs_root.mkdir(parents=True, exist_ok=True)
    horizon_root.mkdir(parents=True, exist_ok=True)
    (runs_root / "smoke").mkdir()
    (runs_root / "logs").mkdir()

    grid_truth_23 = rng.normal(0.0, 1.0, size=(23, 12, sa.N_GODAS_YEARS)).astype(np.float64)
    godas_truth = grid_truth_23[1:].astype(np.float32)
    soda_truth = rng.normal(0.0, 1.0, size=(22, 12, sa.N_SODA_YEARS)).astype(np.float32)

    np.savez(
        str(grid_path),
        truth=grid_truth_23,
        pre=grid_truth_23 + rng.normal(0.0, 0.70, size=grid_truth_23.shape),
        post=grid_truth_23 + rng.normal(0.0, 0.55, size=grid_truth_23.shape),
        ham=grid_truth_23 + rng.normal(0.0, 0.50, size=grid_truth_23.shape),
        persistence=grid_truth_23 + rng.normal(0.0, 0.90, size=grid_truth_23.shape),
    )

    xro_s_pre: Dict[int, Any] = {}
    xro_s_dev: Dict[int, Any] = {}
    xro_g_pre: Dict[int, Any] = {}
    xro_g_post: Dict[int, Any] = {}
    xro_source_sha: Dict[int, Dict[str, str]] = {}
    for hv, sig in (("xro", 0.35), ("both", 0.48)):
        for seed in sa.SEEDS:
            hdir = horizon_root / hv / f"S{seed}"
            hdir.mkdir(parents=True, exist_ok=True)
            pre_p = hdir / "pre.pt"
            pre_p.write_bytes(f"horizon-pre-{hv}-{seed}".encode("utf-8"))
            pre_sha = _sha256_file(pre_p)
            s_pre = (soda_truth + rng.normal(0.0, sig + 0.12, size=soda_truth.shape)).astype(np.float32)
            s_dev = (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32)
            g_pre = (godas_truth + rng.normal(0.0, sig + 0.12, size=godas_truth.shape)).astype(np.float32)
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
            if hv == "xro":
                xro_s_pre[seed], xro_s_dev[seed] = s_pre, s_dev
                xro_g_pre[seed], xro_g_post[seed] = g_pre, g_post
                xro_source_sha[seed] = {"pre.pt": pre_sha, "run.json": _sha256_file(hrj_p)}

    code_sha = {
        "train_anchored.py": hashlib.sha256(b"train_anchored.py").hexdigest(),
        "horizon.py": hashlib.sha256(b"horizon.py").hexdigest(),
    }
    ad_s_e1 = rng.normal(0.0, 0.55, size=soda_truth.shape).astype(np.float64)
    ad_s_e2 = rng.normal(0.0, 0.55, size=soda_truth.shape).astype(np.float64)
    ad_g_e1 = rng.normal(0.0, 0.55, size=godas_truth.shape).astype(np.float64)
    ad_g_e2 = rng.normal(0.0, 0.55, size=godas_truth.shape).astype(np.float64)
    mode_sig = {"full": 0.35, "labels": 0.42, "readout": 0.31, "adapter": 0.26}

    for mode in sa.MODES:
        sig = mode_sig[mode]
        for si, seed in enumerate(sa.SEEDS):
            rdir = runs_root / mode / f"S{seed}"
            rdir.mkdir(parents=True, exist_ok=True)
            w_sha: Dict[str, str] = {}
            for wfn in sa.REQ_WEIGHTS:
                wp = rdir / wfn
                wp.write_bytes(f"anchored-weight-{mode}-{seed}-{wfn}".encode("utf-8"))
                w_sha[wfn] = _sha256_file(wp)

            if mode == "full":
                s_early = (soda_truth + rng.normal(0.0, sig + 0.06, size=soda_truth.shape)).astype(np.float32)
                s_final = xro_s_dev[seed].copy()
                if seed == 43 and full_drift_soda_s43:
                    s_final = (s_final.astype(np.float64) + full_drift_soda_s43).astype(np.float64)
                # Weight-space interpolation deliberately differs from output-space 0.5*(pre+final).
                s_mid = (0.5 * xro_s_pre[seed] + 0.5 * s_final + 0.11).astype(np.float32)

                g_dev_early = (godas_truth + rng.normal(0.0, sig + 0.08, size=godas_truth.shape)).astype(np.float32)
                g_dev_final = (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32)
                g_dev_mid = (0.5 * xro_g_pre[seed] + 0.5 * g_dev_final - 0.09).astype(np.float32)
                g_post_early = (godas_truth + rng.normal(0.0, sig + 0.05, size=godas_truth.shape)).astype(np.float32)
                g_post_final = xro_g_post[seed].copy()
                if seed == 44 and full_drift_godas_s44:
                    g_post_final = (g_post_final.astype(np.float64) + full_drift_godas_s44).astype(np.float64)
                g_post_mid = (0.5 * xro_g_pre[seed] + 0.5 * g_post_final + 0.13).astype(np.float32)

                dev_payload = {"truth": soda_truth, "dev_early": s_early, "dev_final": s_final, "dev_mid": s_mid}
                god_payload = {
                    "truth": godas_truth,
                    "dev_early": g_dev_early, "dev_final": g_dev_final, "dev_mid": g_dev_mid,
                    "post_early": g_post_early, "post_final": g_post_final, "post_mid": g_post_mid,
                }
            elif mode == "labels" and constant_labels:
                dev_payload = {
                    "truth": soda_truth,
                    "dev_early": np.full_like(soda_truth, 0.25, dtype=np.float32),
                    "dev_final": np.full_like(soda_truth, 0.25, dtype=np.float32),
                }
                god_payload = {
                    "truth": godas_truth,
                    "dev_early": np.full_like(godas_truth, 0.25, dtype=np.float32),
                    "dev_final": np.full_like(godas_truth, 0.25, dtype=np.float32),
                    "post_early": np.full_like(godas_truth, 0.25, dtype=np.float32),
                    "post_final": np.full_like(godas_truth, 0.25, dtype=np.float32),
                }
            elif mode == "adapter" and cancel_adapter_seeds:
                es = (ad_s_e1, ad_s_e2, -(ad_s_e1 + ad_s_e2))[si]
                eg = (ad_g_e1, ad_g_e2, -(ad_g_e1 + ad_g_e2))[si]
                dev_payload = {
                    "truth": soda_truth,
                    "dev_early": (soda_truth + rng.normal(0.0, sig + 0.05, size=soda_truth.shape)).astype(np.float32),
                    "dev_final": (soda_truth.astype(np.float64) + es).astype(np.float32),
                }
                god_payload = {
                    "truth": godas_truth,
                    "dev_early": (godas_truth + rng.normal(0.0, sig + 0.06, size=godas_truth.shape)).astype(np.float32),
                    "dev_final": (godas_truth.astype(np.float64) + eg).astype(np.float32),
                    "post_early": (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32),
                    "post_final": (godas_truth.astype(np.float64) + eg).astype(np.float32),
                }
            else:
                dev_payload = {
                    "truth": soda_truth,
                    "dev_early": (soda_truth + rng.normal(0.0, sig + 0.05, size=soda_truth.shape)).astype(np.float32),
                    "dev_final": (soda_truth + rng.normal(0.0, sig, size=soda_truth.shape)).astype(np.float32),
                }
                god_payload = {
                    "truth": godas_truth,
                    "dev_early": (godas_truth + rng.normal(0.0, sig + 0.07, size=godas_truth.shape)).astype(np.float32),
                    "dev_final": (godas_truth + rng.normal(0.0, sig + 0.03, size=godas_truth.shape)).astype(np.float32),
                    "post_early": (godas_truth + rng.normal(0.0, sig + 0.04, size=godas_truth.shape)).astype(np.float32),
                    "post_final": (godas_truth + rng.normal(0.0, sig, size=godas_truth.shape)).astype(np.float32),
                }

            dev_p, god_p = rdir / "dev.npz", rdir / "godas.npz"
            np.savez(str(dev_p), **dev_payload)
            np.savez(str(god_p), **god_payload)
            o_sha = {"dev.npz": _sha256_file(dev_p), "godas.npz": _sha256_file(god_p)}
            rj = _make_anchored_run_json(mode, seed, w_sha, o_sha, xro_source_sha[seed], code_sha)
            (rdir / "run.json").write_text(json.dumps(rj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "runs_root": runs_root, "horizon_root": horizon_root, "grid_path": grid_path,
        "xro_s_pre": xro_s_pre, "xro_s_dev": xro_s_dev, "xro_g_pre": xro_g_pre, "xro_g_post": xro_g_post,
    }


class TestStdlibOnlySurface(unittest.TestCase):
    def test_cli_defaults_and_contracts(self) -> None:
        args = sa.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/anchored-v1"))
        self.assertEqual(args.horizon, Path("runs/horizon-v1"))
        self.assertEqual(args.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertEqual(args.out, Path("runs/anchored-scores-v1"))
        self.assertEqual(args.draws, 10000)
        self.assertEqual(args.seed, 20261225)
        self.assertEqual(args.chunk, 500)

        self.assertEqual(sa.MODES, ("full", "labels", "readout", "adapter"))
        self.assertEqual(sa.SEEDS, (42, 43, 44))
        self.assertEqual(len(sa.MULTI_SEED_METHODS), 12)
        self.assertEqual(len(sa.SODA_METHODS), 12)
        self.assertEqual(len(sa.GODAS_METHODS), 14)
        self.assertEqual(len(sa.SODA_PAIRS), 12)
        self.assertEqual(len(sa.GODAS_PAIRS), 16)
        self.assertEqual(len(sa.PRIMARY_PAIRS), 4)
        for note in (sa.POST_VS_DEV_NOTE, sa.EARLY_STEP_NOTE, sa.GODAS_SHORT_BASELINE_NOTE):
            self.assertIsNone(sa._PATHLIKE.search(note))

    def test_json_clean_and_csv_serialization_guards(self) -> None:
        sa.check_json_clean({"ok": list(range(22)), "tag": "godas_full"})
        with self.assertRaises(ValueError):
            sa.check_json_clean({"bad": "X:\\a\\b"})
        with self.assertRaises(ValueError):
            sa.check_json_clean({"bad": "dir/file"})
        with self.assertRaises(ValueError):
            sa.check_json_clean({"years": list(range(23))}, max_list=22)
        with self.assertRaises(ValueError):
            sa.check_json_clean({"nan": float("nan")})
        with self.assertRaises(ValueError):
            sa.check_json_clean({"inf": float("inf")})

        csv_txt = sa._serialize_csv(("a", "b", "c"), [["x", -0.0, float("nan")]], nan_cols=("c",))
        self.assertEqual(csv_txt, "a,b,c\nx,0.0,\n")
        with self.assertRaises(ValueError):
            sa._serialize_csv(("a", "b"), [["x", float("nan")]], nan_cols=())
        with self.assertRaises(ValueError):
            sa._serialize_csv(("a", "b"), [["x", True]])
        with self.assertRaises(ValueError):
            sa._serialize_csv(("a", "b"), [["dir/file", 1]])
        with self.assertRaises(ValueError):
            sa._serialize_csv(("a", "b"), [["only_one"]])

    def test_run_json_aliases_invariants_and_output_safety_stdlib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            for fn in (*sa.REQ_WEIGHTS, *sa.REQ_OUTPUTS):
                (rdir / fn).write_bytes(f"dummy-{fn}".encode("utf-8"))
            w_sha = {fn: _sha256_file(rdir / fn) for fn in sa.REQ_WEIGHTS}
            o_sha = {fn: _sha256_file(rdir / fn) for fn in sa.REQ_OUTPUTS}
            src = {"pre.pt": hashlib.sha256(b"pre-weights").hexdigest(), "run.json": hashlib.sha256(b"src-rj").hexdigest()}
            code_sha = {"train_anchored.py": hashlib.sha256(b"train_anchored.py").hexdigest()}

            # Alias keys (variant, config, epochs/lr/batch_size, flat steps, parameters int,
            # weight_sha256, output_sha256, source_pre_sha256, freeze_proof, train_curves, elapsed)
            # while still enforcing all required formal invariants.
            alias_info: Dict[str, Any] = {
                "schema_version": sa.SCHEMA_VERSION,
                "status": "completed",
                "variant": "adapter",
                "seed": 42,
                "parameters": 529,
                "samples": {"soda_dev_phys_months": 912, "soda_post_phys_months": 1224},
                "config": {
                    "epochs": 10, "lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0, "batch_size": 20,
                    "order_seed": 43, "deterministic": True, "threads": 1,
                    "splits": {k: list(v) for k, v in sa.EXP_SPLITS.items()},
                    "dev_early_step": 40, "dev_final_step": 460, "post_early_step": 50, "post_final_step": 620,
                    "lambda_schedule": list(sa.EXP_LAMBDA_PHYS),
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
                "train_curves": {"dev": [0.5] * 10, "post": [{"obs_mse": 0.3}] * 10},
                "elapsed": {"total": 2.5},
            }
            sv, cmap, p_info = sa.validate_anchored_run_json(alias_info, "adapter", 42, rdir, src)
            self.assertEqual(sv, sa.SCHEMA_VERSION)
            self.assertEqual(cmap, code_sha)
            self.assertEqual(p_info, {"trainable": 529})

            # Alternative update_steps dict with flat keys and nested train_anchored.py total_steps schema.
            alt_cfg = {k: v for k, v in alias_info["config"].items() if not k.endswith("_step")}
            alt_steps = dict(alias_info, config=alt_cfg, update_steps={"dev_early": 40, "dev_total_steps": 460, "post_early": 50, "post_total_steps": 620})
            self.assertEqual(sa.validate_anchored_run_json(alt_steps, "adapter", 42, rdir, src)[2], {"trainable": 529})
            nested_steps = dict(alias_info, config=alt_cfg, steps={"dev": {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
                                                                   "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620}})
            self.assertEqual(sa.validate_anchored_run_json(nested_steps, "adapter", 42, rdir, src)[2], {"trainable": 529})

            # Reject missing required fields, bad steps/params/schema_version/freeze_proof/labels lambda.
            for mut_name, mut in (
                ("no_schema", lambda d: d.pop("schema_version")),
                ("no_proof", lambda d: (d.pop("freeze_proof"), d.__setitem__("weights_saved_before_eval", True))),
                ("no_code", lambda d: d["sha256"].pop("code")),
                ("no_elapsed", lambda d: d.pop("elapsed")),
                ("no_samples", lambda d: d.pop("samples")),
                ("no_splits", lambda d: d["config"].pop("splits")),
                ("no_lambda", lambda d: d["config"].pop("lambda_schedule")),
                ("no_order_seed", lambda d: d["config"].pop("order_seed")),
                ("no_deterministic", lambda d: d["config"].pop("deterministic")),
                ("no_threads", lambda d: d["config"].pop("threads")),
                ("bad_step", lambda d: d["config"].__setitem__("dev_early_step", 41)),
                ("bool_step", lambda d: d["config"].__setitem__("dev_early_step", True)),
                ("bad_params_lt", lambda d: d.__setitem__("parameters", {"trainable": 500, "total": 400})),
                ("bad_frozen", lambda d: d.__setitem__("parameters", {"trainable": 529, "total": 12529, "frozen": 11999})),
                ("adapter_tr_eq_tot", lambda d: d.__setitem__("parameters", {"trainable": 12000, "total": 12000, "frozen": 0})),
            ):
                with self.subTest(mut=mut_name):
                    cand = json.loads(json.dumps(alias_info))
                    mut(cand)
                    with self.assertRaises(ValueError):
                        sa.validate_anchored_run_json(cand, "adapter", 42, rdir, src)

            bad_full_tr = json.loads(json.dumps(alias_info))
            bad_full_tr["variant"] = "full"
            bad_full_tr["parameters"] = {"trainable": 65, "total": 12000, "frozen": 11935}
            with self.assertRaises(ValueError):
                sa.validate_anchored_run_json(bad_full_tr, "full", 42, rdir, src)

            bad_labels_ls = dict(alias_info, variant="labels", samples={"soda_dev_phys_months": None, "soda_post_phys_months": None})
            with self.assertRaises(ValueError):
                sa.validate_anchored_run_json(bad_labels_ls, "labels", 42, rdir, src)

            bad_json = rdir / "nan.json"
            bad_json.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                sa._load_json_strict(bad_json)

            # Output safety stdlib checks.
            with self.assertRaises(ValueError):
                sa._ensure_safe_out(rdir / "results" / "out", rdir)
            existing = rdir / "exists"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                sa._ensure_safe_out(existing, rdir)
            stale = rdir / "fresh.partial"
            stale.mkdir()
            with self.assertRaises(FileExistsError):
                sa._ensure_safe_out(rdir / "fresh", rdir)


class TestMetricsAndCellAveraging(unittest.TestCase):
    def test_exact_metrics_cell_averaging_and_zero_var_truth(self) -> None:
        np = _require_numpy()
        t0 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
        t1 = np.array([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=np.float64)
        p0, p1 = t0 + 1.0, 0.5 * t1 - 2.0
        truth, pred = np.stack([t0, t1], axis=0), np.stack([p0, p1], axis=0)
        m = sa.compute_metrics(pred, truth)

        np.testing.assert_allclose(m["r"], [1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(m["rmse"], [1.0, math.sqrt(6.0)], atol=1e-12)
        np.testing.assert_allclose(m["bias"], [1.0, -2.0], atol=1e-12)
        np.testing.assert_allclose(m["mae"], [1.0, float(np.abs(p1 - t1).mean())], atol=1e-12)
        np.testing.assert_allclose(m["sd_ratio"], [1.0, 0.5], atol=1e-12)

        cell_avg_rmse = float(m["rmse"].mean())
        raw_pooled_rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
        self.assertAlmostEqual(cell_avg_rmse, 0.5 * (1.0 + math.sqrt(6.0)), places=12)
        self.assertNotAlmostEqual(cell_avg_rmse, raw_pooled_rmse, places=2)

        with self.assertRaises(ValueError):
            sa.compute_metrics(pred, np.ones_like(truth))


class TestEndToEndBootstrapAndParity(unittest.TestCase):
    def test_end_to_end_outputs_out_mid_synchronized_bootstrap_and_cli(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root)
            out_dir = root / "anchored_scores"
            draws, seed, chunk = 55, 20261225, 19
            sa.run_scoring(
                camp["runs_root"], camp["horizon_root"], camp["grid_path"],
                out_dir, draws=draws, seed=seed, chunk=chunk, repo_root=root,
            )

            expected_files = {
                "bands.csv", "leads.csv", "member_bands.csv", "member_leads.csv",
                "primary.csv", "paired.csv", "post_vs_dev.csv", "audit.json",
            }
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)

            exp_rows = {
                "bands.csv": 6 * 13 * (12 + 14 + 14),
                "leads.csv": 22 * (12 + 14 + 14),
                "member_bands.csv": 3 * 12 * 3 * 6,
                "member_leads.csv": 3 * 12 * 3 * 22,
                "primary.csv": 4,
                "paired.csv": 6 * (12 + 16 + 16),
                "post_vs_dev.csv": 4 * 6,
            }
            exp_headers = {
                "bands.csv": sa.BANDS_HEADER, "leads.csv": sa.LEADS_HEADER,
                "member_bands.csv": sa.MEMBER_BANDS_HEADER, "member_leads.csv": sa.MEMBER_LEADS_HEADER,
                "primary.csv": sa.PRIMARY_HEADER, "paired.csv": sa.PAIRED_HEADER,
                "post_vs_dev.csv": sa.POST_VS_DEV_HEADER,
            }
            for fn, cnt in exp_rows.items():
                text = (out_dir / fn).read_text(encoding="utf-8")
                self.assertIsNone(sa._PATHLIKE.search(text), fn)
                rows = _read_csv_dicts(out_dir / fn)
                self.assertEqual(len(rows), cnt, fn)
                self.assertEqual(tuple(rows[0].keys()), exp_headers[fn], fn)

            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            sa.check_json_clean(audit, max_list=22)
            self.assertEqual(audit["n_runs"], 12)
            self.assertEqual(audit["schema_version"], sa.SCHEMA_VERSION)
            self.assertEqual(audit["schema_versions"]["anchored"], sa.SCHEMA_VERSION)
            self.assertEqual(audit["parameters_by_mode"]["adapter"], {"trainable": 529, "total": 12529, "frozen": 12000})
            self.assertEqual(audit["parameters_by_mode"]["readout"], {"trainable": 65, "total": 12000, "frozen": 11935})
            self.assertTrue(audit["full_parity"]["all_within_tol"])
            self.assertTrue(audit["bootstrap"]["synchronized_godas"])
            self.assertIn("40 steps", audit["early_step_note"])
            self.assertIn("1972", audit["godas_short_baseline_note"])
            self.assertIn("joint change", audit["post_vs_dev_note"])
            for fn, cnt in exp_rows.items():
                self.assertEqual(audit["csv_files"][fn]["rows"], cnt)

            # Verify CLI main([...]) publishes all 8 files cleanly.
            cli_out = root / "cli_scores"
            cli_buf = io.StringIO()
            with redirect_stdout(cli_buf):
                rc = sa.main([
                    "--runs-root", str(camp["runs_root"]), "--horizon", str(camp["horizon_root"]),
                    "--grid", str(camp["grid_path"]), "--out", str(cli_out),
                    "--draws", "15", "--seed", str(seed), "--chunk", "7",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual({p.name for p in cli_out.iterdir()}, expected_files)
            self.assertIn("wrote 8 files", cli_buf.getvalue())

            # Verify exact out_mid == 0.5 * pre + 0.5 * full_final per seed and ensemble across all 3 datasets,
            # and verify out_mid is distinct from weight-space full_mid.
            datasets, _ = sa.load_all(camp["runs_root"], camp["horizon_root"], camp["grid_path"])
            for ds in ("soda", "godas_short", "godas_full"):
                seeds_d, ens_d = datasets[ds]["seeds"], datasets[ds]["ens"]
                exp_out_mid_seeds = 0.5 * seeds_d["pre"] + 0.5 * seeds_d["full_final"]
                np.testing.assert_allclose(seeds_d["out_mid"], exp_out_mid_seeds, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(ens_d["out_mid"], exp_out_mid_seeds.mean(axis=0), atol=1e-12, rtol=1e-12)
                self.assertGreater(float(np.abs(ens_d["out_mid"] - ens_d["full_mid"]).max()), 0.05)

            # Independent direct-indexing recomputation of bootstrap for paired.csv, primary.csv, and post_vs_dev.csv.
            paired_rows = _read_csv_dicts(out_dir / "paired.csv")
            primary_rows = _read_csv_dicts(out_dir / "primary.csv")
            pvd_rows = _read_csv_dicts(out_dir / "post_vs_dev.csv")
            p_idx = {(r["dataset"], r["band"], r["a"], r["b"]): r for r in paired_rows}
            pr_idx = {(r["a"], r["b"]): r for r in primary_rows}
            pvd_idx = {(r["mode"], r["band"]): r for r in pvd_rows}
            main_sl = dict(sa.BANDS)[sa.MAIN_BAND]

            idx_soda = sa.block_indices(sa.N_SODA_YEARS, 3, draws, seed)
            idx_godas = sa.block_indices(sa.N_GODAS_YEARS, 3, draws, seed)

            for ds, pairs, idx in (
                ("soda", sa.SODA_PAIRS, idx_soda),
                ("godas_short", sa.GODAS_PAIRS, idx_godas),
                ("godas_full", sa.GODAS_PAIRS, idx_godas),
            ):
                truth = datasets[ds]["truth"]
                for bn, sl in sa.BANDS:
                    tsl = truth[sl]
                    for a, b in pairs:
                        pa, pb = datasets[ds]["ens"][a][sl], datasets[ds]["ens"][b][sl]
                        ma, mb = sa.compute_metrics(pa, tsl), sa.compute_metrics(pb, tsl)
                        dr_ref = float(ma["r"].mean() - mb["r"].mean())
                        dm_ref = float(ma["rmse"].mean() - mb["rmse"].mean())
                        b_dr = np.empty(draws, dtype=np.float64)
                        b_dm = np.empty(draws, dtype=np.float64)
                        for d in range(draws):
                            sel = idx[d]
                            mad = sa.compute_metrics(pa[:, :, sel], tsl[:, :, sel])
                            mbd = sa.compute_metrics(pb[:, :, sel], tsl[:, :, sel])
                            b_dr[d] = float(mad["r"].mean() - mbd["r"].mean())
                            b_dm[d] = float(mad["rmse"].mean() - mbd["rmse"].mean())
                        rl_ref, rh_ref = (float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                        ml_ref, mh_ref = (float(x) for x in np.percentile(b_dm, [2.5, 97.5]))
                        row = p_idx[(ds, bn, a, b)]
                        self.assertAlmostEqual(float(row["delta_r"]), dr_ref, places=12)
                        self.assertAlmostEqual(float(row["r_low"]), rl_ref, places=12)
                        self.assertAlmostEqual(float(row["r_high"]), rh_ref, places=12)
                        self.assertAlmostEqual(float(row["delta_rmse"]), dm_ref, places=12)
                        self.assertAlmostEqual(float(row["rmse_low"]), ml_ref, places=12)
                        self.assertAlmostEqual(float(row["rmse_high"]), mh_ref, places=12)
                        if not (ds == "godas_full" and bn == sa.MAIN_BAND and (a, b) in sa.PRIMARY_PAIRS):
                            for col in ("sim_family_size", "sim_half_width", "sim_low", "sim_high"):
                                self.assertEqual(row[col], "")

            # Independent simultaneous 95% CI & bit-for-bit match between primary.csv and paired.csv.
            gf_truth_m = datasets["godas_full"]["truth"][main_sl]
            pt_ref = np.array([
                float(sa.compute_metrics(datasets["godas_full"]["ens"][a][main_sl], gf_truth_m)["rmse"].mean()
                      - sa.compute_metrics(datasets["godas_full"]["ens"][b][main_sl], gf_truth_m)["rmse"].mean())
                for a, b in sa.PRIMARY_PAIRS
            ], dtype=np.float64)
            bt_ref = np.empty((draws, len(sa.PRIMARY_PAIRS)), dtype=np.float64)
            for j, (a, b) in enumerate(sa.PRIMARY_PAIRS):
                pa, pb = datasets["godas_full"]["ens"][a][main_sl], datasets["godas_full"]["ens"][b][main_sl]
                for d in range(draws):
                    sel = idx_godas[d]
                    bt_ref[d, j] = float(
                        sa.compute_metrics(pa[:, :, sel], gf_truth_m[:, :, sel])["rmse"].mean()
                        - sa.compute_metrics(pb[:, :, sel], gf_truth_m[:, :, sel])["rmse"].mean()
                    )
            hw_ref = float(np.percentile(np.max(np.abs(bt_ref - pt_ref[None, :]), axis=1), 95.0))
            for j, (a, b) in enumerate(sa.PRIMARY_PAIRS):
                pr_row = pr_idx[(a, b)]
                pa_row = p_idx[("godas_full", sa.MAIN_BAND, a, b)]
                # Exact bit-for-bit string equality between primary.csv and paired.csv.
                self.assertEqual(pr_row["delta"], pa_row["delta_rmse"])
                self.assertEqual(pr_row["ci_low"], pa_row["rmse_low"])
                self.assertEqual(pr_row["ci_high"], pa_row["rmse_high"])
                self.assertEqual(pr_row["sim_family_size"], pa_row["sim_family_size"])
                self.assertEqual(pr_row["sim_half_width"], pa_row["sim_half_width"])
                self.assertEqual(pr_row["sim_low"], pa_row["sim_low"])
                self.assertEqual(pr_row["sim_high"], pa_row["sim_high"])
                self.assertEqual(int(pr_row["sim_family_size"]), 4)
                self.assertAlmostEqual(float(pr_row["sim_half_width"]), hw_ref, places=12)
                self.assertAlmostEqual(float(pr_row["sim_low"]), float(pt_ref[j]) - hw_ref, places=12)
                self.assertAlmostEqual(float(pr_row["sim_high"]), float(pt_ref[j]) + hw_ref, places=12)
                # Verify per-seed deltas (single-seed b for 3-seed methods, ensemble b for old/ham).
                for si, sd in enumerate(sa.SEEDS):
                    ra = float(sa.compute_metrics(datasets["godas_full"]["seeds"][a][si, main_sl], gf_truth_m)["rmse"].mean())
                    if b in datasets["godas_full"]["seeds"]:
                        rb = float(sa.compute_metrics(datasets["godas_full"]["seeds"][b][si, main_sl], gf_truth_m)["rmse"].mean())
                    else:
                        rb = float(sa.compute_metrics(datasets["godas_full"]["ens"][b][main_sl], gf_truth_m)["rmse"].mean())
                    self.assertAlmostEqual(float(pr_row[f"seed{sd}_delta"]), ra - rb, places=12)

            # Independent verification of post_vs_dev.csv synchronized on exact same 34 GODAS years.
            g_truth = datasets["godas_full"]["truth"]
            for mode in sa.MODES:
                mf = f"{mode}_final"
                for bn, sl in sa.BANDS:
                    tsl = g_truth[sl]
                    pa = datasets["godas_full"]["ens"][mf][sl]
                    pb = datasets["godas_short"]["ens"][mf][sl]
                    ma, mb = sa.compute_metrics(pa, tsl), sa.compute_metrics(pb, tsl)
                    b_dr = np.empty(draws, dtype=np.float64)
                    b_dm = np.empty(draws, dtype=np.float64)
                    for d in range(draws):
                        sel = idx_godas[d]
                        mad = sa.compute_metrics(pa[:, :, sel], tsl[:, :, sel])
                        mbd = sa.compute_metrics(pb[:, :, sel], tsl[:, :, sel])
                        b_dr[d] = float(mad["r"].mean() - mbd["r"].mean())
                        b_dm[d] = float(mad["rmse"].mean() - mbd["rmse"].mean())
                    row = pvd_idx[(mode, bn)]
                    self.assertEqual(row["dataset"], "godas")
                    self.assertEqual(row["a_branch"], "post")
                    self.assertEqual(row["b_branch"], "dev")
                    self.assertEqual(int(row["a_steps"]), 620)
                    self.assertEqual(int(row["b_steps"]), 460)
                    self.assertEqual(int(row["n_years"]), 34)
                    self.assertAlmostEqual(float(row["delta_r"]), float(ma["r"].mean() - mb["r"].mean()), places=12)
                    self.assertAlmostEqual(float(row["r_low"]), float(np.percentile(b_dr, 2.5)), places=12)
                    self.assertAlmostEqual(float(row["r_high"]), float(np.percentile(b_dr, 97.5)), places=12)
                    self.assertAlmostEqual(float(row["delta_rmse"]), float(ma["rmse"].mean() - mb["rmse"].mean()), places=12)
                    self.assertAlmostEqual(float(row["rmse_low"]), float(np.percentile(b_dm, 2.5)), places=12)
                    self.assertAlmostEqual(float(row["rmse_high"]), float(np.percentile(b_dm, 97.5)), places=12)

            # Output safety runtime checks & .partial cleanup on injected publish error.
            with self.assertRaises(FileExistsError):
                sa.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], out_dir, draws=10, chunk=5, repo_root=root)
            stale = root / "fresh_out.partial"
            stale.mkdir()
            with self.assertRaises(FileExistsError):
                sa.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], root / "fresh_out", draws=10, chunk=5, repo_root=root)
            with self.assertRaises(ValueError):
                sa.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], root / "results" / "out", draws=10, chunk=5, repo_root=root)

            fail_out = root / "fail_cleanup"
            orig_check = sa.check_json_clean

            def _boom(*args: Any, **kwargs: Any) -> None:
                if args and isinstance(args[0], dict) and "csv_files" in args[0]:
                    raise RuntimeError("injected publish failure")
                orig_check(*args, **kwargs)

            sa.check_json_clean = _boom  # type: ignore[assignment]
            try:
                with self.assertRaises(RuntimeError):
                    sa.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], fail_out, draws=10, chunk=5, repo_root=root)
            finally:
                sa.check_json_clean = orig_check  # type: ignore[assignment]
            self.assertFalse(fail_out.exists())
            self.assertFalse(fail_out.with_name(fail_out.name + ".partial").exists())

    def test_seed_averaging_before_metrics(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, cancel_adapter_seeds=True)
            out_dir = root / "scores_cancel"
            sa.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], out_dir, draws=20, chunk=10, repo_root=root)
            bands = _read_csv_dicts(out_dir / "bands.csv")
            mbands = _read_csv_dicts(out_dir / "member_bands.csv")
            for ds in ("soda", "godas_short", "godas_full"):
                ens_row = [r for r in bands if r["dataset"] == ds and r["band"] == "13-23" and r["season"] == "ALL" and r["method"] == "adapter_final"]
                self.assertEqual(len(ens_row), 1)
                self.assertAlmostEqual(float(ens_row[0]["rmse"]), 0.0, places=5)
                seed_rmses = [float(r["rmse"]) for r in mbands if r["dataset"] == ds and r["band"] == "13-23" and r["method"] == "adapter_final"]
                self.assertEqual(len(seed_rmses), 3)
                self.assertGreater(sum(seed_rmses) / 3.0, 0.35)

    def test_strict_full_parity_passes_within_tol_and_fails_hard_above_tol(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp_ok = _build_synthetic_campaign(root, full_drift_soda_s43=1.0e-5, full_drift_godas_s44=1.5e-5)
            out_ok = root / "scores_ok"
            sa.run_scoring(camp_ok["runs_root"], camp_ok["horizon_root"], camp_ok["grid_path"], out_ok, draws=15, chunk=8, repo_root=root)
            audit = json.loads((out_ok / "audit.json").read_text(encoding="utf-8"))
            fp = audit["full_parity"]
            self.assertTrue(fp["all_within_tol"])
            self.assertTrue(fp["soda"]["S43"]["within_tol"])
            self.assertGreater(fp["soda"]["S43"]["max_abs_diff"], 8.0e-6)
            self.assertLessEqual(fp["soda"]["S43"]["max_abs_diff"], sa.FULL_PARITY_TOL)
            self.assertTrue(fp["godas"]["S44"]["within_tol"])
            self.assertGreater(fp["godas"]["S44"]["max_abs_diff"], 1.2e-5)
            self.assertLessEqual(fp["godas"]["S44"]["max_abs_diff"], sa.FULL_PARITY_TOL)

        # Exceeding 2e-5 on SODA raises ValueError.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp_bad_s = _build_synthetic_campaign(root, full_drift_soda_s43=3.0e-5)
            with self.assertRaises(ValueError):
                sa.load_all(camp_bad_s["runs_root"], camp_bad_s["horizon_root"], camp_bad_s["grid_path"])

        # Exceeding 2e-5 on GODAS raises ValueError.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp_bad_g = _build_synthetic_campaign(root, full_drift_godas_s44=3.0e-5)
            with self.assertRaises(ValueError):
                sa.load_all(camp_bad_g["runs_root"], camp_bad_g["horizon_root"], camp_bad_g["grid_path"])

    def test_constant_forecast_blanks_r_preserves_rmse_and_boot_guard(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, constant_labels=True)
            out_dir = root / "scores_const"
            sa.run_scoring(camp["runs_root"], camp["horizon_root"], camp["grid_path"], out_dir, draws=20, chunk=10, repo_root=root)

            bands = _read_csv_dicts(out_dir / "bands.csv")
            lbl_b = [r for r in bands if r["method"] in ("labels_early", "labels_final")]
            self.assertTrue(len(lbl_b) > 0)
            for r in lbl_b:
                self.assertEqual(r["r"], "")
                self.assertTrue(math.isfinite(float(r["rmse"])))
                self.assertAlmostEqual(float(r["sd_ratio"]), 0.0, places=12)

            paired = _read_csv_dicts(out_dir / "paired.csv")
            lp = [r for r in paired if r["a"].startswith("labels_") or r["b"].startswith("labels_")]
            self.assertEqual(len(lp), 3 * 6 * 2)
            for r in lp:
                self.assertEqual(r["delta_r"], "")
                self.assertEqual(r["r_low"], "")
                self.assertEqual(r["r_high"], "")
                self.assertTrue(math.isfinite(float(r["delta_rmse"])))
                self.assertTrue(math.isfinite(float(r["rmse_low"])))
                self.assertTrue(math.isfinite(float(r["rmse_high"])))

            pvd = [r for r in _read_csv_dicts(out_dir / "post_vs_dev.csv") if r["mode"] == "labels"]
            self.assertEqual(len(pvd), 6)
            for r in pvd:
                self.assertEqual(r["delta_r"], "")
                self.assertEqual(r["r_low"], "")
                self.assertEqual(r["r_high"], "")
                self.assertTrue(math.isfinite(float(r["delta_rmse"])))

            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            for ds in ("soda", "godas_short", "godas_full"):
                self.assertEqual(audit["undefined_r_cells"][ds]["labels_final"], 264)
                self.assertEqual(audit["undefined_r_seed_cells"][ds]["labels_final"], 264 * 3)

        rng = np.random.RandomState(5)
        t = rng.normal(0.0, 1.0, size=(2, 12, 23))
        bad_idx = np.zeros((3, 23), dtype=np.intp)
        with self.assertRaises(ValueError):
            sa.boot_band_stats({"a": t + 0.1}, t, bad_idx, (("b", slice(0, 2)),), chunk=3, need_r=True)


class TestCorruptionAndRejectionCases(unittest.TestCase):
    def test_all_corruption_cases_rejected(self) -> None:
        np = _require_numpy()
        cases = [
            "smoke_true", "status_running", "synthetic_true", "error_non_null", "failed_json",
            "missing_mode_dir", "extra_top_dir", "smoke_as_file", "logs_as_file", "missing_seed_dir", "extra_seed_dir",
            "wrong_epochs", "wrong_lr", "wrong_weight_decay", "wrong_grad_clip", "wrong_batch_size",
            "wrong_order_seed", "deterministic_false", "wrong_threads", "wrong_splits",
            "stripped_lambda_schedule", "stripped_splits", "stripped_sha256_code", "stripped_elapsed_seconds",
            "stripped_samples", "stripped_order_seed", "stripped_deterministic", "stripped_threads",
            "wrong_lambda_labels", "wrong_lambda_nonlabels", "wrong_samples_labels", "wrong_samples_nonlabels",
            "wrong_early_step", "wrong_total_steps", "wrong_steps_per_epoch", "wrong_early_epoch", "wrong_early_steps_hp", "missing_steps",
            "zero_trainable_params", "inconsistent_params_across_seeds", "wrong_frozen_count",
            "full_trainable_lt_total", "adapter_trainable_eq_total",
            "wrong_adapter_init_seed_adapter", "wrong_adapter_init_seed_non_adapter",
            "wrong_distill_mse_none_on_full", "wrong_distill_mse_float_on_labels",
            "wrong_source_xro_sha", "wrong_output_keys",
            "missing_freeze_proof", "weights_saved_false", "weights_unchanged_false", "godas_opened_false",
            "reversed_monotonic_timestamps", "stripped_proof_timestamp", "partial_proof_weight_sha",
            "partial_weight_sha", "partial_output_sha", "tampered_weight_sha", "tampered_output_sha",
            "tampered_source_pre_sha", "tampered_source_run_json_sha", "missing_source_sha",
            "empty_code_sha", "inconsistent_code_sha", "wrong_schema_version",
            "bad_losses_len", "negative_loss", "bad_elapsed_negative",
            "dev_mid_in_non_full", "post_in_dev_npz", "mid_in_non_full_godas",
            "missing_dev_mid_in_full", "missing_post_mid_in_full", "wrong_npz_shape", "nan_in_npz", "int_dtype_in_npz",
            "soda_truth_mismatch", "godas_truth_mismatch", "grid_truth_mismatch", "zero_variance_truth",
            "horizon_smoke_true", "horizon_failed_json", "horizon_tampered_output",
            "horizon_missing_xro_pre_pt", "horizon_truth_mismatch",
        ]
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    camp = _build_synthetic_campaign(root)
                    runs_root, horizon_root, grid_path = camp["runs_root"], camp["horizon_root"], camp["grid_path"]
                    rdir = runs_root / "adapter" / "S42"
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

                    if case == "smoke_true":
                        info["smoke"] = True; _save_rj()
                    elif case == "status_running":
                        info["status"] = "running"; _save_rj()
                    elif case == "synthetic_true":
                        info["synthetic"] = True; _save_rj()
                    elif case == "error_non_null":
                        info["error"] = "oom"; _save_rj()
                    elif case == "failed_json":
                        (rdir / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                    elif case == "missing_mode_dir":
                        shutil.rmtree(str(runs_root / "readout"))
                    elif case == "extra_top_dir":
                        (runs_root / "unexpected").mkdir()
                    elif case == "smoke_as_file":
                        shutil.rmtree(str(runs_root / "smoke"))
                        (runs_root / "smoke").write_text("file", encoding="utf-8")
                    elif case == "logs_as_file":
                        shutil.rmtree(str(runs_root / "logs"))
                        (runs_root / "logs").write_text("file", encoding="utf-8")
                    elif case == "missing_seed_dir":
                        shutil.rmtree(str(runs_root / "adapter" / "S44"))
                    elif case == "extra_seed_dir":
                        (runs_root / "adapter" / "S45").mkdir()
                    elif case == "wrong_epochs":
                        info["hyperparams"]["ft_epochs"] = 8; _save_rj()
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
                        info["hyperparams"]["threads"] = 4; _save_rj()
                    elif case == "wrong_splits":
                        info["hyperparams"]["splits"]["godas_eval"] = [1, 36]; _save_rj()
                    elif case == "stripped_lambda_schedule":
                        info["hyperparams"].pop("lambda_schedule"); _save_rj()
                    elif case == "stripped_splits":
                        info["hyperparams"].pop("splits"); _save_rj()
                    elif case == "stripped_sha256_code":
                        info["sha256"].pop("code"); _save_rj()
                    elif case == "stripped_elapsed_seconds":
                        info.pop("elapsed_seconds"); _save_rj()
                    elif case == "stripped_samples":
                        info.pop("samples"); _save_rj()
                    elif case == "stripped_order_seed":
                        info["hyperparams"].pop("order_seed"); _save_rj()
                    elif case == "stripped_deterministic":
                        info["hyperparams"].pop("deterministic"); _save_rj()
                    elif case == "stripped_threads":
                        info["hyperparams"].pop("threads"); _save_rj()
                    elif case == "wrong_lambda_labels":
                        lrj = runs_root / "labels" / "S42" / "run.json"
                        linfo = json.loads(lrj.read_text(encoding="utf-8"))
                        linfo["hyperparams"]["lambda_schedule"]["dev"][0] = 0.5
                        _save_rj(lrj, linfo)
                    elif case == "wrong_lambda_nonlabels":
                        info["hyperparams"]["lambda_schedule"]["post"][0] = 0.0; _save_rj()
                    elif case == "wrong_samples_labels":
                        lrj = runs_root / "labels" / "S42" / "run.json"
                        linfo = json.loads(lrj.read_text(encoding="utf-8"))
                        linfo["samples"]["soda_dev_phys_months"] = 912
                        _save_rj(lrj, linfo)
                    elif case == "wrong_samples_nonlabels":
                        info["samples"]["soda_post_phys_months"] = 912; _save_rj()
                    elif case == "wrong_early_step":
                        info["steps"]["post"]["early_step"] = 51; _save_rj()
                    elif case == "wrong_total_steps":
                        info["steps"]["dev"]["total_steps"] = 450; _save_rj()
                    elif case == "wrong_steps_per_epoch":
                        info["steps"]["post"]["steps_per_epoch"] = 61; _save_rj()
                    elif case == "wrong_early_epoch":
                        info["steps"]["dev"]["early_epoch"] = 2; _save_rj()
                    elif case == "wrong_early_steps_hp":
                        info["hyperparams"]["early_steps"]["dev"] = 41; _save_rj()
                    elif case == "missing_steps":
                        info.pop("steps"); _save_rj()
                    elif case == "zero_trainable_params":
                        info["parameters"]["trainable"] = 0; info["parameters"]["frozen"] = info["parameters"]["total"]; _save_rj()
                    elif case == "inconsistent_params_across_seeds":
                        info["parameters"]["trainable"] = 530; info["parameters"]["frozen"] = info["parameters"]["total"] - 530; _save_rj()
                    elif case == "wrong_frozen_count":
                        info["parameters"]["frozen"] = 11999; _save_rj()
                    elif case == "full_trainable_lt_total":
                        frj = runs_root / "full" / "S42" / "run.json"
                        finfo = json.loads(frj.read_text(encoding="utf-8"))
                        finfo["parameters"] = {"total": 12000, "trainable": 11999, "frozen": 1}
                        _save_rj(frj, finfo)
                    elif case == "adapter_trainable_eq_total":
                        info["parameters"] = {"total": 12529, "trainable": 12529, "frozen": 0}; _save_rj()
                    elif case == "wrong_adapter_init_seed_adapter":
                        info["hyperparams"]["adapter_init_seed"] = 999; _save_rj()
                    elif case == "wrong_adapter_init_seed_non_adapter":
                        frj = runs_root / "full" / "S42" / "run.json"
                        finfo = json.loads(frj.read_text(encoding="utf-8"))
                        finfo["hyperparams"]["adapter_init_seed"] = 62
                        _save_rj(frj, finfo)
                    elif case == "wrong_distill_mse_none_on_full":
                        frj = runs_root / "full" / "S42" / "run.json"
                        finfo = json.loads(frj.read_text(encoding="utf-8"))
                        finfo["epoch_losses"]["dev"][0]["distill_mse"] = None
                        _save_rj(frj, finfo)
                    elif case == "wrong_distill_mse_float_on_labels":
                        lrj = runs_root / "labels" / "S42" / "run.json"
                        linfo = json.loads(lrj.read_text(encoding="utf-8"))
                        linfo["epoch_losses"]["post"][0]["distill_mse"] = 0.05
                        _save_rj(lrj, linfo)
                    elif case == "wrong_source_xro_sha":
                        info["source_xro"]["pre_pt_sha256"] = "0" * 64; _save_rj()
                    elif case == "wrong_output_keys":
                        info["output_keys"]["dev.npz"].append("dev_mid"); _save_rj()
                    elif case == "missing_freeze_proof":
                        info.pop("save_before_eval_proof"); _save_rj()
                    elif case == "weights_saved_false":
                        info["save_before_eval_proof"]["weights_saved_before_eval"] = False; _save_rj()
                    elif case == "weights_unchanged_false":
                        info["save_before_eval_proof"]["weights_unchanged_after_eval"] = False; _save_rj()
                    elif case == "godas_opened_false":
                        info["save_before_eval_proof"]["godas_opened"] = False; _save_rj()
                    elif case == "reversed_monotonic_timestamps":
                        info["save_before_eval_proof"]["godas_opened_at_monotonic"] = 99.0; _save_rj()
                    elif case == "stripped_proof_timestamp":
                        info["save_before_eval_proof"].pop("dev_eval_started_at_monotonic"); _save_rj()
                    elif case == "partial_proof_weight_sha":
                        info["save_before_eval_proof"]["pre_eval_weight_sha256"].pop("post_final.pt"); _save_rj()
                    elif case == "partial_weight_sha":
                        info["sha256"]["weights"].pop("dev_early.pt"); _save_rj()
                    elif case == "partial_output_sha":
                        info["sha256"]["outputs"].pop("godas.npz"); _save_rj()
                    elif case == "tampered_weight_sha":
                        (rdir / "dev_final.pt").write_bytes(b"corrupted-weight")
                    elif case == "tampered_output_sha":
                        (rdir / "godas.npz").write_bytes(b"corrupted-output")
                    elif case == "tampered_source_pre_sha":
                        info["sha256"]["source"]["pre.pt"] = "0" * 64; _save_rj()
                    elif case == "tampered_source_run_json_sha":
                        info["sha256"]["source"]["run.json"] = "0" * 64; _save_rj()
                    elif case == "missing_source_sha":
                        info["sha256"].pop("source"); _save_rj()
                    elif case == "empty_code_sha":
                        info["sha256"]["code"] = {}; _save_rj()
                    elif case == "inconsistent_code_sha":
                        info["sha256"]["code"]["train_anchored.py"] = "a" * 64; _save_rj()
                    elif case == "wrong_schema_version":
                        info["schema_version"] = "anchored_v2"; _save_rj()
                    elif case == "bad_losses_len":
                        info["epoch_losses"]["dev"] = info["epoch_losses"]["dev"][:9]; _save_rj()
                    elif case == "negative_loss":
                        info["epoch_losses"]["post"][0]["loss"] = -0.01; _save_rj()
                    elif case == "bad_elapsed_negative":
                        info["elapsed_seconds"]["dev"] = -1.0; _save_rj()
                    elif case == "dev_mid_in_non_full":
                        _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("dev_mid", a["dev_final"].copy()))
                    elif case == "post_in_dev_npz":
                        _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("post_final", a["dev_final"].copy()))
                    elif case == "mid_in_non_full_godas":
                        _resave_npz(rdir, "godas.npz", lambda a: a.__setitem__("post_mid", a["post_final"].copy()))
                    elif case == "missing_dev_mid_in_full":
                        _resave_npz(runs_root / "full" / "S42", "dev.npz", lambda a: a.pop("dev_mid"))
                    elif case == "missing_post_mid_in_full":
                        _resave_npz(runs_root / "full" / "S42", "godas.npz", lambda a: a.pop("post_mid"))
                    elif case == "wrong_npz_shape":
                        _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("dev_final", a["dev_final"][:21]))
                    elif case == "nan_in_npz":
                        _resave_npz(rdir, "godas.npz", lambda a: a["post_final"].__setitem__((0, 0, 0), np.nan))
                    elif case == "int_dtype_in_npz":
                        _resave_npz(rdir, "dev.npz", lambda a: a.__setitem__("dev_final", np.zeros_like(a["dev_final"], dtype=np.int32)))
                    elif case == "soda_truth_mismatch":
                        _resave_npz(rdir, "dev.npz", lambda a: a["truth"].__setitem__((0, 0, 0), a["truth"][0, 0, 0] + 0.01))
                    elif case == "godas_truth_mismatch":
                        _resave_npz(rdir, "godas.npz", lambda a: a["truth"].__setitem__((0, 0, 0), a["truth"][0, 0, 0] + 0.01))
                    elif case == "grid_truth_mismatch":
                        with np.load(str(grid_path), allow_pickle=False) as z:
                            ga = {k: z[k].copy() for k in z.files}
                        ga["truth"][1, 0, 0] += 0.01
                        np.savez(str(grid_path), **ga)
                    elif case == "zero_variance_truth":
                        with np.load(str(grid_path), allow_pickle=False) as z:
                            ga = {k: z[k].copy() for k in z.files}
                        ga["truth"][1, 0, :] = 1.0
                        np.savez(str(grid_path), **ga)
                    elif case == "horizon_smoke_true":
                        hrj = horizon_root / "both" / "S42" / "run.json"
                        hinfo = json.loads(hrj.read_text(encoding="utf-8"))
                        hinfo["smoke"] = True
                        _save_rj(hrj, hinfo)
                    elif case == "horizon_failed_json":
                        (horizon_root / "xro" / "S42" / "failed.json").write_text('{"status":"failed"}\n', encoding="utf-8")
                    elif case == "horizon_tampered_output":
                        (horizon_root / "xro" / "S42" / "dev.npz").write_bytes(b"corrupted-horizon")
                    elif case == "horizon_missing_xro_pre_pt":
                        (horizon_root / "xro" / "S42" / "pre.pt").unlink()
                    elif case == "horizon_truth_mismatch":
                        _resave_npz(horizon_root / "both" / "S42", "godas.npz", lambda a: a["truth"].__setitem__((0, 0, 0), a["truth"][0, 0, 0] + 0.01))

                    with self.assertRaises(ValueError, msg=f"case {case} was not rejected"):
                        sa.load_all(runs_root, horizon_root, grid_path)


if __name__ == "__main__":
    unittest.main()
