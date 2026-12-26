"""Unit and integration tests for ocean.score."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Optional
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
    score_mod = None
else:
    from ocean import score as score_mod


def _reject_nonfinite_json_constant(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant encountered: {token}")


def _make_orthogonal_obs_and_noise(
    seed: int = 101,
    n_years: int = 34,
    n_seasons: int = 12,
    n_leads: int = 22,
    unit_obs: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """Create lead-consistent obs cube and per-cell orthogonal unit noise."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n_years, n_seasons))
    if unit_obs:
        means = np.mean(base, axis=0, keepdims=True)
        sds = np.std(base, axis=0, ddof=0, keepdims=True)
        base = (base - means) / sds
    else:
        season_scales = np.linspace(0.7, 1.4, n_seasons)[None, :]
        season_shifts = np.linspace(-0.2, 0.25, n_seasons)[None, :]
        base = base * season_scales + season_shifts

    obs = np.broadcast_to(base[:, :, None], (n_years, n_seasons, n_leads)).copy()
    obs_mean = np.mean(obs, axis=0)
    obs_sd = np.std(obs, axis=0, ddof=0)
    u = (obs - obs_mean[None, :, :]) / obs_sd[None, :, :]

    raw_noise = rng.standard_normal((n_years, n_seasons, n_leads))
    raw_noise = raw_noise - np.mean(raw_noise, axis=0, keepdims=True)
    proj = np.mean(raw_noise * u, axis=0, keepdims=True)
    orth = raw_noise - proj * u
    orth = orth / np.std(orth, axis=0, ddof=0, keepdims=True)
    return obs, obs_mean, obs_sd, orth


def _pred_from_alpha(
    obs_mean: Any,
    obs_sd: Any,
    obs: Any,
    orth: Any,
    alpha: Any,
) -> Any:
    """Build cube with exact per-cell r == alpha and rmse == obs_sd * sqrt(2*(1-alpha))."""
    u = (obs - obs_mean[None, :, :]) / obs_sd[None, :, :]
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim == 0:
        a = np.full(obs_mean.shape, float(a), dtype=np.float64)
    beta = np.sqrt(np.maximum(1.0 - a * a, 0.0))
    return obs_mean[None, :, :] + obs_sd[None, :, :] * (
        a[None, :, :] * u + beta[None, :, :] * orth
    )


def _seeded_from_ensemble(ensemble: Any, spread_scale: float = 0.05, seed: int = 7) -> Any:
    """Create 5 zero-sum-perturbation seeds whose exact mean equals ensemble."""
    rng = np.random.default_rng(seed)
    pert = rng.standard_normal((5,) + ensemble.shape) * spread_scale
    pert = pert - np.mean(pert, axis=0, keepdims=True)
    return ensemble[None, :, :, :] + pert


def _make_dev_truth(seed: int = 202) -> Any:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((23, 12)) * np.linspace(0.8, 1.3, 12)[None, :]
    return np.broadcast_to(base[:, :, None], (23, 12, 22)).astype(np.float64).copy()


def _write_synthetic_run(
    root: Path,
    *,
    primary: str = "B",
    static_required: bool = False,
    truth: Any,
    ham: Any,
    seeded_cubes: dict[str, Any],
    dev_truth: Optional[Any] = None,
    include_s_in_npz: Optional[bool] = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "selection.json").write_text(
        json.dumps({"primary": primary, "static_required": static_required}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    if dev_truth is None:
        dev_truth = _make_dev_truth()

    dev_models = list(score_mod.seeded_model_names(static_required))
    for model in dev_models:
        for s_id in score_mod.SEEDS:
            dev_dir = root / "dev" / model / str(s_id)
            dev_dir.mkdir(parents=True, exist_ok=True)
            np.savez(dev_dir / "dev.npz", truth=dev_truth)

    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"truth": truth, "Ham": ham}
    for key in ("A", "B", "C", "Hu"):
        payload[key] = seeded_cubes[key]
    want_s = static_required if include_s_in_npz is None else include_s_in_npz
    if want_s and "S" in seeded_cubes:
        payload["S"] = seeded_cubes["S"]
    np.savez(eval_dir / "predictions.npz", **payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_frozen_metadata(
    root: Path,
    *,
    primary: str,
    static_required: bool,
) -> dict[str, Any]:
    """Create dev_summary.csv, freeze.json, and eval/summary.json matching ocean.evaluate."""
    active_models = list(score_mod.seeded_model_names(static_required))
    seeds = list(score_mod.SEEDS)

    dev_summary_path = root / "dev_summary.csv"
    dev_summary_path.write_text("model,epoch,step,rmse\n", encoding="utf-8")

    sel_sha = _sha256_file(root / "selection.json")
    dev_csv_sha = _sha256_file(dev_summary_path)
    dummy_sha = "a" * 64

    chosen = {
        model: {"epoch": 4, "step": 24, "rmse": 0.5}
        for model in active_models
    }
    refit = {
        model: {
            str(s_id): {
                "epoch": 4,
                "step": 24,
                "model_path": f"refit/{model}/{s_id}/model.pt",
                "model_sha256": dummy_sha,
                "done_path": f"refit/{model}/{s_id}/done.json",
                "done_sha256": dummy_sha,
                "selection_sha256": sel_sha,
                "dev_done_sha256": dummy_sha,
                "dev_npz_sha256": _sha256_file(
                    root / "dev" / model / str(s_id) / "dev.npz"
                ),
                "pre_sha256": dummy_sha,
            }
            for s_id in seeds
        }
        for model in active_models
    }
    freeze = {
        "version": 1,
        "primary": primary,
        "static_required": static_required,
        "models": active_models,
        "seeds": seeds,
        "chosen": chosen,
        "selection": {"path": "selection.json", "sha256": sel_sha},
        "dev_summary": {"path": "dev_summary.csv", "sha256": dev_csv_sha},
        "refit": refit,
        "code": {"ocean/score.py": dummy_sha},
    }
    freeze_path = root / "freeze.json"
    freeze_path.write_text(
        json.dumps(freeze, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    pred_path = root / "eval" / "predictions.npz"
    with np.load(pred_path, allow_pickle=False) as npz:
        shapes = {key: list(npz[key].shape) for key in npz.files}

    freeze_sha = _sha256_file(freeze_path)
    pred_sha = _sha256_file(pred_path)
    summary = {
        "predictions_path": "eval/predictions.npz",
        "predictions_sha256": pred_sha,
        "freeze_path": "freeze.json",
        "freeze_sha256": freeze_sha,
        "primary": primary,
        "static_required": static_required,
        "models": active_models,
        "seeds": seeds,
        "shapes": shapes,
        "ham_check": {
            "tolerance": 2e-6,
            "max_abs_diff": 0.0,
            "cells_checked": 264,
            "rmse_tolerance": 2e-6,
            "rmse_max_abs_diff": 0.0,
            "rmse_cells_checked": 264,
            "passed": True,
        },
        "metrics": {},
    }
    summary_path = root / "eval" / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {"freeze": freeze, "summary": summary}


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    return header, rows


class TestOceanScore(unittest.TestCase):
    """Comprehensive tests for ocean.score."""

    def setUp(self) -> None:
        if np is None or score_mod is None:
            raise unittest.SkipTest("numpy is required")

    def _build_default_cubes(
        self,
        *,
        alpha_a: Any = 0.72,
        alpha_b: Any = 0.84,
        alpha_c: Any = 0.70,
        alpha_hu: Any = 0.60,
        alpha_ham: Any = 0.58,
        alpha_s: Any = 0.76,
        unit_obs: bool = False,
        include_s: bool = False,
    ) -> tuple[Any, Any, dict[str, Any]]:
        obs, obs_mean, obs_sd, orth = _make_orthogonal_obs_and_noise(
            seed=303, unit_obs=unit_obs
        )
        ham = _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_ham)
        seeded: dict[str, Any] = {
            "A": _seeded_from_ensemble(
                _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_a), seed=11
            ),
            "B": _seeded_from_ensemble(
                _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_b), seed=12
            ),
            "C": _seeded_from_ensemble(
                _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_c), seed=13
            ),
            "Hu": _seeded_from_ensemble(
                _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_hu), seed=14
            ),
        }
        if include_s:
            seeded["S"] = _seeded_from_ensemble(
                _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_s), seed=15
            )
        return obs, ham, seeded

    def test_ensemble_mean_exact_bitwise_identity_and_nonfinite_safety(self) -> None:
        rng = np.random.default_rng(808)
        special = np.array(
            [1.1, 0.3, 0.1, 0.7, -1.1, 0.0, 1e-300, 1e308, -1e308],
            dtype=np.float64,
        )
        normals = rng.standard_normal(1000).astype(np.float64)
        base = np.concatenate([special, normals])
        stacked = np.broadcast_to(base[None, :], (5, base.size)).copy()

        # Verify naive np.mean actually drifts by >= 1 ULP on identical copies.
        with np.errstate(over="ignore"):
            naive = np.mean(stacked, axis=0)
        self.assertGreater(int(np.sum(naive != base)), 0)

        got = score_mod.ensemble_mean(stacked)
        self.assertEqual(got.dtype, np.float64)
        self.assertTrue(np.array_equal(got, base))
        self.assertTrue(np.array_equal(got.view(np.uint64), base.view(np.uint64)))

        # Single-member array preserves finite values and masks non-finite to NaN.
        single = np.array([[0.3, np.nan, np.inf, -np.inf]], dtype=np.float64)
        got_single = score_mod.ensemble_mean(single)
        self.assertEqual(float(got_single[0]), 0.3)
        self.assertTrue(np.all(np.isnan(got_single[1:])))

        # Any non-finite value in any seed maps that entry to NaN without leaking.
        mixed = np.array(
            [
                [1.1, 2.0, 3.0, 4.0],
                [1.1, np.nan, 3.0, 4.0],
                [1.1, 2.0, np.inf, 4.0],
                [1.1, 2.0, 3.0, -np.inf],
                [1.1, 2.0, 3.0, 4.0],
            ],
            dtype=np.float64,
        )
        got_mixed = score_mod.ensemble_mean(mixed)
        self.assertEqual(got_mixed[0].view(np.uint64), np.float64(1.1).view(np.uint64))
        self.assertTrue(np.all(np.isnan(got_mixed[1:])))

        # Overflow-safe fallback when member deltas exceed float64 max.
        extreme = np.array([-1e308, 1e308, -1e308, 1e308, 0.0], dtype=np.float64)
        got_extreme = score_mod.ensemble_mean(extreme)
        self.assertTrue(np.isfinite(got_extreme))
        self.assertAlmostEqual(float(got_extreme), 0.0, places=12)

        with self.assertRaises(ValueError):
            score_mod.ensemble_mean(np.empty((0, 4), dtype=np.float64))

    def test_cell_metrics_float64_and_ensemble_first_order(self) -> None:
        obs, obs_mean, obs_sd, orth = _make_orthogonal_obs_and_noise(seed=404)
        true_ens = _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.92) + 0.15

        # Large cancelling seed perturbations so ensemble-first differs sharply from seed average.
        rng = np.random.default_rng(505)
        big_noise = rng.standard_normal(obs.shape) * 2.5
        multipliers = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
        seeds_cube = true_ens[None, :, :, :] + multipliers[:, None, None, None] * big_noise[None, :, :, :]

        ens_cube = np.mean(seeds_cube, axis=0)
        cm = score_mod.score_cells(ens_cube, obs)

        # Manual pure-Python float64 check on selected cells.
        for s_idx, l_idx in ((0, 0), (5, 10), (11, 21)):
            p_vals = [float(x) for x in ens_cube[:, s_idx, l_idx]]
            o_vals = [float(x) for x in obs[:, s_idx, l_idx]]
            n = len(p_vals)
            mp = sum(p_vals) / n
            mo = sum(o_vals) / n
            dp = [x - mp for x in p_vals]
            do = [x - mo for x in o_vals]
            psd = math.sqrt(sum(x * x for x in dp) / n)
            osd = math.sqrt(sum(x * x for x in do) / n)
            cov = sum(x * y for x, y in zip(dp, do)) / n
            r_ref = cov / (psd * osd)
            bias_ref = sum(x - y for x, y in zip(p_vals, o_vals)) / n
            rmse_ref = math.sqrt(sum((x - y) ** 2 for x, y in zip(p_vals, o_vals)) / n)
            self.assertAlmostEqual(float(cm["r"][s_idx, l_idx]), r_ref, places=13)
            self.assertAlmostEqual(float(cm["rmse"][s_idx, l_idx]), rmse_ref, places=13)
            self.assertAlmostEqual(float(cm["bias"][s_idx, l_idx]), bias_ref, places=13)
            self.assertAlmostEqual(float(cm["obs_sd"][s_idx, l_idx]), osd, places=13)
            self.assertAlmostEqual(float(cm["sd_ratio"][s_idx, l_idx]), psd / osd, places=13)
            self.assertAlmostEqual(float(cm["nrmse"][s_idx, l_idx]), rmse_ref / osd, places=13)

        # Prove ensemble-first beats averaging per-seed scores.
        ens_band = score_mod.aggregate_bands(cm)["2-23"]
        seed_rs = []
        seed_rmses = []
        for idx in range(5):
            sb = score_mod.aggregate_bands(score_mod.score_cells(seeds_cube[idx], obs))["2-23"]
            seed_rs.append(sb["r"])
            seed_rmses.append(sb["rmse"])
        self.assertGreater(ens_band["r"], float(np.mean(seed_rs)) + 0.15)
        self.assertLess(ens_band["rmse"], float(np.mean(seed_rmses)) - 0.5)

    def test_aggregations_headers_and_indexing(self) -> None:
        obs, ham, seeded = self._build_default_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run_agg"
            out = Path(tmp) / "out_agg"
            _write_synthetic_run(
                root, primary="B", static_required=False, truth=obs, ham=ham, seeded_cubes=seeded
            )
            score_mod.score_run(root, out, n_bootstrap=40, batch_size=16, seed=20261226)

            h_cells, r_cells = _read_csv_rows(out / "cells.csv")
            self.assertEqual(
                h_cells,
                ["model", "lead", "season", "r", "rmse", "bias", "sd_ratio", "obs_sd", "nrmse"],
            )
            self.assertEqual(len(r_cells), 5 * 22 * 12)
            self.assertEqual(sorted({int(r["lead"]) for r in r_cells}), list(range(2, 24)))
            self.assertEqual(sorted({int(r["season"]) for r in r_cells}), list(range(1, 13)))

            h_bands, r_bands = _read_csv_rows(out / "bands.csv")
            self.assertEqual(h_bands, ["model", "band", "r", "rmse", "bias", "sd_ratio", "nrmse"])
            self.assertEqual(len(r_bands), 5 * 6)
            self.assertEqual(
                [r["band"] for r in r_bands[:6]],
                ["2-23", "2-6", "7-12", "13-18", "19-23", "13-23"],
            )

            h_leads, r_leads = _read_csv_rows(out / "leads.csv")
            self.assertEqual(h_leads, ["model", "lead", "r", "rmse", "bias", "sd_ratio", "nrmse"])
            self.assertEqual(len(r_leads), 5 * 22)

            h_seasons, r_seasons = _read_csv_rows(out / "seasons.csv")
            self.assertEqual(
                h_seasons,
                ["model", "season", "r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd"],
            )
            self.assertEqual(len(r_seasons), 5 * 12)

            h_seeds, r_seeds = _read_csv_rows(out / "seeds.csv")
            self.assertEqual(
                h_seeds, ["model", "seed", "band", "r", "rmse", "bias", "sd_ratio", "nrmse"]
            )
            self.assertEqual(len(r_seeds), 4 * 5 * 6)
            self.assertEqual(sorted({int(r["seed"]) for r in r_seeds}), [42, 43, 44, 45, 46])

            # Verify equal-cell-average consistency between cells.csv and bands/leads/seasons.
            b_cells = [r for r in r_cells if r["model"] == "B"]
            b_2_6 = [float(r["r"]) for r in b_cells if 2 <= int(r["lead"]) <= 6]
            b_band_2_6 = next(
                float(r["r"]) for r in r_bands if r["model"] == "B" and r["band"] == "2-6"
            )
            self.assertAlmostEqual(b_band_2_6, sum(b_2_6) / len(b_2_6), places=14)

            b_lead_5 = [float(r["rmse"]) for r in b_cells if int(r["lead"]) == 5]
            b_lead_5_csv = next(
                float(r["rmse"]) for r in r_leads if r["model"] == "B" and int(r["lead"]) == 5
            )
            self.assertAlmostEqual(b_lead_5_csv, sum(b_lead_5) / len(b_lead_5), places=14)

            b_season_3 = [float(r["obs_sd"]) for r in b_cells if int(r["season"]) == 3]
            b_season_3_csv = next(
                float(r["obs_sd"]) for r in r_seasons if r["model"] == "B" and int(r["season"]) == 3
            )
            self.assertAlmostEqual(b_season_3_csv, sum(b_season_3) / len(b_season_3), places=14)

    def test_batched_multiplicity_bootstrap_matches_naive_loop(self) -> None:
        obs, obs_mean, obs_sd, orth = _make_orthogonal_obs_and_noise(seed=606)
        preds = {
            "A": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.80),
            "C_const": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.70),
            "C_near_const": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.72),
            "C_spike": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.68),
            "C_tiny_spike": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.66),
            "C_outlier": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.64),
            "C_outlier_flip": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.62),
            "B_nan": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.65),
            "Ham": _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.55),
        }
        # Constant 0.1 cell in band 7-12 (lead 8 -> idx 6); NaN cell in band 19-23 (lead 20 -> idx 18).
        preds["C_const"][:, 2, 6] = 0.1
        # Near-constant cell within IEEE-754 rounding tolerance in band 7-12.
        jitter = np.where((np.arange(34) % 2) == 0, 1e-16, -1e-16)
        preds["C_near_const"][:, 5, 8] = 0.1 + jitter
        # Draw-dependent exact-constant cell in band 7-12: constant 0.5 whenever year 0 is missed.
        preds["C_spike"][:, 4, 7] = 0.5
        preds["C_spike"][0, 4, 7] = 1.5
        # Draw-dependent near-constant cell in band 7-12: sub-threshold variance when year 0 is missed.
        preds["C_tiny_spike"][:, 6, 9] = 0.1
        preds["C_tiny_spike"][1, 6, 9] = 0.1 + 1e-16
        preds["C_tiny_spike"][0, 6, 9] = 1.1
        # Non-identical full-sample near-constant cells violating Popoviciu subset invariance.
        preds["C_outlier"][:, 7, 10] = 0.1
        preds["C_outlier"][0, 7, 10] = 0.1 + 5e-15
        preds["C_outlier_flip"][:, 7, 10] = 0.1
        preds["C_outlier_flip"][0, 7, 10] = 0.1 + 8e-15
        preds["B_nan"][4, 3, 18] = np.nan

        self.assertTrue(
            bool(score_mod.score_cells(preds["C_outlier"], obs)["pred_constant"][7, 10])
        )
        self.assertTrue(
            bool(
                score_mod.score_cells(preds["C_outlier_flip"], obs)["pred_constant"][
                    7, 10
                ]
            )
        )

        n_boot = 120
        seed = 20261226
        boot_r, boot_rmse = score_mod.bootstrap_band_metrics(
            preds, obs, n_bootstrap=n_boot, batch_size=37, seed=seed
        )

        # Independent naive direct loop with exact DIAGNOSTICS.md block generator.
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, 34, size=(n_boot, 12))
        idx = ((starts[:, :, None] + np.arange(3, dtype=np.int64)) % 34).reshape(
            n_boot, 36
        )[:, :34]

        naive_r = {m: np.empty((6, n_boot), dtype=np.float64) for m in preds}
        naive_rmse = {m: np.empty((6, n_boot), dtype=np.float64) for m in preds}
        for k in range(n_boot):
            o_k = obs[idx[k]]
            for m, p_cube in preds.items():
                p_k = p_cube[idx[k]]
                b_metrics = score_mod.aggregate_bands(score_mod.score_cells(p_k, o_k))
                for b_idx, b_name in enumerate(score_mod.BAND_NAMES):
                    naive_r[m][b_idx, k] = b_metrics[b_name]["r"]
                    naive_rmse[m][b_idx, k] = b_metrics[b_name]["rmse"]

        # Exact equivalence across all bands for finite, constant, near-constant, spike, and outlier models.
        for m in (
            "A",
            "C_const",
            "C_near_const",
            "C_spike",
            "C_tiny_spike",
            "C_outlier",
            "C_outlier_flip",
            "Ham",
        ):
            np.testing.assert_allclose(
                boot_r[m], naive_r[m], rtol=0.0, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                boot_rmse[m], naive_rmse[m], rtol=0.0, atol=1e-12, equal_nan=True
            )

        # Verify constant cell in 7-12 and NaN cell in 19-23 do NOT leak into unaffected bands.
        idx_2_6 = score_mod.BAND_NAMES.index("2-6")
        idx_7_12 = score_mod.BAND_NAMES.index("7-12")
        idx_13_18 = score_mod.BAND_NAMES.index("13-18")
        idx_19_23 = score_mod.BAND_NAMES.index("19-23")
        idx_13_23 = score_mod.BAND_NAMES.index("13-23")
        idx_2_23 = score_mod.BAND_NAMES.index("2-23")

        self.assertTrue(np.all(np.isfinite(boot_r["C_const"][idx_2_6])))
        self.assertTrue(np.all(np.isnan(boot_r["C_const"][idx_7_12])))
        self.assertTrue(np.all(np.isfinite(boot_rmse["C_const"][idx_7_12])))
        self.assertTrue(np.all(np.isnan(boot_r["C_const"][idx_2_23])))
        self.assertTrue(np.all(np.isnan(boot_r["C_near_const"][idx_7_12])))
        self.assertTrue(np.all(np.isnan(boot_r["C_near_const"][idx_2_23])))
        self.assertTrue(np.all(np.isfinite(boot_r["C_near_const"][idx_2_6])))

        # Independently verify NaN draw masks for draw-dependent constant/near-constant/outlier cells.
        rel_tol = 64.0 * float(np.finfo(np.float64).eps)
        for model_name, s_idx, l_idx, require_mixed in (
            ("C_spike", 4, 7, True),
            ("C_tiny_spike", 6, 9, True),
            ("C_outlier", 7, 10, False),
            ("C_outlier_flip", 7, 10, True),
        ):
            expected_nan = np.empty(n_boot, dtype=bool)
            for k in range(n_boot):
                p_sub = preds[model_name][idx[k], s_idx, l_idx]
                p_min = float(np.min(p_sub))
                p_max = float(np.max(p_sub))
                if p_max == p_min:
                    expected_nan[k] = True
                else:
                    scale = max(abs(p_min), abs(p_max))
                    shifted = p_sub - float(p_sub[0])
                    centered = shifted - float(np.mean(shifted))
                    var = float(np.mean(centered * centered))
                    expected_nan[k] = math.sqrt(max(var, 0.0)) <= rel_tol * scale
            if require_mixed:
                self.assertTrue(np.any(expected_nan))
                self.assertTrue(np.any(~expected_nan))
            np.testing.assert_array_equal(
                np.isnan(boot_r[model_name][idx_7_12]), expected_nan
            )
            np.testing.assert_array_equal(
                np.isnan(boot_r[model_name][idx_2_23]), expected_nan
            )
            self.assertTrue(np.all(np.isfinite(boot_r[model_name][idx_2_6])))

        # For B_nan: unaffected bands match naive loop exactly; affected bands stay NaN across all draws.
        for b_idx in (idx_2_6, idx_7_12, idx_13_18):
            self.assertTrue(np.all(np.isfinite(boot_r["B_nan"][b_idx])))
            self.assertTrue(np.all(np.isfinite(boot_rmse["B_nan"][b_idx])))
            np.testing.assert_allclose(
                boot_r["B_nan"][b_idx], naive_r["B_nan"][b_idx], rtol=0.0, atol=1e-12
            )
            np.testing.assert_allclose(
                boot_rmse["B_nan"][b_idx], naive_rmse["B_nan"][b_idx], rtol=0.0, atol=1e-12
            )
        for b_idx in (idx_19_23, idx_13_23, idx_2_23):
            self.assertTrue(np.all(np.isnan(boot_r["B_nan"][b_idx])))
            self.assertTrue(np.all(np.isnan(boot_rmse["B_nan"][b_idx])))

        # Shape guard rejects invalid lead counts and empty year/season axes.
        with self.assertRaises(ValueError):
            score_mod.bootstrap_band_metrics(
                {"A": np.zeros((34, 12, 10))},
                np.zeros((34, 12, 10)),
                n_bootstrap=5,
                batch_size=5,
            )
        with self.assertRaises(ValueError):
            score_mod.bootstrap_band_metrics(
                {"A": np.zeros((0, 12, 22))},
                np.zeros((0, 12, 22)),
                n_bootstrap=5,
                batch_size=5,
            )
        with self.assertRaises(ValueError):
            score_mod.bootstrap_band_metrics(
                {"A": np.zeros((34, 0, 22))},
                np.zeros((34, 0, 22)),
                n_bootstrap=5,
                batch_size=5,
            )

    def test_end_to_end_cli_default_10000_draws_and_desensitization(self) -> None:
        obs, ham, seeded = self._build_default_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "private_run_sentinel_991"
            out = Path(tmp) / "private_out_sentinel_882"
            _write_synthetic_run(
                root, primary="B", static_required=False, truth=obs, ham=ham, seeded_cubes=seeded
            )
            _write_frozen_metadata(root, primary="B", static_required=False)

            rc = score_mod.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)

            expected_files = {
                "cells.csv",
                "bands.csv",
                "leads.csv",
                "seasons.csv",
                "seeds.csv",
                "events.csv",
                "comparisons.csv",
                "coverage.csv",
                "gate.json",
            }
            actual_files = {p.name for p in out.iterdir()}
            self.assertEqual(actual_files, expected_files)

            # Strict finite JSON check.
            gate_text = (out / "gate.json").read_text(encoding="utf-8")
            gate = json.loads(gate_text, parse_constant=_reject_nonfinite_json_constant)
            self.assertEqual(gate["primary"], "B")
            self.assertTrue(gate["coverage_met"])
            self.assertFalse(gate["advance_authorized"])
            self.assertEqual(gate["bootstrap"]["n_draws"], 10000)
            self.assertEqual(gate["bootstrap"]["seed"], 20261226)
            self.assertEqual(gate["bootstrap"]["block_length"], 3)

            # Verify Bonferroni columns appear ONLY on primary vs Ham/Hu at band 2-23 (4 contrasts).
            h_comp, r_comp = _read_csv_rows(out / "comparisons.csv")
            self.assertEqual(
                h_comp,
                [
                    "model",
                    "reference",
                    "band",
                    "delta_r",
                    "delta_rmse",
                    "r_lo",
                    "r_hi",
                    "rmse_lo",
                    "rmse_hi",
                    "is_primary_test",
                    "r_bonf_lo",
                    "r_bonf_hi",
                    "rmse_bonf_lo",
                    "rmse_bonf_hi",
                ],
            )
            self.assertEqual(len(r_comp), 10 * 6)
            primary_rows = [r for r in r_comp if r["is_primary_test"] == "True"]
            self.assertEqual(
                {(r["model"], r["reference"], r["band"]) for r in primary_rows},
                {("B", "Ham", "2-23"), ("B", "Hu", "2-23")},
            )
            for row in r_comp:
                bonf_vals = (
                    row["r_bonf_lo"],
                    row["r_bonf_hi"],
                    row["rmse_bonf_lo"],
                    row["rmse_bonf_hi"],
                )
                if row["is_primary_test"] == "True":
                    self.assertTrue(all(v != "" for v in bonf_vals))
                    self.assertLessEqual(float(row["r_bonf_lo"]), float(row["r_lo"]))
                    self.assertGreaterEqual(float(row["r_bonf_hi"]), float(row["r_hi"]))
                    self.assertLessEqual(float(row["rmse_bonf_lo"]), float(row["rmse_lo"]))
                    self.assertGreaterEqual(float(row["rmse_bonf_hi"]), float(row["rmse_hi"]))
                else:
                    self.assertEqual(bonf_vals, ("", "", "", ""))

            # Zero path leakage across all 9 artifacts.
            forbidden = (
                str(root),
                str(out),
                root.name,
                out.name,
                str(Path(tmp)),
            )
            for fname in expected_files:
                content = (out / fname).read_text(encoding="utf-8")
                for token in forbidden:
                    self.assertNotIn(token, content, f"Path token leaked in {fname}")

    def test_events_thresholds_missing_tail_and_dev_truth_validation(self) -> None:
        # Build deterministic SODA dev truth with known per-season mean=0, pop_sd=1.0 -> thr = +/- 1.5.
        dev_1d = np.linspace(-1.0, 1.0, 23, dtype=np.float64)
        dev_1d = (dev_1d - np.mean(dev_1d)) / np.std(dev_1d, ddof=0)
        dev_truth = np.broadcast_to(dev_1d[:, None, None], (23, 12, 22)).copy()

        # Construct GODAS truth: 4 warm years (+2.0..+2.6), 3 cold years (-2.0..-2.4), rest in [-0.5, 0.5].
        y_vals = np.linspace(-0.5, 0.5, 34, dtype=np.float64)
        y_vals[0:4] = np.array([1.6, 2.0, 2.4, 2.8])
        y_vals[4:7] = np.array([-1.6, -2.1, -2.6])
        obs = np.broadcast_to(y_vals[:, None, None], (34, 12, 22)).copy()

        # Forecast = 0.8 * obs + 0.1
        pred_b = 0.8 * obs + 0.1
        ham = 0.5 * obs
        seeded = {
            "A": _seeded_from_ensemble(0.7 * obs, spread_scale=0.01, seed=21),
            "B": _seeded_from_ensemble(pred_b, spread_scale=0.0, seed=22),
            "C": _seeded_from_ensemble(0.65 * obs, spread_scale=0.01, seed=23),
            "Hu": _seeded_from_ensemble(0.55 * obs, spread_scale=0.01, seed=24),
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run_ev"
            out = Path(tmp) / "out_ev"
            _write_synthetic_run(
                root,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
                dev_truth=dev_truth,
            )
            score_mod.score_run(root, out, n_bootstrap=30, batch_size=15, seed=20261226)

            h_ev, r_ev = _read_csv_rows(out / "events.csv")
            self.assertEqual(
                h_ev,
                [
                    "model",
                    "band",
                    "regime",
                    "count",
                    "n_samples",
                    "missing_events",
                    "n_missing_seasons",
                    "constant_forecast",
                    "constant_obs",
                    "mean_forecast",
                    "mean_obs",
                    "obs_amplitude",
                    "pred_amplitude",
                    "bias",
                    "mae",
                    "rmse",
                    "r",
                    "cell_r",
                    "cell_rmse",
                ],
            )
            self.assertEqual(len(r_ev), 5 * 6 * 3)

            warm_row = next(
                r for r in r_ev if r["model"] == "B" and r["band"] == "2-6" and r["regime"] == "warm"
            )
            self.assertEqual(int(warm_row["count"]), 4 * 12)
            self.assertEqual(int(warm_row["n_samples"]), 4 * 12 * 5)
            self.assertEqual(warm_row["missing_events"], "False")
            self.assertEqual(int(warm_row["n_missing_seasons"]), 0)
            self.assertEqual(warm_row["constant_forecast"], "False")
            self.assertEqual(warm_row["constant_obs"], "False")
            warm_o = y_vals[0:4]
            warm_p = 0.8 * warm_o + 0.1
            self.assertAlmostEqual(float(warm_row["mean_obs"]), float(np.mean(warm_o)), places=13)
            self.assertAlmostEqual(float(warm_row["mean_forecast"]), float(np.mean(warm_p)), places=13)
            self.assertAlmostEqual(float(warm_row["obs_amplitude"]), float(np.mean(np.abs(warm_o))), places=13)
            self.assertAlmostEqual(float(warm_row["pred_amplitude"]), float(np.mean(np.abs(warm_p))), places=13)
            self.assertAlmostEqual(float(warm_row["bias"]), float(np.mean(warm_p - warm_o)), places=13)
            self.assertAlmostEqual(float(warm_row["mae"]), float(np.mean(np.abs(warm_p - warm_o))), places=13)
            expected_rmse = float(np.sqrt(np.mean((warm_p - warm_o) ** 2)))
            self.assertAlmostEqual(float(warm_row["rmse"]), expected_rmse, places=13)
            self.assertAlmostEqual(float(warm_row["cell_rmse"]), expected_rmse, places=13)
            self.assertAlmostEqual(float(warm_row["r"]), 1.0, places=13)
            self.assertAlmostEqual(float(warm_row["cell_r"]), 1.0, places=13)

            cold_row = next(
                r for r in r_ev if r["model"] == "B" and r["band"] == "2-23" and r["regime"] == "cold"
            )
            self.assertEqual(int(cold_row["count"]), 3 * 12)
            self.assertEqual(int(cold_row["n_samples"]), 3 * 12 * 22)

            non_ext_row = next(
                r
                for r in r_ev
                if r["model"] == "B" and r["band"] == "2-23" and r["regime"] == "non_extreme"
            )
            self.assertEqual(int(non_ext_row["count"]), 27 * 12)
            self.assertEqual(int(non_ext_row["n_samples"]), 27 * 12 * 22)

            # Empty cold tail: all observations > -1.5.
            obs_no_cold = np.where(obs <= -1.5, 0.0, obs)
            root_nc = Path(tmp) / "run_nocold"
            out_nc = Path(tmp) / "out_nocold"
            _write_synthetic_run(
                root_nc,
                primary="B",
                static_required=False,
                truth=obs_no_cold,
                ham=ham,
                seeded_cubes=seeded,
                dev_truth=dev_truth,
            )
            score_mod.score_run(root_nc, out_nc, n_bootstrap=20, batch_size=10, seed=20261226)
            _, r_ev_nc = _read_csv_rows(out_nc / "events.csv")
            cold_nc = next(
                r for r in r_ev_nc if r["model"] == "B" and r["band"] == "2-23" and r["regime"] == "cold"
            )
            self.assertEqual(cold_nc["missing_events"], "True")
            self.assertEqual(int(cold_nc["count"]), 0)
            self.assertEqual(int(cold_nc["n_samples"]), 0)
            self.assertEqual(int(cold_nc["n_missing_seasons"]), 12)
            self.assertEqual(cold_nc["constant_forecast"], "False")
            self.assertEqual(cold_nc["constant_obs"], "False")
            for col in (
                "mean_forecast",
                "mean_obs",
                "obs_amplitude",
                "pred_amplitude",
                "bias",
                "mae",
                "rmse",
                "r",
                "cell_r",
                "cell_rmse",
            ):
                self.assertEqual(cold_nc[col], "nan")

            # Mismatched dev truth across seeds raises ValueError.
            bad_dev = dev_truth.copy()
            bad_dev[0, 0, :] += 1e-4
            np.savez(root / "dev" / "C" / "44" / "dev.npz", truth=bad_dev)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                score_mod.score_run(
                    root, Path(tmp) / "out_ev_mismatch", n_bootstrap=10, batch_size=10
                )
            np.savez(root / "dev" / "C" / "44" / "dev.npz", truth=dev_truth)

            # Dev truth varying across leads raises ValueError.
            lead_bad = dev_truth.copy()
            lead_bad[0, 0, 5] += 0.05
            np.savez(root / "dev" / "A" / "42" / "dev.npz", truth=lead_bad)
            with self.assertRaisesRegex(ValueError, "leads"):
                score_mod.score_run(
                    root, Path(tmp) / "out_ev_lead_bad", n_bootstrap=10, batch_size=10
                )

            # Constant-season dev truth (sd == 0) raises ValueError.
            const_dev = dev_truth.copy()
            const_dev[:, 5, :] = 0.1
            root_cd = Path(tmp) / "run_const_dev"
            out_cd = Path(tmp) / "out_const_dev"
            _write_synthetic_run(
                root_cd,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
                dev_truth=const_dev,
            )
            with self.assertRaisesRegex(ValueError, "positive SD"):
                score_mod.score_run(root_cd, out_cd, n_bootstrap=10, batch_size=10)

            # Non-finite obs in band 19-23 (lead 22 -> idx 20) propagates NaN into affected bands only.
            obs_nan = obs.copy()
            obs_nan[0, 0, 20] = np.nan
            root_onan = Path(tmp) / "run_obs_nan"
            out_onan = Path(tmp) / "out_obs_nan"
            _write_synthetic_run(
                root_onan,
                primary="B",
                static_required=False,
                truth=obs_nan,
                ham=ham,
                seeded_cubes=seeded,
                dev_truth=dev_truth,
            )
            score_mod.score_run(root_onan, out_onan, n_bootstrap=20, batch_size=10)
            _, r_ev_onan = _read_csv_rows(out_onan / "events.csv")
            float_cols = (
                "mean_forecast",
                "mean_obs",
                "obs_amplitude",
                "pred_amplitude",
                "bias",
                "mae",
                "rmse",
                "r",
                "cell_r",
                "cell_rmse",
            )
            for row in r_ev_onan:
                if row["model"] != "B":
                    continue
                if row["band"] in ("19-23", "13-23", "2-23"):
                    self.assertEqual(row["missing_events"], "False")
                    self.assertEqual(row["constant_forecast"], "False")
                    self.assertEqual(row["constant_obs"], "False")
                    for col in float_cols:
                        self.assertEqual(row[col], "nan")
                else:
                    self.assertEqual(row["missing_events"], "False")
                    for col in float_cols:
                        self.assertTrue(
                            math.isfinite(float(row[col])),
                            f"Expected finite {col} in unaffected band {row['band']}",
                        )

    def test_gate_strictness_primary_ties_boundaries_nan_and_constant_0_1(self) -> None:
        obs, obs_mean, obs_sd, orth = _make_orthogonal_obs_and_noise(seed=707, unit_obs=True)
        ref_cube = _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.60)
        win_cube = _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.85)
        lose_cube = _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.50)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Non-primary (B) passes both Ham and Hu, while primary (A) fails -> gate False.
            root1 = Path(tmp) / "g_nonprimary"
            out1 = Path(tmp) / "o_nonprimary"
            seeded1 = {
                "A": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=1),
                "B": _seeded_from_ensemble(win_cube, spread_scale=0.0, seed=2),
                "C": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=3),
                "Hu": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=4),
            }
            _write_synthetic_run(
                root1, primary="A", static_required=False, truth=obs, ham=ref_cube, seeded_cubes=seeded1
            )
            gate1 = score_mod.score_run(root1, out1, n_bootstrap=20, batch_size=10)
            self.assertFalse(gate1["coverage_met"])
            self.assertFalse(gate1["advance_authorized"])
            _, cov1 = _read_csv_rows(out1 / "coverage.csv")
            b_cov = [r for r in cov1 if r["model"] == "B"]
            self.assertTrue(all(r["coverage_met"] == "True" for r in b_cov))

            # 2) Exact ties do not win.
            root_tie = Path(tmp) / "g_tie"
            out_tie = Path(tmp) / "o_tie"
            seeded_tie = {
                "A": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=1),
                "B": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=2),
                "C": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=3),
                "Hu": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=4),
            }
            _write_synthetic_run(
                root_tie, primary="B", static_required=False, truth=obs, ham=ref_cube, seeded_cubes=seeded_tie
            )
            gate_tie = score_mod.score_run(root_tie, out_tie, n_bootstrap=20, batch_size=10)
            self.assertFalse(gate_tie["coverage_met"])
            self.assertEqual(gate_tie["primary_vs_ham"]["cell_wins"], 0)
            self.assertEqual(gate_tie["primary_vs_ham"]["lead_wins"], 0)
            self.assertEqual(gate_tie["primary_vs_ham"]["season_wins"], 0)
            self.assertFalse(gate_tie["primary_vs_ham"]["global_win"])

            # Single-metric tie check via evaluate_coverage (equal r, strictly better rmse -> no win).
            ones = np.ones((12, 22), dtype=np.float64)
            cell_s = {
                "A": {"r": 0.7 * ones, "rmse": 0.4 * ones},
                "B": {"r": 0.8 * ones, "rmse": 0.5 * ones},
                "C": {"r": 0.8 * ones, "rmse": 0.4 * ones},
                "Ham": {"r": 0.7 * ones, "rmse": 0.5 * ones},
                "Hu": {"r": 0.7 * ones, "rmse": 0.5 * ones},
            }
            lead_s = {k: {"r": np.mean(v["r"], axis=0), "rmse": np.mean(v["rmse"], axis=0)} for k, v in cell_s.items()}
            seas_s = {k: {"r": np.mean(v["r"], axis=1), "rmse": np.mean(v["rmse"], axis=1)} for k, v in cell_s.items()}
            band_s = {k: {"2-23": {"r": float(np.mean(v["r"])), "rmse": float(np.mean(v["rmse"]))}} for k, v in cell_s.items()}
            cov_ties = {(r["model"], r["reference"]): r for r in score_mod.evaluate_coverage(cell_s, lead_s, seas_s, band_s)}
            self.assertEqual(cov_ties[("A", "Ham")]["cell_wins"], 0)
            self.assertFalse(cov_ties[("A", "Ham")]["coverage_met"])
            self.assertEqual(cov_ties[("B", "Ham")]["cell_wins"], 0)
            self.assertFalse(cov_ties[("B", "Ham")]["coverage_met"])
            self.assertEqual(cov_ties[("C", "Ham")]["cell_wins"], 264)
            self.assertTrue(cov_ties[("C", "Ham")]["coverage_met"])

            # 3) Boundary checks: 19 vs 20 leads, 10 vs 11 seasons, 211 vs 212 cells.
            def run_alpha_grid(tag: str, alpha_grid: Any) -> dict[str, Any]:
                pred_b = _pred_from_alpha(obs_mean, obs_sd, obs, orth, alpha_grid)
                r_dir = Path(tmp) / f"g_{tag}"
                o_dir = Path(tmp) / f"o_{tag}"
                s_cubes = {
                    "A": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=1),
                    "B": _seeded_from_ensemble(pred_b, spread_scale=0.0, seed=2),
                    "C": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=3),
                    "Hu": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=4),
                }
                _write_synthetic_run(
                    r_dir, primary="B", static_required=False, truth=obs, ham=ref_cube, seeded_cubes=s_cubes
                )
                return score_mod.score_run(r_dir, o_dir, n_bootstrap=20, batch_size=10)

            # 19 vs 20 lead wins
            a_19l = np.full((12, 22), 0.85, dtype=np.float64)
            a_19l[:, :3] = 0.55
            g_19l = run_alpha_grid("19l", a_19l)
            self.assertEqual(g_19l["primary_vs_ham"]["lead_wins"], 19)
            self.assertEqual(g_19l["primary_vs_ham"]["season_wins"], 12)
            self.assertGreaterEqual(g_19l["primary_vs_ham"]["cell_wins"], 212)
            self.assertFalse(g_19l["coverage_met"])

            a_20l = np.full((12, 22), 0.85, dtype=np.float64)
            a_20l[:, :2] = 0.55
            g_20l = run_alpha_grid("20l", a_20l)
            self.assertEqual(g_20l["primary_vs_ham"]["lead_wins"], 20)
            self.assertTrue(g_20l["coverage_met"])
            self.assertFalse(g_20l["advance_authorized"])

            # 10 vs 11 season wins
            a_10s = np.full((12, 22), 0.85, dtype=np.float64)
            a_10s[:2, :] = 0.55
            g_10s = run_alpha_grid("10s", a_10s)
            self.assertEqual(g_10s["primary_vs_ham"]["season_wins"], 10)
            self.assertEqual(g_10s["primary_vs_ham"]["lead_wins"], 22)
            self.assertGreaterEqual(g_10s["primary_vs_ham"]["cell_wins"], 212)
            self.assertFalse(g_10s["coverage_met"])

            a_11s = np.full((12, 22), 0.85, dtype=np.float64)
            a_11s[:1, :] = 0.55
            g_11s = run_alpha_grid("11s", a_11s)
            self.assertEqual(g_11s["primary_vs_ham"]["season_wins"], 11)
            self.assertTrue(g_11s["coverage_met"])
            self.assertFalse(g_11s["advance_authorized"])

            # 211 vs 212 cell wins (lcm(12, 22) = 132 > 53 guarantees distinct balanced cells)
            a_211c = np.full((12, 22), 0.90, dtype=np.float64)
            for k in range(53):
                a_211c[k % 12, k % 22] = 0.55
            g_211c = run_alpha_grid("211c", a_211c)
            self.assertEqual(g_211c["primary_vs_ham"]["cell_wins"], 211)
            self.assertEqual(g_211c["primary_vs_ham"]["lead_wins"], 22)
            self.assertEqual(g_211c["primary_vs_ham"]["season_wins"], 12)
            self.assertFalse(g_211c["coverage_met"])

            a_212c = np.full((12, 22), 0.90, dtype=np.float64)
            for k in range(52):
                a_212c[k % 12, k % 22] = 0.55
            g_212c = run_alpha_grid("212c", a_212c)
            self.assertEqual(g_212c["primary_vs_ham"]["cell_wins"], 212)
            self.assertTrue(g_212c["coverage_met"])
            self.assertFalse(g_212c["advance_authorized"])

            # 4) Single NaN cell in ONE seed fails gate and keeps gate.json valid finite JSON.
            root_nan = Path(tmp) / "g_nan"
            out_nan = Path(tmp) / "o_nan"
            b_nan_seeds = _seeded_from_ensemble(win_cube, spread_scale=0.0, seed=5)
            b_nan_seeds[3, 10, 4, 8] = np.nan
            seeded_nan = {
                "A": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=1),
                "B": b_nan_seeds,
                "C": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=3),
                "Hu": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=4),
            }
            _write_synthetic_run(
                root_nan, primary="B", static_required=False, truth=obs, ham=ref_cube, seeded_cubes=seeded_nan
            )
            gate_nan = score_mod.score_run(root_nan, out_nan, n_bootstrap=20, batch_size=10)
            self.assertFalse(gate_nan["coverage_met"])
            self.assertFalse(gate_nan["advance_authorized"])
            self.assertEqual(gate_nan["integrity"]["models"]["B"]["nonfinite_cells"], 1)
            parsed_nan = json.loads(
                (out_nan / "gate.json").read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite_json_constant,
            )
            self.assertIsNone(parsed_nan["primary_vs_ham"]["delta_r"])

            # 5) Constant 0.1 forecast cell (IEEE-754 rounding trap!) -> r=nan, fails gate, finite JSON.
            root_c = Path(tmp) / "g_const01"
            out_c = Path(tmp) / "o_const01"
            b_const_seeds = _seeded_from_ensemble(win_cube, spread_scale=0.0, seed=6)
            b_const_seeds[:, :, 2, 4] = 0.1
            seeded_c = {
                "A": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=1),
                "B": b_const_seeds,
                "C": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=3),
                "Hu": _seeded_from_ensemble(ref_cube, spread_scale=0.0, seed=4),
            }
            _write_synthetic_run(
                root_c, primary="B", static_required=False, truth=obs, ham=ref_cube, seeded_cubes=seeded_c
            )
            gate_c = score_mod.score_run(root_c, out_c, n_bootstrap=20, batch_size=10)
            self.assertFalse(gate_c["coverage_met"])
            self.assertFalse(gate_c["advance_authorized"])
            self.assertEqual(gate_c["integrity"]["models"]["B"]["constant_cells"], 1)
            self.assertEqual(gate_c["integrity"]["models"]["B"]["invalid_r_cells"], 1)
            _, cells_c = _read_csv_rows(out_c / "cells.csv")
            target_cell = next(
                r for r in cells_c if r["model"] == "B" and r["season"] == "3" and r["lead"] == "6"
            )
            self.assertEqual(target_cell["r"], "nan")
            self.assertEqual(target_cell["sd_ratio"], "0.0")
            self.assertTrue(math.isfinite(float(target_cell["rmse"])))
            parsed_c = json.loads(
                (out_c / "gate.json").read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite_json_constant,
            )
            self.assertIsNone(parsed_c["primary_vs_ham"]["delta_r"])
            self.assertIsNotNone(parsed_c["primary_vs_ham"]["delta_rmse"])

            # 6) Asymmetric gate failure: primary (B) beats Ham on all 264 cells but fails Hu.
            root_asym = Path(tmp) / "g_asym"
            out_asym = Path(tmp) / "o_asym"
            mid_cube = _pred_from_alpha(obs_mean, obs_sd, obs, orth, 0.72)
            seeded_asym = {
                "A": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=1),
                "B": _seeded_from_ensemble(mid_cube, spread_scale=0.0, seed=2),
                "C": _seeded_from_ensemble(lose_cube, spread_scale=0.0, seed=3),
                "Hu": _seeded_from_ensemble(win_cube, spread_scale=0.0, seed=4),
            }
            _write_synthetic_run(
                root_asym,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ref_cube,
                seeded_cubes=seeded_asym,
            )
            gate_asym = score_mod.score_run(root_asym, out_asym, n_bootstrap=20, batch_size=10)
            _, cov_asym = _read_csv_rows(out_asym / "coverage.csv")
            cov_asym_map = {(r["model"], r["reference"]): r for r in cov_asym}
            self.assertEqual(cov_asym_map[("B", "Ham")]["coverage_met"], "True")
            self.assertEqual(int(cov_asym_map[("B", "Ham")]["cell_wins"]), 264)
            self.assertEqual(cov_asym_map[("B", "Hu")]["coverage_met"], "False")
            self.assertEqual(int(cov_asym_map[("B", "Hu")]["cell_wins"]), 0)
            self.assertTrue(gate_asym["primary_vs_ham"]["coverage_met"])
            self.assertFalse(gate_asym["primary_vs_hu"]["coverage_met"])
            self.assertFalse(gate_asym["coverage_met"])
            self.assertFalse(gate_asym["advance_authorized"])

    def test_conditional_static_model_S(self) -> None:
        obs, ham, seeded = self._build_default_cubes(include_s=True)
        with tempfile.TemporaryDirectory() as tmp:
            root_ok = Path(tmp) / "run_s_ok"
            out_ok = Path(tmp) / "out_s_ok"
            _write_synthetic_run(
                root_ok,
                primary="B",
                static_required=True,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
            )
            gate = score_mod.score_run(root_ok, out_ok, n_bootstrap=30, batch_size=15)
            self.assertTrue(gate["static_required"])
            self.assertIn("S", gate["models_scored"])

            _, r_comp = _read_csv_rows(out_ok / "comparisons.csv")
            pairs = {(r["model"], r["reference"]) for r in r_comp}
            self.assertIn(("B", "S"), pairs)
            self.assertIn(("S", "Ham"), pairs)
            self.assertIn(("S", "Hu"), pairs)
            self.assertIn(("S", "C"), pairs)
            self.assertEqual(len(r_comp), 14 * 6)

            _, r_seeds = _read_csv_rows(out_ok / "seeds.csv")
            self.assertEqual(len(r_seeds), 5 * 5 * 6)

            # static_required=True but S missing -> ValueError.
            root_miss = Path(tmp) / "run_s_miss"
            out_miss = Path(tmp) / "out_s_miss"
            _write_synthetic_run(
                root_miss,
                primary="B",
                static_required=True,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
                include_s_in_npz=False,
            )
            with self.assertRaises(ValueError):
                score_mod.score_run(root_miss, out_miss, n_bootstrap=10, batch_size=10)

            # static_required=False but S unexpectedly present -> ValueError.
            root_extra = Path(tmp) / "run_s_extra"
            out_extra = Path(tmp) / "out_s_extra"
            _write_synthetic_run(
                root_extra,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
                include_s_in_npz=True,
            )
            with self.assertRaises(ValueError):
                score_mod.score_run(root_extra, out_extra, n_bootstrap=10, batch_size=10)

    def test_reject_object_and_non_numeric_dtypes_in_npz(self) -> None:
        obs, ham, seeded = self._build_default_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            # Object array in eval/predictions.npz.
            root_obj = Path(tmp) / "run_obj"
            out_obj = Path(tmp) / "out_obj"
            _write_synthetic_run(
                root_obj, primary="B", static_required=False, truth=obs, ham=ham, seeded_cubes=seeded
            )
            obj_ham = np.empty(ham.shape, dtype=object)
            obj_ham[:] = 0.0
            np.savez(
                root_obj / "eval" / "predictions.npz",
                truth=obs,
                Ham=obj_ham,
                A=seeded["A"],
                B=seeded["B"],
                C=seeded["C"],
                Hu=seeded["Hu"],
            )
            with self.assertRaises(ValueError):
                score_mod.score_run(root_obj, out_obj, n_bootstrap=10, batch_size=10)

            # String array in eval/predictions.npz.
            str_ham = np.full(ham.shape, "0.5", dtype="<U4")
            np.savez(
                root_obj / "eval" / "predictions.npz",
                truth=obs,
                Ham=str_ham,
                A=seeded["A"],
                B=seeded["B"],
                C=seeded["C"],
                Hu=seeded["Hu"],
            )
            with self.assertRaises(ValueError):
                score_mod.score_run(root_obj, out_obj, n_bootstrap=10, batch_size=10)

            # Bool array in eval/predictions.npz.
            bool_ham = np.ones(ham.shape, dtype=bool)
            np.savez(
                root_obj / "eval" / "predictions.npz",
                truth=obs,
                Ham=bool_ham,
                A=seeded["A"],
                B=seeded["B"],
                C=seeded["C"],
                Hu=seeded["Hu"],
            )
            with self.assertRaises(ValueError):
                score_mod.score_run(root_obj, out_obj, n_bootstrap=10, batch_size=10)

            # Object array in dev.npz.
            root_dev_obj = Path(tmp) / "run_dev_obj"
            out_dev_obj = Path(tmp) / "out_dev_obj"
            _write_synthetic_run(
                root_dev_obj,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
            )
            obj_dev = np.empty((23, 12, 22), dtype=object)
            obj_dev[:] = 1.0
            np.savez(root_dev_obj / "dev" / "A" / "42" / "dev.npz", truth=obj_dev)
            with self.assertRaises(ValueError):
                score_mod.score_run(root_dev_obj, out_dev_obj, n_bootstrap=10, batch_size=10)

            # Bool array in dev.npz.
            bool_dev = np.ones((23, 12, 22), dtype=bool)
            np.savez(root_dev_obj / "dev" / "A" / "42" / "dev.npz", truth=bool_dev)
            with self.assertRaises(ValueError):
                score_mod.score_run(root_dev_obj, out_dev_obj, n_bootstrap=10, batch_size=10)

    def test_verify_frozen_inputs_and_cli_reject_tampering(self) -> None:
        obs, ham, seeded = self._build_default_cubes(include_s=True)
        with tempfile.TemporaryDirectory() as tmp:
            # Valid baseline (static_required=False).
            base = Path(tmp) / "valid_run_sentinel_101"
            seeded_base = {k: seeded[k] for k in ("A", "B", "C", "Hu")}
            _write_synthetic_run(
                base,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded_base,
            )
            _write_frozen_metadata(base, primary="B", static_required=False)
            meta = score_mod.verify_frozen_inputs(base)
            self.assertEqual(meta["primary"], "B")
            self.assertFalse(meta["static_required"])
            self.assertEqual(meta["models"], ["A", "B", "C", "Hu"])
            self.assertNotIn(str(base), json.dumps(meta, allow_nan=False))
            self.assertNotIn(base.name, json.dumps(meta, allow_nan=False))

            # Valid baseline with static_required=True.
            with_s = Path(tmp) / "valid_run_s"
            _write_synthetic_run(
                with_s,
                primary="B",
                static_required=True,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
            )
            _write_frozen_metadata(with_s, primary="B", static_required=True)
            meta_s = score_mod.verify_frozen_inputs(with_s)
            self.assertTrue(meta_s["static_required"])
            self.assertEqual(meta_s["models"], ["A", "B", "C", "Hu", "S"])

            def clone_valid(tag: str) -> Path:
                r = Path(tmp) / f"tamper_{tag}"
                _write_synthetic_run(
                    r,
                    primary="B",
                    static_required=False,
                    truth=obs,
                    ham=ham,
                    seeded_cubes=seeded_base,
                )
                _write_frozen_metadata(r, primary="B", static_required=False)
                return r

            def assert_rejected(
                run_dir: Path,
                tag: str,
                exc_type: type[Exception],
            ) -> None:
                out_dir = Path(tmp) / f"out_reject_{tag}"
                with self.assertRaises(exc_type):
                    score_mod.verify_frozen_inputs(run_dir)
                with self.assertRaises(exc_type):
                    score_mod.main(
                        [
                            "--root",
                            str(run_dir),
                            "--out",
                            str(out_dir),
                            "--n-bootstrap",
                            "10",
                            "--batch-size",
                            "10",
                        ]
                    )
                self.assertFalse(out_dir.exists())

            # 1) Missing freeze.json.
            r_no_freeze = clone_valid("no_freeze")
            (r_no_freeze / "freeze.json").unlink()
            assert_rejected(r_no_freeze, "no_freeze", FileNotFoundError)

            # 2) Missing eval/summary.json.
            r_no_sum = clone_valid("no_summary")
            (r_no_sum / "eval" / "summary.json").unlink()
            assert_rejected(r_no_sum, "no_summary", FileNotFoundError)

            # 3) Tampered selection.json bytes (digest mismatch vs freeze.json).
            r_sel = clone_valid("sel_bytes")
            sel_text = (r_sel / "selection.json").read_text(encoding="utf-8")
            (r_sel / "selection.json").write_text(sel_text + " ", encoding="utf-8")
            assert_rejected(r_sel, "sel_bytes", ValueError)

            # 4) Tampered freeze.json bytes (digest mismatch vs eval/summary.json).
            r_freeze = clone_valid("freeze_bytes")
            freeze_text = (r_freeze / "freeze.json").read_text(encoding="utf-8")
            (r_freeze / "freeze.json").write_text(freeze_text + " ", encoding="utf-8")
            assert_rejected(r_freeze, "freeze_bytes", ValueError)

            # 5) Tampered eval/predictions.npz bytes.
            r_pred = clone_valid("pred_bytes")
            with (r_pred / "eval" / "predictions.npz").open("ab") as fh:
                fh.write(b"\x00")
            assert_rejected(r_pred, "pred_bytes", ValueError)

            # 6) Tampered eval/summary.json freeze_sha256 field.
            r_sum_f = clone_valid("sum_freeze_sha")
            sum_f = json.loads(
                (r_sum_f / "eval" / "summary.json").read_text(encoding="utf-8")
            )
            sum_f["freeze_sha256"] = "0" * 64
            (r_sum_f / "eval" / "summary.json").write_text(
                json.dumps(sum_f, indent=2) + "\n", encoding="utf-8"
            )
            assert_rejected(r_sum_f, "sum_freeze_sha", ValueError)

            # 7) Tampered eval/summary.json predictions_sha256 field.
            r_sum_p = clone_valid("sum_pred_sha")
            sum_p = json.loads(
                (r_sum_p / "eval" / "summary.json").read_text(encoding="utf-8")
            )
            sum_p["predictions_sha256"] = "f" * 64
            (r_sum_p / "eval" / "summary.json").write_text(
                json.dumps(sum_p, indent=2) + "\n", encoding="utf-8"
            )
            assert_rejected(r_sum_p, "sum_pred_sha", ValueError)

            # 8) Consistency field mismatch (primary, static_required, models, shapes, ham_check).
            for label, field, bad_val in (
                ("primary", "primary", "A"),
                ("static_required", "static_required", True),
                ("models", "models", ["A", "B", "C", "Hu", "S"]),
                ("ham_check_false", "ham_check", {"passed": False}),
                ("ham_check_missing_passed", "ham_check", {}),
            ):
                r_bad = clone_valid(f"sum_{label}")
                bad_sum = json.loads(
                    (r_bad / "eval" / "summary.json").read_text(encoding="utf-8")
                )
                bad_sum[field] = bad_val
                (r_bad / "eval" / "summary.json").write_text(
                    json.dumps(bad_sum, indent=2) + "\n", encoding="utf-8"
                )
                assert_rejected(r_bad, f"sum_{label}", ValueError)

            r_shape = clone_valid("sum_shapes")
            bad_shape_sum = json.loads(
                (r_shape / "eval" / "summary.json").read_text(encoding="utf-8")
            )
            bad_shape_sum["shapes"]["truth"] = [33, 12, 22]
            (r_shape / "eval" / "summary.json").write_text(
                json.dumps(bad_shape_sum, indent=2) + "\n", encoding="utf-8"
            )
            assert_rejected(r_shape, "sum_shapes", ValueError)

            # 9) Non-finite JSON constant in freeze.json.
            r_nan_json = clone_valid("nan_json")
            (r_nan_json / "freeze.json").write_text(
                '{"version": 1, "bad": NaN}\n', encoding="utf-8"
            )
            assert_rejected(r_nan_json, "nan_json", ValueError)

            # 10) Tampered or deleted dev_summary.csv when referenced by freeze.json.
            r_dev_csv = clone_valid("dev_csv")
            (r_dev_csv / "dev_summary.csv").write_text(
                "model,epoch,step,rmse\nB,4,24,0.1\n", encoding="utf-8"
            )
            assert_rejected(r_dev_csv, "dev_csv", ValueError)

            r_no_dev_csv = clone_valid("no_dev_csv")
            (r_no_dev_csv / "dev_summary.csv").unlink()
            assert_rejected(r_no_dev_csv, "no_dev_csv", FileNotFoundError)

            # 11) Modified dev/{model}/{seed}/dev.npz bytes against freeze.refit.
            r_dev_npz = clone_valid("dev_npz_bytes")
            with (r_dev_npz / "dev" / "A" / "42" / "dev.npz").open("ab") as fh:
                fh.write(b"\x00")
            assert_rejected(r_dev_npz, "dev_npz_bytes", ValueError)

            # 12) Mismatched refit selection_sha256 (update freeze_sha256 so refit check triggers).
            r_refit_sel = clone_valid("refit_sel_sha")
            refit_freeze = json.loads(
                (r_refit_sel / "freeze.json").read_text(encoding="utf-8")
            )
            refit_freeze["refit"]["A"]["42"]["selection_sha256"] = "b" * 64
            (r_refit_sel / "freeze.json").write_text(
                json.dumps(refit_freeze, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            refit_sum = json.loads(
                (r_refit_sel / "eval" / "summary.json").read_text(encoding="utf-8")
            )
            refit_sum["freeze_sha256"] = _sha256_file(r_refit_sel / "freeze.json")
            (r_refit_sel / "eval" / "summary.json").write_text(
                json.dumps(refit_sum, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            assert_rejected(r_refit_sel, "refit_sel_sha", ValueError)

            # 13) Symlinked dev.npz rejected when platform allows creating symlinks.
            r_dev_link = clone_valid("dev_npz_symlink")
            real_dev = Path(tmp) / "real_dev_target.npz"
            target_dev = r_dev_link / "dev" / "A" / "42" / "dev.npz"
            real_dev.write_bytes(target_dev.read_bytes())
            target_dev.unlink()
            symlink_created = False
            try:
                os.symlink(str(real_dev), str(target_dev))
                symlink_created = True
            except (OSError, NotImplementedError):
                pass
            if symlink_created:
                assert_rejected(r_dev_link, "dev_npz_symlink", ValueError)

    def test_cli_and_score_run_refuse_overwrite(self) -> None:
        obs, ham, seeded = self._build_default_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run_ow"
            out = Path(tmp) / "out_ow"
            _write_synthetic_run(
                root,
                primary="B",
                static_required=False,
                truth=obs,
                ham=ham,
                seeded_cubes=seeded,
            )
            _write_frozen_metadata(root, primary="B", static_required=False)

            # First CLI run succeeds.
            rc = score_mod.main(
                [
                    "--root",
                    str(root),
                    "--out",
                    str(out),
                    "--n-bootstrap",
                    "20",
                    "--batch-size",
                    "10",
                ]
            )
            self.assertEqual(rc, 0)
            original_bytes = {
                name: (out / name).read_bytes() for name in score_mod.OUTPUT_FILES
            }

            # Second CLI run refuses to overwrite and leaves all 9 files untouched.
            with self.assertRaises(FileExistsError):
                score_mod.main(
                    [
                        "--root",
                        str(root),
                        "--out",
                        str(out),
                        "--n-bootstrap",
                        "20",
                        "--batch-size",
                        "10",
                    ]
                )
            for name, content in original_bytes.items():
                self.assertEqual((out / name).read_bytes(), content)

            # CLI exposes no --overwrite bypass flag.
            with self.assertRaises(SystemExit) as ctx:
                score_mod.main(
                    ["--root", str(root), "--out", str(out), "--overwrite"]
                )
            self.assertNotEqual(ctx.exception.code, 0)

            # Partial existing output directory refuses overwrite without modifying sentinel.
            out_partial = Path(tmp) / "out_partial"
            out_partial.mkdir(parents=True, exist_ok=True)
            sentinel = b'{"sentinel": true}\n'
            (out_partial / "gate.json").write_bytes(sentinel)
            with self.assertRaises(FileExistsError):
                score_mod.score_run(root, out_partial, n_bootstrap=10, batch_size=10)
            self.assertEqual((out_partial / "gate.json").read_bytes(), sentinel)
            self.assertEqual({p.name for p in out_partial.iterdir()}, {"gate.json"})

            # Explicit overwrite=True is required to override at low-level score_run.
            gate = score_mod.score_run(
                root, out_partial, n_bootstrap=10, batch_size=10, overwrite=True
            )
            self.assertEqual(gate["primary"], "B")
            self.assertEqual(
                {p.name for p in out_partial.iterdir()}, set(score_mod.OUTPUT_FILES)
            )


if __name__ == "__main__":
    unittest.main()
