"""Unit tests for ocean_memory.metrics (Python 3.9+, NumPy 1.21.5+, unittest)."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised when numpy is absent
    np = None  # type: ignore[assignment]

from ocean_memory import metrics as mm

EXPECTED_BANDS = (
    "2-6",
    "7-12",
    "8-12",
    "8-19",
    "13-18",
    "19-23",
    "13-23",
    "2-23",
)
EXPECTED_FILES = (
    "cells.csv",
    "leads.csv",
    "seasons.csv",
    "bands.csv",
    "origins.csv",
    "seeds.csv",
    "seeds_loo.csv",
    "coverage.csv",
    "comparisons.csv",
    "gate.json",
)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _orth_basis() -> tuple[object, object]:
    """Return length-34 zero-mean, unit-variance orthogonal basis vectors (t, u)."""
    years = np.arange(mm.N_YEARS, dtype=np.float64)
    angle = 2.0 * np.pi * years / float(mm.N_YEARS)
    return np.cos(angle) * math.sqrt(2.0), np.sin(angle) * math.sqrt(2.0)


def _make_base_dataset(seed: int = 123) -> tuple[dict[str, object], object]:
    """Build deterministic synthetic dataset with truth, Ham, Hu, B, C."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(0.0, 1.0, size=(mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS))
    ham = 0.65 * truth + rng.normal(0.0, 0.55, size=truth.shape)

    def _make_ens(slope: float, bias: float, shared_sd: float, spread_sd: float) -> object:
        shared = slope * truth + bias + rng.normal(0.0, shared_sd, size=truth.shape)
        spread = rng.normal(0.0, spread_sd, size=(mm.N_MEMBERS,) + truth.shape)
        return shared[None, :, :, :] + spread

    hu = _make_ens(0.55, 0.05, 0.70, 0.25)
    b = _make_ens(0.75, -0.04, 0.45, 0.20)
    c = _make_ens(0.72, 0.08, 0.48, 0.22)
    return {"B": b, "C": c, "Hu": hu, "Ham": ham}, truth


def _brute_force_cell_stats(pred_1d: object, obs_1d: object) -> dict[str, float]:
    """Independent scalar cell metric calculator for parity checks."""
    p = np.asarray(pred_1d, dtype=np.float64)
    o = np.asarray(obs_1d, dtype=np.float64)
    diff = p - o
    bias = float(np.mean(diff))
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    obs_const = bool(np.all(o == o[0]))
    pred_const = bool(np.all(p == p[0]))
    p_s = p - p[0]
    o_s = o - o[0]
    p_c = p_s - float(np.mean(p_s))
    o_c = o_s - float(np.mean(o_s))
    obs_var = 0.0 if obs_const else float(np.mean(o_c * o_c))
    pred_var = 0.0 if pred_const else float(np.mean(p_c * p_c))
    obs_sd = math.sqrt(obs_var)
    pred_sd = math.sqrt(pred_var)
    sd_ratio = pred_sd / obs_sd if obs_sd > 0.0 else math.nan
    nrmse = rmse / obs_sd if obs_sd > 0.0 else math.nan
    if obs_sd > 0.0 and pred_sd > 0.0:
        cov = float(np.mean(p_c * o_c))
        r = max(-1.0, min(1.0, cov / (pred_sd * obs_sd)))
        mse_reg = (pred_sd - r * obs_sd) ** 2
        mse_uncorr = obs_var * (1.0 - r ** 2)
    else:
        r = math.nan
        mse_reg = math.nan
        mse_uncorr = math.nan
    return {
        "r": r,
        "rmse": rmse,
        "mse": mse,
        "bias": bias,
        "obs_sd": obs_sd,
        "pred_sd": pred_sd,
        "sd_ratio": sd_ratio,
        "nrmse": nrmse,
        "mse_bias2": bias ** 2,
        "mse_reg": mse_reg,
        "mse_uncorr": mse_uncorr,
    }


def _brute_force_bootstrap(
    ens_preds: dict[str, object],
    truth: object,
    cand: str,
    ref: str,
    lead_lo: int,
    lead_hi: int,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, object]]:
    """Naive circular 3-year block bootstrap via explicit year indexing."""
    n_blocks = (mm.N_YEARS + mm.BLOCK_LEN - 1) // mm.BLOCK_LEN
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, mm.N_YEARS, size=(n_boot, n_blocks))
    offsets = np.arange(mm.BLOCK_LEN, dtype=np.int64)
    metrics = ("r", "rmse", "mse", "mse_bias2", "mse_reg", "mse_uncorr")
    draws = {k: np.empty(n_boot, dtype=np.float64) for k in metrics}

    cp = ens_preds[cand]
    rp = ens_preds[ref]
    for b in range(n_boot):
        idx = ((starts[b, :, None] + offsets[None, :]) % mm.N_YEARS).ravel()[: mm.N_YEARS]
        c_vals = {k: [] for k in metrics}
        r_vals = {k: [] for k in metrics}
        for l_idx in range(lead_lo - mm.MIN_LEAD, lead_hi - mm.MIN_LEAD + 1):
            for s_idx in range(mm.N_SEASONS):
                o_b = truth[idx, s_idx, l_idx]
                cs = _brute_force_cell_stats(cp[idx, s_idx, l_idx], o_b)
                rs = _brute_force_cell_stats(rp[idx, s_idx, l_idx], o_b)
                for k in metrics:
                    c_vals[k].append(cs[k])
                    r_vals[k].append(rs[k])
        for k in metrics:
            draws[k][b] = float(np.mean(c_vals[k])) - float(np.mean(r_vals[k]))

    out: dict[str, dict[str, object]] = {}
    for k in metrics:
        arr = draws[k]
        fin = arr[np.isfinite(arr)]
        n_undef = int(n_boot - fin.size)
        if fin.size == 0:
            out[k] = {
                "lo": math.nan,
                "hi": math.nan,
                "bonf_lo": math.nan,
                "bonf_hi": math.nan,
                "n_undef": n_undef,
            }
        else:
            lo, hi = np.percentile(fin, [2.5, 97.5])
            b_lo, b_hi = np.percentile(fin, [0.625, 99.375])
            out[k] = {
                "lo": float(lo),
                "hi": float(hi),
                "bonf_lo": float(b_lo),
                "bonf_hi": float(b_hi),
                "n_undef": n_undef,
            }
    return out


class TestNoNumpyImport(unittest.TestCase):
    def test_module_imports_without_numpy_and_fails_cleanly_on_run(self) -> None:
        metrics_path = Path(mm.__file__).resolve()
        spec = importlib.util.spec_from_file_location("_metrics_no_numpy_test", metrics_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"numpy": None}):
            spec.loader.exec_module(module)
            self.assertEqual(module.DEFAULT_SEED, 20261226)
            self.assertEqual(len(module.BANDS), 8)
            with self.assertRaises(ImportError):
                module.run_metrics({}, None, "B", "unused_out_dir_check")


@unittest.skipIf(np is None, "numpy not installed")
class TestMemoryMetrics(unittest.TestCase):
    def _assert_close_or_both_nan(self, a: float, b: float, tol: float = 1e-11) -> None:
        if math.isnan(b):
            self.assertTrue(math.isnan(a), f"Expected NaN, got {a}")
        else:
            self.assertTrue(math.isfinite(a), f"Expected finite {b}, got {a}")
            self.assertAlmostEqual(a, b, delta=tol)

    def _assert_comparison_row_close(
        self, row_a: dict[str, str], row_b: dict[str, str], tol: float = 1e-12
    ) -> None:
        exact_cols = {
            "model",
            "reference",
            "band",
            "is_primary_test",
            "n_boot",
            "r_n_undef_boot",
            "rmse_n_undef_boot",
            "mse_n_undef_boot",
            "mse_bias2_n_undef_boot",
            "mse_reg_n_undef_boot",
            "mse_uncorr_n_undef_boot",
        }
        self.assertEqual(set(row_a.keys()), set(row_b.keys()))
        for col in row_a:
            va, vb = row_a[col], row_b[col]
            if col in exact_cols or va == "" or vb == "":
                self.assertEqual(va, vb, col)
            else:
                fa, fb = float(va), float(vb)
                if math.isnan(fb):
                    self.assertTrue(math.isnan(fa), col)
                else:
                    self.assertTrue(
                        math.isclose(fa, fb, rel_tol=tol, abs_tol=tol),
                        f"{col}: {fa!r} != {fb!r}",
                    )

    def test_hand_calculated_cell_stats_and_mse_decomposition(self) -> None:
        t, u = _orth_basis()
        # obs = t (mean 0, sd 1); pred = 0.25 + 0.6*t + 0.8*u (mean 0.25, sd 1, r = 0.6)
        obs_1d = t
        pred_1d = 0.25 + 0.6 * t + 0.8 * u
        truth = np.broadcast_to(obs_1d[:, None, None], (mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS)).copy()
        ens = np.broadcast_to(pred_1d[:, None, None], truth.shape).copy()
        # Five identical members so ensemble mean equals ens and spread is 0.
        pred_dict = {"B": np.repeat(ens[None, ...], mm.N_MEMBERS, axis=0)}

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            res = mm.run_metrics(pred_dict, truth, "B", out_dir, n_boot=8, seed=7)
            self.assertEqual(tuple(res["files_written"]), EXPECTED_FILES)
            self.assertFalse(res["gate"]["advance_authorized"])

            cells = _read_csv_rows(out_dir / "cells.csv")
            self.assertEqual(len(cells), mm.N_CELLS)
            c0 = cells[0]
            # Expected: bias=0.25, mse=0.25^2 + (0.6-1)^2 + 0.8^2 = 0.0625 + 0.16 + 0.64 = 0.8625
            # mse_reg=(1 - 0.6)^2=0.16, mse_uncorr=1*(1 - 0.36)=0.64
            self.assertAlmostEqual(float(c0["r"]), 0.6, places=12)
            self.assertAlmostEqual(float(c0["bias"]), 0.25, places=12)
            self.assertAlmostEqual(float(c0["obs_sd"]), 1.0, places=12)
            self.assertAlmostEqual(float(c0["pred_sd"]), 1.0, places=12)
            self.assertAlmostEqual(float(c0["sd_ratio"]), 1.0, places=12)
            self.assertAlmostEqual(float(c0["mse"]), 0.8625, places=12)
            self.assertAlmostEqual(float(c0["rmse"]), math.sqrt(0.8625), places=12)
            self.assertAlmostEqual(float(c0["nrmse"]), math.sqrt(0.8625), places=12)
            self.assertAlmostEqual(float(c0["mse_bias2"]), 0.0625, places=12)
            self.assertAlmostEqual(float(c0["mse_reg"]), 0.16, places=12)
            self.assertAlmostEqual(float(c0["mse_uncorr"]), 0.64, places=12)
            self.assertLess(abs(float(c0["mse_decomp_err"])), 1e-12)
            self.assertEqual(int(c0["n_r_undef"]), 0)

    def test_mean_order_and_mean_rmse_vs_sqrt_mean_mse(self) -> None:
        t, u = _orth_basis()
        truth = np.broadcast_to(t[:, None, None], (mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS)).copy()
        members = np.empty((mm.N_MEMBERS, mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS), dtype=np.float64)
        # Opposing orthogonal noise cancels in the ensemble mean.
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
        for m_idx, amp in enumerate(offsets):
            members[m_idx] = (t + amp * u)[:, None, None]
        # Make one lead have a different constant bias so cell RMSEs vary across leads.
        members[:, :, :, 0] += 1.5

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            mm.run_metrics({"B": members}, truth, "B", out_dir, n_boot=6, seed=11)

            bands = _read_csv_rows(out_dir / "bands.csv")
            b_all = next(r for r in bands if r["model"] == "B" and r["band"] == "2-23")
            seeds = [r for r in _read_csv_rows(out_dir / "seeds.csv") if r["band"] == "2-23"]
            mean_seed_r = float(np.mean([float(r["r"]) for r in seeds]))
            mean_seed_mse = float(np.mean([float(r["mse"]) for r in seeds]))

            # Ensemble mean equals exact truth on leads 3..23 and truth + 1.5 on lead 2.
            expected_rmse = (1.5 * 12 + 0.0 * (264 - 12)) / 264.0
            expected_mse = (2.25 * 12 + 0.0 * (264 - 12)) / 264.0
            self.assertAlmostEqual(float(b_all["r"]), 1.0, places=12)
            self.assertGreater(float(b_all["r"]) - mean_seed_r, 0.25)
            self.assertAlmostEqual(float(b_all["rmse"]), expected_rmse, places=12)
            self.assertAlmostEqual(float(b_all["mse"]), expected_mse, places=12)
            self.assertGreater(math.sqrt(float(b_all["mse"])) - float(b_all["rmse"]), 0.15)
            # Check member_mean_mse - ens_mse == ens_var across all 8 bands.
            for row in bands:
                gap = float(row["member_mean_mse"]) - float(row["mse"])
                self.assertAlmostEqual(gap, float(row["ens_spread_gap"]), places=12)
                self.assertAlmostEqual(gap, float(row["ens_var"]), places=12)
                self.assertLess(abs(float(row["ens_decomp_err"])), 1e-12)
            self.assertAlmostEqual(float(b_all["member_mean_mse"]), mean_seed_mse, places=12)

    def test_ensemble_variance_decomposition_and_ham_blank(self) -> None:
        pred, truth = _make_base_dataset(2026)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            mm.run_metrics(pred, truth, "B", out_dir, n_boot=10, seed=5)
            bands = _read_csv_rows(out_dir / "bands.csv")
            self.assertEqual(len(bands), 4 * 8)
            for row in bands:
                if row["model"] == "Ham":
                    self.assertEqual(row["member_mean_mse"], "")
                    self.assertEqual(row["ens_var"], "")
                    self.assertEqual(row["ens_spread_gap"], "")
                    self.assertEqual(row["ens_decomp_err"], "")
                else:
                    gap = float(row["member_mean_mse"]) - float(row["mse"])
                    self.assertAlmostEqual(gap, float(row["ens_var"]), places=12)
                    self.assertLess(abs(float(row["ens_decomp_err"])), 1e-12)
                self.assertLess(abs(float(row["mse_decomp_err"])), 1e-12)

    def test_origin_month_and_season_formula(self) -> None:
        pred, truth = _make_base_dataset(99)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            mm.run_metrics({"B": pred["B"]}, truth, "B", out_dir, n_boot=6, seed=3)

            cells = _read_csv_rows(out_dir / "cells.csv")
            cell_map = {(int(r["lead"]), int(r["season"])): r for r in cells}
            # Explicit wrap-around checks: ((season - lead) % 12) + 1
            self.assertEqual(int(cell_map[(2, 1)]["origin_month"]), 12)
            self.assertEqual(cell_map[(2, 1)]["origin_season"], "OND")
            self.assertEqual(int(cell_map[(2, 2)]["origin_month"]), 1)
            self.assertEqual(cell_map[(2, 2)]["origin_season"], "JFM")
            self.assertEqual(int(cell_map[(23, 1)]["origin_month"]), 3)
            self.assertEqual(cell_map[(23, 1)]["origin_season"], "JFM")
            self.assertEqual(int(cell_map[(13, 12)]["origin_month"]), 12)
            self.assertEqual(cell_map[(13, 12)]["origin_season"], "OND")
            self.assertEqual(int(cell_map[(5, 10)]["origin_month"]), 6)
            self.assertEqual(cell_map[(5, 10)]["origin_season"], "AMJ")
            self.assertEqual(int(cell_map[(5, 12)]["origin_month"]), 8)
            self.assertEqual(cell_map[(5, 12)]["origin_season"], "JAS")

            origins = _read_csv_rows(out_dir / "origins.csv")
            self.assertEqual(len(origins), len(EXPECTED_BANDS) * 4)
            band_bounds = dict((b, (lo, hi)) for b, lo, hi in mm.BANDS)
            for row in origins:
                lo, hi = band_bounds[row["band"]]
                os_name = row["origin_season"]
                subset = [
                    r
                    for r in cells
                    if lo <= int(r["lead"]) <= hi and r["origin_season"] == os_name
                ]
                self.assertEqual(int(row["n_cells"]), len(subset))
                self.assertEqual(len(subset), (hi - lo + 1) * 3)
                self.assertAlmostEqual(
                    float(row["r"]),
                    float(np.mean([float(r["r"]) for r in subset])),
                    places=12,
                )
                self.assertAlmostEqual(
                    float(row["rmse"]),
                    float(np.mean([float(r["rmse"]) for r in subset])),
                    places=12,
                )

    def test_seeds_loo_permutation_invariance_and_single_seed_driver(self) -> None:
        t, u = _orth_basis()
        truth = np.broadcast_to(t[:, None, None], (mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS)).copy()
        # B is moderately good; C has 4 weak members and 1 super-accurate outlier member (idx 3).
        b_mem = np.repeat((0.6 * t + 0.5 * u)[None, :, None, None], mm.N_MEMBERS, axis=0)
        b_mem = np.broadcast_to(b_mem, (mm.N_MEMBERS,) + truth.shape).copy()

        c_mem = np.repeat((0.2 * t + 0.9 * u)[None, :, None, None], mm.N_MEMBERS, axis=0)
        c_mem = np.broadcast_to(c_mem, (mm.N_MEMBERS,) + truth.shape).copy()
        c_mem[3] = (2.4 * t - 3.6 * u)[:, None, None]  # Cancels orthogonal error in 5-member mean.

        perm = [3, 0, 4, 1, 2]
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "orig"
            out2 = Path(tmp) / "perm"
            mm.run_metrics({"B": b_mem, "C": c_mem}, truth, "B", out1, n_boot=6, seed=21)
            mm.run_metrics(
                {"B": b_mem[perm], "C": c_mem[perm]}, truth, "B", out2, n_boot=6, seed=21
            )

            bands1 = {
                (r["model"], r["band"]): r for r in _read_csv_rows(out1 / "bands.csv")
            }
            bands2 = {
                (r["model"], r["band"]): r for r in _read_csv_rows(out2 / "bands.csv")
            }
            for key in bands1:
                for col in ("r", "rmse", "mse", "member_mean_mse", "ens_var"):
                    self.assertAlmostEqual(
                        float(bands1[key][col]), float(bands2[key][col]), places=12
                    )

            # Full 5-member C beats B; dropping seed 3 collapses C below B.
            self.assertGreater(
                float(bands1[("C", "2-23")]["r"]), float(bands1[("B", "2-23")]["r"])
            )
            self.assertLess(
                float(bands1[("C", "2-23")]["rmse"]), float(bands1[("B", "2-23")]["rmse"])
            )
            loo = [
                r
                for r in _read_csv_rows(out1 / "seeds_loo.csv")
                if r["model"] == "C" and r["band"] == "2-23"
            ]
            self.assertEqual(len(loo), mm.N_MEMBERS)
            drop3 = next(r for r in loo if int(r["dropped_seed"]) == 3)
            drop0 = next(r for r in loo if int(r["dropped_seed"]) == 0)
            self.assertLess(float(drop3["r"]), float(bands1[("B", "2-23")]["r"]))
            self.assertGreater(float(drop3["rmse"]), float(bands1[("B", "2-23")]["rmse"]))
            self.assertLess(float(drop3["delta_r_vs_full"]), -0.5)
            self.assertGreater(float(drop0["r"]), float(bands1[("B", "2-23")]["r"]))

    def test_constant_series_no_spurious_r_and_blocks_gate(self) -> None:
        t, u = _orth_basis()
        truth = np.broadcast_to(t[:, None, None], (mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS)).copy()
        # Make cell (season=1, lead=2) have constant obs=0.3 (tests float64 mean roundoff).
        truth[:, 0, 0] = 0.3

        ham = np.broadcast_to((0.5 * t + 0.5 * u)[:, None, None], truth.shape).copy()
        hu = np.repeat(ham[None, ...], mm.N_MEMBERS, axis=0)
        b_arr = np.broadcast_to((0.95 * t + 0.05 * u)[:, None, None], truth.shape).copy()
        b_mem = np.repeat(b_arr[None, ...], mm.N_MEMBERS, axis=0)
        # Also make cell (season=2, lead=2) have constant pred=0.5 while obs varies.
        b_mem[:, :, 1, 0] = 0.5

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "const_run"
            res = mm.run_metrics(
                {"B": b_mem, "Hu": hu, "Ham": ham}, truth, "B", out_dir, n_boot=12, seed=19
            )
            cells = {
                (r["model"], int(r["lead"]), int(r["season"])): r
                for r in _read_csv_rows(out_dir / "cells.csv")
            }
            c_obs_const = cells[("B", 2, 1)]
            self.assertEqual(float(c_obs_const["obs_sd"]), 0.0)
            self.assertTrue(math.isnan(float(c_obs_const["r"])))
            self.assertTrue(math.isnan(float(c_obs_const["sd_ratio"])))
            self.assertTrue(math.isnan(float(c_obs_const["nrmse"])))
            self.assertTrue(math.isnan(float(c_obs_const["mse_reg"])))
            self.assertTrue(math.isnan(float(c_obs_const["mse_uncorr"])))
            self.assertTrue(math.isfinite(float(c_obs_const["bias"])))
            self.assertTrue(math.isfinite(float(c_obs_const["mse"])))
            self.assertTrue(math.isfinite(float(c_obs_const["rmse"])))
            self.assertEqual(int(c_obs_const["n_r_undef"]), 1)

            c_pred_const = cells[("B", 2, 2)]
            self.assertEqual(float(c_pred_const["pred_sd"]), 0.0)
            self.assertEqual(float(c_pred_const["sd_ratio"]), 0.0)
            self.assertTrue(math.isfinite(float(c_pred_const["nrmse"])))
            self.assertTrue(math.isnan(float(c_pred_const["r"])))
            self.assertTrue(math.isnan(float(c_pred_const["mse_reg"])))
            self.assertTrue(math.isnan(float(c_pred_const["mse_uncorr"])))
            self.assertEqual(int(c_pred_const["n_r_undef"]), 1)

            gate = res["gate"]
            self.assertFalse(gate["coverage_met"])
            self.assertFalse(gate["advance_authorized"])
            self.assertFalse(gate["primary_vs_ham"]["all_cells_finite"])
            self.assertFalse(gate["primary_vs_ham"]["global_win"])
            self.assertIsNone(gate["primary_vs_ham"]["delta_r"])
            self.assertEqual(gate["undefined_summary"]["B"]["n_r_undef"], 2)
            self.assertEqual(gate["undefined_summary"]["Ham"]["n_r_undef"], 1)

            # All-constant cell bootstrap count equals n_boot and CIs are NaN.
            comps = {
                (r["model"], r["reference"], r["band"]): r
                for r in _read_csv_rows(out_dir / "comparisons.csv")
            }
            bh_all = comps[("B", "Ham", "2-23")]
            self.assertEqual(int(bh_all["r_n_undef_boot"]), 12)
            self.assertTrue(math.isnan(float(bh_all["r_lo"])))
            self.assertTrue(math.isnan(float(bh_all["r_hi"])))
            self.assertTrue(math.isnan(float(bh_all["r_bonf_lo"])))
            self.assertTrue(math.isnan(float(bh_all["r_bonf_hi"])))

    def test_bootstrap_matches_brute_force_and_bonferroni(self) -> None:
        pred, truth = _make_base_dataset(2027)
        n_boot = 30
        seed = 20261226
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "boot_run"
            mm.run_metrics(pred, truth, "B", out_dir, n_boot=n_boot, seed=seed)
            ens_preds = {
                k: (np.mean(v, axis=0) if v.ndim == 4 else v) for k, v in pred.items()
            }
            comps = _read_csv_rows(out_dir / "comparisons.csv")
            band_bounds = dict((b, (lo, hi)) for b, lo, hi in mm.BANDS)

            for row in comps:
                cand, ref, band = row["model"], row["reference"], row["band"]
                lo, hi = band_bounds[band]
                bf = _brute_force_bootstrap(ens_preds, truth, cand, ref, lo, hi, n_boot, seed)
                self._assert_close_or_both_nan(float(row["r_lo"]), bf["r"]["lo"])
                self._assert_close_or_both_nan(float(row["r_hi"]), bf["r"]["hi"])
                self._assert_close_or_both_nan(float(row["rmse_lo"]), bf["rmse"]["lo"])
                self._assert_close_or_both_nan(float(row["rmse_hi"]), bf["rmse"]["hi"])
                self._assert_close_or_both_nan(float(row["mse_lo"]), bf["mse"]["lo"])
                self._assert_close_or_both_nan(float(row["mse_hi"]), bf["mse"]["hi"])
                self._assert_close_or_both_nan(
                    float(row["mse_bias2_lo"]), bf["mse_bias2"]["lo"]
                )
                self._assert_close_or_both_nan(
                    float(row["mse_bias2_hi"]), bf["mse_bias2"]["hi"]
                )
                self._assert_close_or_both_nan(float(row["mse_reg_lo"]), bf["mse_reg"]["lo"])
                self._assert_close_or_both_nan(float(row["mse_reg_hi"]), bf["mse_reg"]["hi"])
                self._assert_close_or_both_nan(
                    float(row["mse_uncorr_lo"]), bf["mse_uncorr"]["lo"]
                )
                self._assert_close_or_both_nan(
                    float(row["mse_uncorr_hi"]), bf["mse_uncorr"]["hi"]
                )
                self.assertEqual(int(row["r_n_undef_boot"]), bf["r"]["n_undef"])
                self.assertEqual(int(row["n_boot"]), n_boot)

                delta_sum = (
                    float(row["delta_mse_bias2"])
                    + float(row["delta_mse_reg"])
                    + float(row["delta_mse_uncorr"])
                )
                self.assertAlmostEqual(float(row["delta_mse"]), delta_sum, places=12)

                is_pg = cand == "B" and ref in ("Ham", "Hu") and band == "2-23"
                self.assertEqual(row["is_primary_test"], "True" if is_pg else "False")
                if is_pg:
                    self._assert_close_or_both_nan(float(row["r_bonf_lo"]), bf["r"]["bonf_lo"])
                    self._assert_close_or_both_nan(float(row["r_bonf_hi"]), bf["r"]["bonf_hi"])
                    self._assert_close_or_both_nan(
                        float(row["rmse_bonf_lo"]), bf["rmse"]["bonf_lo"]
                    )
                    self._assert_close_or_both_nan(
                        float(row["rmse_bonf_hi"]), bf["rmse"]["bonf_hi"]
                    )
                else:
                    self.assertEqual(row["r_bonf_lo"], "")
                    self.assertEqual(row["r_bonf_hi"], "")
                    self.assertEqual(row["rmse_bonf_lo"], "")
                    self.assertEqual(row["rmse_bonf_hi"], "")

    def test_bootstrap_outlier_constant_draws_match_brute_force(self) -> None:
        # Most years equal 0.3; only 3 consecutive years jump to 1.0, so many 3-year
        # block draws miss the spike and become strictly constant (undefined r).
        rng = np.random.default_rng(77)
        truth = rng.normal(0.0, 1.0, size=(mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS))
        truth[:, 0, 0] = 0.3
        truth[10:13, 0, 0] = 1.0

        ham = 0.5 * truth + rng.normal(0.0, 0.5, size=truth.shape)
        b_mem = np.repeat(
            (0.7 * truth + rng.normal(0.0, 0.4, size=truth.shape))[None, ...],
            mm.N_MEMBERS,
            axis=0,
        )
        n_boot = 60
        seed = 4242
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outlier"
            mm.run_metrics({"B": b_mem, "Ham": ham}, truth, "B", out_dir, n_boot=n_boot, seed=seed)
            ens_preds = {"B": np.mean(b_mem, axis=0), "Ham": ham}
            bf = _brute_force_bootstrap(ens_preds, truth, "B", "Ham", 2, 6, n_boot, seed)
            self.assertGreater(bf["r"]["n_undef"], 0)
            self.assertLess(bf["r"]["n_undef"], n_boot)
            comps = _read_csv_rows(out_dir / "comparisons.csv")
            row = next(
                r
                for r in comps
                if r["model"] == "B" and r["reference"] == "Ham" and r["band"] == "2-6"
            )
            self.assertEqual(int(row["r_n_undef_boot"]), bf["r"]["n_undef"])
            self.assertEqual(int(row["mse_reg_n_undef_boot"]), bf["mse_reg"]["n_undef"])
            self.assertEqual(int(row["mse_uncorr_n_undef_boot"]), bf["mse_uncorr"]["n_undef"])
            self._assert_close_or_both_nan(float(row["r_lo"]), bf["r"]["lo"])
            self._assert_close_or_both_nan(float(row["r_hi"]), bf["r"]["hi"])
            self._assert_close_or_both_nan(float(row["rmse_lo"]), bf["rmse"]["lo"])
            self._assert_close_or_both_nan(float(row["rmse_hi"]), bf["rmse"]["hi"])

    def test_bootstrap_large_offset_and_near_constant_draws_match_brute_force(self) -> None:
        rng = np.random.default_rng(1234)
        truth = rng.normal(0.0, 1.0, size=(mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS))
        ham = 0.5 * truth + rng.normal(0.0, 0.5, size=truth.shape)
        b_ens = 0.7 * truth + rng.normal(0.0, 0.4, size=truth.shape)

        # Cell (season=1, lead=2): large constant offset 1000.0 with 1e-5 variation on 3 years.
        truth[:, 0, 0] = 1000.0
        truth[10:13, 0, 0] = np.array([1000.0 + 1.0e-5, 1000.0 + 2.0e-5, 1000.0 + 1.5e-5])
        ham[:, 0, 0] = 1000.0
        ham[10:13, 0, 0] = np.array([1000.0 + 0.8e-5, 1000.0 + 2.4e-5, 1000.0 + 1.1e-5])
        b_ens[:, 0, 0] = 1000.0
        b_ens[10:13, 0, 0] = np.array([1000.0 + 1.2e-5, 1000.0 + 1.9e-5, 1000.0 + 1.6e-5])

        # Cell (season=2, lead=2): baseline 0.3 with large 100.0 spike on 3 years.
        truth[:, 1, 0] = 0.3
        truth[10:13, 1, 0] = np.array([100.0, 102.0, 99.0])
        ham[:, 1, 0] = 0.3
        ham[10:13, 1, 0] = np.array([98.0, 103.0, 101.0])
        b_ens[:, 1, 0] = 0.3
        b_ens[10:13, 1, 0] = np.array([101.0, 101.5, 98.5])

        b_mem = np.repeat(b_ens[None, ...], mm.N_MEMBERS, axis=0)

        # Direct _weighted_moments check on constant and near-constant non-constant draws.
        col_big_spike = np.full(mm.N_YEARS, 0.3, dtype=np.float64)
        col_big_spike[10:13] = 100.0
        col_offset = np.full(mm.N_YEARS, 1000.0, dtype=np.float64)
        col_offset[10:13] = 1000.0 + 1.0e-5
        col_mixed = np.full(mm.N_YEARS, 0.3, dtype=np.float64)
        col_mixed[5] = 0.3 + 1.0e-7
        col_mixed[10:13] = 100.0
        x_mat = np.column_stack([col_big_spike, col_offset, col_mixed])

        counts = np.zeros((2, mm.N_YEARS), dtype=np.int64)
        # Draw 0: strictly misses [10:13], hits year 5 once (col 0,1 constant; col 2 non-constant).
        counts[0, 0] = 33
        counts[0, 5] = 1
        # Draw 1: hits year 10 once and year 0 thirty-three times (all non-constant).
        counts[1, 0] = 33
        counts[1, 10] = 1
        w = counts.astype(np.float64) / float(mm.N_YEARS)
        _mu, var, _xm, _xc, suspect = mm._weighted_moments(x_mat, counts, w, np)
        self.assertTrue(bool(suspect[0, 0]))
        self.assertTrue(bool(suspect[0, 1]))
        self.assertTrue(bool(suspect[0, 2]))
        self.assertEqual(float(var[0, 0]), 0.0)
        self.assertEqual(float(var[0, 1]), 0.0)
        exp_var_mixed = (1.0 / 34.0) * (33.0 / 34.0) * ((col_mixed[5] - col_mixed[0]) ** 2)
        self.assertGreater(float(var[0, 2]), 0.0)
        self.assertTrue(math.isclose(float(var[0, 2]), exp_var_mixed, rel_tol=1e-12, abs_tol=0.0))
        exp_var_offset = (1.0 / 34.0) * (33.0 / 34.0) * ((col_offset[10] - col_offset[0]) ** 2)
        self.assertTrue(math.isclose(float(var[1, 1]), exp_var_offset, rel_tol=1e-12, abs_tol=0.0))

        n_boot = 60
        seed = 5150
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "near_const"
            mm.run_metrics({"B": b_mem, "Ham": ham}, truth, "B", out_dir, n_boot=n_boot, seed=seed)
            bf = _brute_force_bootstrap(
                {"B": np.mean(b_mem, axis=0), "Ham": ham}, truth, "B", "Ham", 2, 6, n_boot, seed
            )
            self.assertGreater(bf["r"]["n_undef"], 0)
            self.assertLess(bf["r"]["n_undef"], n_boot)
            row = next(
                r
                for r in _read_csv_rows(out_dir / "comparisons.csv")
                if r["model"] == "B" and r["reference"] == "Ham" and r["band"] == "2-6"
            )
            self.assertEqual(int(row["r_n_undef_boot"]), bf["r"]["n_undef"])
            self.assertEqual(int(row["mse_reg_n_undef_boot"]), bf["mse_reg"]["n_undef"])
            self.assertEqual(int(row["mse_uncorr_n_undef_boot"]), bf["mse_uncorr"]["n_undef"])
            for k in ("r", "rmse", "mse", "mse_bias2", "mse_reg", "mse_uncorr"):
                self._assert_close_or_both_nan(float(row[f"{k}_lo"]), bf[k]["lo"])
                self._assert_close_or_both_nan(float(row[f"{k}_hi"]), bf[k]["hi"])

    def test_bootstrap_determinism_independent_of_extra_models(self) -> None:
        pred, truth = _make_base_dataset(314)
        rng = np.random.default_rng(315)
        extra = np.repeat(
            (0.6 * truth + rng.normal(0.0, 0.5, size=truth.shape))[None, ...],
            mm.N_MEMBERS,
            axis=0,
        )
        pred_ext = dict(pred)
        pred_ext["M_extra"] = extra

        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "r1"
            out2 = Path(tmp) / "r2"
            mm.run_metrics(pred, truth, "B", out1, n_boot=25, seed=20261226)
            mm.run_metrics(pred_ext, truth, "B", out2, n_boot=25, seed=20261226)
            c1 = {
                (r["model"], r["reference"], r["band"]): r
                for r in _read_csv_rows(out1 / "comparisons.csv")
            }
            c2 = {
                (r["model"], r["reference"], r["band"]): r
                for r in _read_csv_rows(out2 / "comparisons.csv")
            }
            self._assert_comparison_row_close(c1[("C", "B", "2-23")], c2[("C", "B", "2-23")])
            self._assert_comparison_row_close(
                c1[("B", "Ham", "13-23")], c2[("B", "Ham", "13-23")]
            )

            out_chunk = Path(tmp) / "r_small_chunk"
            with mock.patch.object(mm, "BOOTSTRAP_CHUNK_SIZE", 11):
                mm.run_metrics(pred, truth, "B", out_chunk, n_boot=25, seed=20261226)
            c_small = {
                (r["model"], r["reference"], r["band"]): r
                for r in _read_csv_rows(out_chunk / "comparisons.csv")
            }
            self.assertEqual(set(c1.keys()), set(c_small.keys()))
            for key in c1:
                self._assert_comparison_row_close(c1[key], c_small[key])

    def _build_pair_arrays(
        self, mode: str
    ) -> tuple[object, object, object]:
        t, u = _orth_basis()
        truth = np.broadcast_to(t[:, None, None], (mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS)).copy()
        ref = np.broadcast_to((0.6 * t + 0.4 * u)[:, None, None], truth.shape).copy()
        cand = np.broadcast_to((0.9 * t + 0.1 * u)[:, None, None], truth.shape).copy()
        lose = (0.2 * t + 0.9 * u)
        strong_lose = (0.05 * t + 0.95 * u)
        mild_lose = (0.58 * t + 0.42 * u)

        if mode == "exact_pass":
            cand[:, :, 0] = lose[:, None]
            cand[:, :, 1] = lose[:, None]
            cand[:, 0, :] = lose[:, None]
            for s_idx, l_idx in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]:
                cand[:, s_idx, l_idx] = lose
        elif mode == "cell_211":
            cand[:, :, 0] = lose[:, None]
            cand[:, :, 1] = lose[:, None]
            cand[:, 0, :] = lose[:, None]
            for s_idx, l_idx in [
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 8),
                (8, 9),
                (9, 10),
            ]:
                cand[:, s_idx, l_idx] = lose
        elif mode == "lead_19":
            for l_idx in (0, 1, 2):
                for s_idx in range(6):
                    cand[:, s_idx, l_idx] = strong_lose
            for l_idx in range(3, mm.N_LEADS):
                cand[:, 0, l_idx] = mild_lose
        elif mode == "season_10":
            for s_idx in (0, 1):
                for l_idx in range(11):
                    cand[:, s_idx, l_idx] = strong_lose
        elif mode == "tie":
            cand[:] = ref
        else:
            raise ValueError(mode)
        return truth, ref, cand

    def test_coverage_and_gate_boundaries(self) -> None:
        cases = [
            ("exact_pass", 20, 11, 212, True, True),
            ("cell_211", 20, 11, 211, True, False),
            ("lead_19", 19, 11, 227, True, False),
            ("season_10", 22, 10, 242, True, False),
            ("tie", 0, 0, 0, False, False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for mode, exp_l, exp_s, exp_c, exp_gw, exp_met in cases:
                truth, ref, cand = self._build_pair_arrays(mode)
                b_mem = np.repeat(cand[None, ...], mm.N_MEMBERS, axis=0)
                hu_mem = np.repeat(ref[None, ...], mm.N_MEMBERS, axis=0)
                res = mm.run_metrics(
                    {"B": b_mem, "Hu": hu_mem, "Ham": ref},
                    truth,
                    "B",
                    Path(tmp) / f"case_{mode}",
                    n_boot=5,
                    seed=9,
                )
                gate = res["gate"]
                vh = gate["primary_vs_ham"]
                self.assertEqual(vh["lead_wins"], exp_l, mode)
                self.assertEqual(vh["season_wins"], exp_s, mode)
                self.assertEqual(vh["cell_wins"], exp_c, mode)
                self.assertEqual(vh["global_win"], exp_gw, mode)
                self.assertEqual(vh["coverage_met"], exp_met, mode)
                self.assertEqual(gate["coverage_met"], exp_met, mode)
                self.assertFalse(gate["advance_authorized"], mode)

                if mode == "exact_pass":
                    cov_rows = _read_csv_rows(Path(tmp) / f"case_{mode}" / "coverage.csv")
                    sub = next(
                        r
                        for r in cov_rows
                        if r["model"] == "B" and r["reference"] == "Ham" and r["band"] == "7-12"
                    )
                    self.assertEqual(int(sub["lead_wins"]), 6)
                    self.assertEqual(int(sub["lead_total"]), 6)
                    self.assertEqual(int(sub["season_wins"]), 11)
                    self.assertEqual(int(sub["season_total"]), 12)
                    self.assertEqual(int(sub["cell_wins"]), 61)
                    self.assertEqual(int(sub["cell_total"]), 72)
                    self.assertEqual(sub["global_win"], "True")
                    self.assertEqual(sub["coverage_met"], "")

            # Passing Ham only (failing Hu) must keep coverage_met=False.
            truth, ref_pass, cand = self._build_pair_arrays("exact_pass")
            hu_strong = np.repeat(cand[None, ...], mm.N_MEMBERS, axis=0)
            b_mem = np.repeat(cand[None, ...], mm.N_MEMBERS, axis=0)
            res_ham_only = mm.run_metrics(
                {"B": b_mem, "Hu": hu_strong, "Ham": ref_pass},
                truth,
                "B",
                Path(tmp) / "ham_only",
                n_boot=5,
                seed=9,
            )
            self.assertTrue(res_ham_only["gate"]["primary_vs_ham"]["coverage_met"])
            self.assertFalse(res_ham_only["gate"]["primary_vs_hu"]["coverage_met"])
            self.assertFalse(res_ham_only["gate"]["coverage_met"])
            self.assertFalse(res_ham_only["gate"]["advance_authorized"])

            # Missing Ham must keep coverage_met=False.
            res_no_ham = mm.run_metrics(
                {"B": b_mem, "Hu": np.repeat(ref_pass[None, ...], mm.N_MEMBERS, axis=0)},
                truth,
                "B",
                Path(tmp) / "no_ham",
                n_boot=5,
                seed=9,
            )
            self.assertTrue(res_no_ham["gate"]["primary_vs_hu"]["coverage_met"])
            self.assertFalse(res_no_ham["gate"]["primary_vs_ham"]["present"])
            self.assertFalse(res_no_ham["gate"]["primary_vs_ham"]["coverage_met"])
            self.assertFalse(res_no_ham["gate"]["coverage_met"])

    def test_primary_is_ham_or_hu_disables_primary_test_and_gate(self) -> None:
        pred, truth = _make_base_dataset(246)
        with tempfile.TemporaryDirectory() as tmp:
            for primary_ref in ("Ham", "Hu"):
                out_dir = Path(tmp) / f"primary_{primary_ref}"
                res = mm.run_metrics(pred, truth, primary_ref, out_dir, n_boot=10, seed=17)
                gate = res["gate"]
                self.assertFalse(gate["coverage_met"])
                self.assertFalse(gate["advance_authorized"])
                if primary_ref == "Ham":
                    self.assertEqual(gate["primary_vs_ham"]["reason"], "self_reference")
                    self.assertEqual(gate["primary_vs_hu"]["reason"], "primary_is_reference")
                else:
                    self.assertEqual(gate["primary_vs_hu"]["reason"], "self_reference")
                    self.assertEqual(gate["primary_vs_ham"]["reason"], "primary_is_reference")

                comps = _read_csv_rows(out_dir / "comparisons.csv")
                self.assertFalse(any(r["is_primary_test"] == "True" for r in comps))
                for row in comps:
                    self.assertEqual(row["r_bonf_lo"], "")
                    self.assertEqual(row["r_bonf_hi"], "")
                    self.assertEqual(row["rmse_bonf_lo"], "")
                    self.assertEqual(row["rmse_bonf_hi"], "")

    def test_dynamic_model_discovery_and_pairs(self) -> None:
        pred, truth = _make_base_dataset(55)
        rng = np.random.default_rng(56)
        pred["M_new"] = np.repeat(
            (0.8 * truth + rng.normal(0.0, 0.35, size=truth.shape))[None, ...],
            mm.N_MEMBERS,
            axis=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dyn"
            res = mm.run_metrics(pred, truth, "M_new", out_dir, n_boot=8, seed=13)
            self.assertEqual(res["gate"]["models_scored"], ["B", "C", "Hu", "Ham", "M_new"])
            self.assertEqual(tuple(res["gate"]["bands"]), EXPECTED_BANDS)

            comps = _read_csv_rows(out_dir / "comparisons.csv")
            pairs = {(r["model"], r["reference"]) for r in comps}
            expected_pairs = {
                ("C", "B"),
                ("B", "Ham"),
                ("M_new", "B"),
                ("M_new", "C"),
                ("M_new", "Ham"),
                ("M_new", "Hu"),
            }
            self.assertEqual(pairs, expected_pairs)
            self.assertEqual(len(comps), len(expected_pairs) * len(EXPECTED_BANDS))
            pt_rows = [r for r in comps if r["is_primary_test"] == "True"]
            self.assertEqual(
                {(r["model"], r["reference"], r["band"]) for r in pt_rows},
                {("M_new", "Ham", "2-23"), ("M_new", "Hu", "2-23")},
            )

            cov = _read_csv_rows(out_dir / "coverage.csv")
            cov_pairs = {(r["model"], r["reference"]) for r in cov}
            self.assertIn(("M_new", "Ham"), cov_pairs)
            self.assertIn(("M_new", "Hu"), cov_pairs)
            self.assertIn(("M_new", "B"), cov_pairs)
            self.assertIn(("M_new", "C"), cov_pairs)
            self.assertIn(("B", "C"), cov_pairs)
            self.assertIn(("C", "B"), cov_pairs)
            for row in cov:
                if row["band"] == "2-23":
                    self.assertIn(row["coverage_met"], ("True", "False"))
                else:
                    self.assertEqual(row["coverage_met"], "")

    def test_input_validation_security_and_no_path_leak(self) -> None:
        pred, truth = _make_base_dataset(101)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Pickle/object array in .npz must fail with allow_pickle=False.
            pkl_npz = tmp_path / "pickle.npz"
            obj = np.empty((mm.N_YEARS, mm.N_SEASONS, mm.N_LEADS), dtype=object)
            obj[:] = {"x": 1}
            np.savez(pkl_npz, truth=obj, B=pred["B"])
            with self.assertRaises(ValueError):
                mm.run_metrics(pkl_npz, None, "B", tmp_path / "out_pkl", n_boot=4)
            self.assertFalse((tmp_path / "out_pkl").exists())

            # 2. Duplicate zip entry names inside .npz must be rejected.
            dup_npz = tmp_path / "dup.npz"
            buf = io.BytesIO()
            np.save(buf, truth, allow_pickle=False)
            t_bytes = buf.getvalue()
            buf2 = io.BytesIO()
            np.save(buf2, pred["B"], allow_pickle=False)
            b_bytes = buf2.getvalue()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(dup_npz, "w") as zf:
                    zf.writestr("truth.npy", t_bytes)
                    zf.writestr("B.npy", b_bytes)
                    zf.writestr("B.npy", b_bytes)
            with self.assertRaises(ValueError):
                mm.run_metrics(dup_npz, None, "B", tmp_path / "out_dup", n_boot=4)

            # 3. Unexpected non-.npy, subdirectory, and case-conflict entries in .npz.
            stray_npz = tmp_path / "stray.npz"
            with zipfile.ZipFile(stray_npz, "w") as zf:
                zf.writestr("truth.npy", t_bytes)
                zf.writestr("B.npy", b_bytes)
                zf.writestr("notes.txt", b"unexpected")
            with self.assertRaises(ValueError):
                mm.run_metrics(stray_npz, None, "B", tmp_path / "out_stray", n_boot=4)

            subdir_npz = tmp_path / "subdir.npz"
            with zipfile.ZipFile(subdir_npz, "w") as zf:
                zf.writestr("truth.npy", t_bytes)
                zf.writestr("sub/B.npy", b_bytes)
            with self.assertRaises(ValueError):
                mm.run_metrics(subdir_npz, None, "B", tmp_path / "out_subdir", n_boot=4)

            case_npz = tmp_path / "case_dup.npz"
            with zipfile.ZipFile(case_npz, "w") as zf:
                zf.writestr("truth.npy", t_bytes)
                zf.writestr("B.npy", b_bytes)
                zf.writestr("b.npy", b_bytes)
            with self.assertRaises(ValueError):
                mm.run_metrics(case_npz, None, "B", tmp_path / "out_case", n_boot=4)

            # 3b. Missing embedded truth when truth=None (npz and mapping).
            no_truth_npz = tmp_path / "no_truth.npz"
            np.savez(no_truth_npz, B=pred["B"])
            with self.assertRaises(ValueError):
                mm.run_metrics(no_truth_npz, None, "B", tmp_path / "out_nt_npz", n_boot=4)
            self.assertFalse((tmp_path / "out_nt_npz").exists())
            with self.assertRaises(ValueError):
                mm.run_metrics({"B": pred["B"]}, None, "B", tmp_path / "out_nt_map", n_boot=4)
            self.assertFalse((tmp_path / "out_nt_map").exists())

            # 3c. Serialization error must not leave behind an empty/partial out directory.
            ser_fail_dir = tmp_path / "out_ser_fail"
            with mock.patch.object(mm, "_fmt_float", side_effect=ValueError("boom")):
                with self.assertRaises(ValueError):
                    mm.run_metrics(pred, truth, "B", ser_fail_dir, n_boot=4, seed=7)
            self.assertFalse(ser_fail_dir.exists())

            # 4. Invalid shapes, non-finite values, complex/bool/string/masked arrays.
            with self.assertRaises(ValueError):
                mm.run_metrics(pred, np.zeros((34, 22, 12)), "B", tmp_path / "bad_ts", n_boot=4)
            with self.assertRaises(ValueError):
                bad_ham = {"B": pred["B"], "Ham": np.zeros((5, 34, 12, 22))}
                mm.run_metrics(bad_ham, truth, "B", tmp_path / "bad_ham", n_boot=4)
            with self.assertRaises(ValueError):
                bad_mod = {"B": np.zeros((4, 34, 12, 22))}
                mm.run_metrics(bad_mod, truth, "B", tmp_path / "bad_mod", n_boot=4)
            nan_b = pred["B"].copy()
            nan_b[0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                mm.run_metrics({"B": nan_b}, truth, "B", tmp_path / "bad_nan", n_boot=4)
            inf_t = truth.copy()
            inf_t[0, 0, 0] = np.inf
            with self.assertRaises(ValueError):
                mm.run_metrics({"B": pred["B"]}, inf_t, "B", tmp_path / "bad_inf", n_boot=4)
            with self.assertRaises(ValueError):
                mm.run_metrics(
                    {"B": pred["B"].astype(np.complex128)}, truth, "B", tmp_path / "bad_c", n_boot=4
                )
            with self.assertRaises(ValueError):
                mm.run_metrics(
                    {"B": np.ones((5, 34, 12, 22), dtype=bool)},
                    truth,
                    "B",
                    tmp_path / "bad_bool",
                    n_boot=4,
                )
            with self.assertRaises(ValueError):
                mm.run_metrics(
                    {"B": np.ma.masked_array(pred["B"], mask=np.zeros_like(pred["B"], dtype=bool))},
                    truth,
                    "B",
                    tmp_path / "bad_ma",
                    n_boot=4,
                )

            # 5. Naming safety & reserved names.
            bad_names = [
                {"": pred["B"]},
                {" B": pred["B"]},
                {"B ": pred["B"]},
                {"B/C": pred["B"]},
                {"B": pred["B"], "b": pred["C"]},
                {"B": pred["B"], "\uff22": pred["C"]},
                {"M_1": pred["B"], "M-1": pred["C"]},
                {"ham": pred["Ham"]},
                {"Truth": truth, "B": pred["B"]},
            ]
            for idx, bad_map in enumerate(bad_names):
                prim = "ham" if "ham" in bad_map else next(iter(bad_map))
                with self.assertRaises(ValueError):
                    mm.run_metrics(bad_map, truth, prim, tmp_path / f"bad_name_{idx}", n_boot=4)
            with self.assertRaises(ValueError):
                mm.run_metrics({"B": pred["B"], "truth": truth}, None, "truth", tmp_path / "pt", n_boot=4)
            with self.assertRaises(ValueError):
                mm.run_metrics(pred, truth, "Missing", tmp_path / "pm", n_boot=4)

            # 6. Truth mismatch vs matching truth.
            bad_truth = truth.copy()
            bad_truth[0, 0, 0] += 1.0
            with self.assertRaises(ValueError):
                mm.run_metrics(
                    {"truth": truth, "B": pred["B"]}, bad_truth, "B", tmp_path / "tmis", n_boot=4
                )
            ok_map = {"truth": truth, "B": pred["B"]}
            ok_keys = set(ok_map.keys())
            sentinel_dir = tmp_path / "__SECRET_SENTINEL_DIR__"
            res = mm.run_metrics(ok_map, truth.copy(), "B", sentinel_dir, n_boot=5, seed=7)
            self.assertEqual(set(ok_map.keys()), ok_keys)
            self.assertEqual(
                res["interface"]["truth_source"], "argument_verified_against_mapping"
            )
            self.assertNotIn("__SECRET_SENTINEL_DIR__", json.dumps(res))
            escaped_tmp = json.dumps(str(tmp_path))[1:-1]
            for fname in EXPECTED_FILES:
                content = (sentinel_dir / fname).read_text(encoding="utf-8")
                self.assertNotIn("__SECRET_SENTINEL_DIR__", content)
                self.assertNotIn(str(tmp_path), content)
                self.assertNotIn(escaped_tmp, content)
                self.assertNotIn(tmp_path.name, content)

            # 7. Existing output directory must not be overwritten.
            marker = sentinel_dir / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                mm.run_metrics(pred, truth, "B", sentinel_dir, n_boot=5, seed=7)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

            # 8. Invalid n_boot / seed parameters.
            for bad_nb in (0, -5, True, 1.5):
                with self.assertRaises(ValueError):
                    mm.run_metrics(pred, truth, "B", tmp_path / "bad_nb", n_boot=bad_nb)
            for bad_sd in (-1, True, "1"):
                with self.assertRaises(ValueError):
                    mm.run_metrics(pred, truth, "B", tmp_path / "bad_sd", n_boot=5, seed=bad_sd)

    def test_cli_end_to_end_and_parser_defaults(self) -> None:
        parser = mm.build_parser()
        args = parser.parse_args(["--pred", "sample.npz", "--primary", "B", "--out", "out"])
        self.assertEqual(args.n_boot, 10000)
        self.assertEqual(args.seed, 20261226)

        pred, truth = _make_base_dataset(88)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            npz_path = tmp_path / "input.npz"
            out_dir = tmp_path / "cli_out"
            np.savez(npz_path, truth=truth, **pred)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = mm.main(
                    [
                        "--pred",
                        str(npz_path),
                        "--primary",
                        "B",
                        "--out",
                        str(out_dir),
                        "--n-boot",
                        "12",
                        "--seed",
                        "20261226",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["gate"]["advance_authorized"])
            self.assertEqual(payload["interface"]["pred_mode"], "npz")
            self.assertEqual(payload["interface"]["truth_source"], "npz")
            self.assertEqual(payload["interface"]["n_boot"], 12)
            self.assertEqual(payload["interface"]["seed"], 20261226)
            self.assertNotIn(str(tmp_path), stdout.getvalue())
            self.assertNotIn(json.dumps(str(tmp_path))[1:-1], stdout.getvalue())
            self.assertNotIn(tmp_path.name, stdout.getvalue())
            for fname in EXPECTED_FILES:
                self.assertTrue((out_dir / fname).is_file(), fname)


if __name__ == "__main__":
    unittest.main()
