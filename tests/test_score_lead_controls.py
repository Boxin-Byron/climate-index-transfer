"""Synthetic unit tests for scripts/score_lead_controls.py (no torch, no real data)."""

from contextlib import contextmanager, redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def _load_modules() -> Tuple[Any, Any, Any, Any]:
    if np is None:
        raise unittest.SkipTest("numpy is required to test score_lead_controls")
    from scripts import lead_controls as lc
    from scripts import score_grid as sg
    from scripts import score_lead_controls as slc
    from scripts import train_grid as tg

    return lc, sg, slc, tg


def setUpModule() -> None:
    if np is None:
        raise unittest.SkipTest("numpy is required to test score_lead_controls")


@contextmanager
def _patch_grid(slc: Any, leads: Sequence[int], months: Sequence[int]) -> Iterator[None]:
    orig_leads, orig_months = slc.LEADS, slc.MONTHS
    slc.LEADS = tuple(leads)
    slc.MONTHS = tuple(months)
    try:
        yield
    finally:
        slc.LEADS = orig_leads
        slc.MONTHS = orig_months


def _make_synthetic_suite(
    base_dir: Path,
    leads: Sequence[int],
    months: Sequence[int],
    *,
    parity_offset: float = 0.0,
    const_pred_variant: Optional[str] = None,
    const_curve_variant: Optional[str] = None,
    code_hashes: Optional[Dict[str, str]] = None,
    include_ignored_dirs: bool = False,
) -> Dict[str, Any]:
    """Create a complete synthetic runs_root + grid.npz matching lead_controls_v1."""
    lc, sg, slc, tg = _load_modules()
    rng = np.random.RandomState(2026)

    runs_root = base_dir / "controls"
    runs_root.mkdir(parents=True, exist_ok=True)
    if include_ignored_dirs:
        (runs_root / "smoke").mkdir()
        (runs_root / "logs").mkdir()

    # Full 23 x 12 x 34 synthetic grid.npz arrays (float64)
    grid_arrays: Dict[str, Any] = {
        k: rng.normal(0.0, 1.0, size=(23, 12, slc.N_YEARS)).astype(np.float64)
        for k in sg.ARRAY_KEYS
    }
    # Ensure distinct, correlated signals for grid pre/post
    grid_arrays["pre"] = 0.6 * grid_arrays["truth"] + 0.4 * rng.normal(size=(23, 12, slc.N_YEARS))
    grid_arrays["post"] = 0.75 * grid_arrays["truth"] + 0.3 * rng.normal(size=(23, 12, slc.N_YEARS))
    grid_arrays["ham"] = 0.7 * grid_arrays["truth"] + 0.35 * rng.normal(size=(23, 12, slc.N_YEARS))
    grid_arrays["persistence"] = 0.3 * grid_arrays["truth"] + 0.8 * rng.normal(size=(23, 12, slc.N_YEARS))
    # Round-trip truth through float32 so predictions.csv truth matches grid.npz within TRUTH_TOL
    grid_arrays["truth"] = grid_arrays["truth"].astype(np.float32).astype(np.float64)

    grid_path = base_dir / "grid.npz"
    np.savez(str(grid_path), **grid_arrays)

    hashes = dict(lc.compute_code_sha256(REPO_ROOT)) if code_hashes is None else dict(code_hashes)
    cmip5_rows = lc.cmip5_monitor_rows(slc.CMIP5_N, slc.CMIP5_SEGMENT, slc.CMIP5_PER_MEMBER, smoke=False)
    soda_rows = list(range(slc.SODA_N))

    # Month-dependent SODA and CMIP5 truths (shared across leads/variants/seeds per month)
    soda_truth_by_m = {
        M: rng.normal(0.0, 1.0, size=slc.SODA_N).astype(np.float32) for M in months
    }
    cmip5_truth_by_m = {
        M: rng.normal(0.0, 1.0, size=slc.CMIP5_SUBSET_N).astype(np.float32) for M in months
    }

    seed_offsets = {42: -0.04, 43: 0.0, 44: 0.04}  # zero mean across the 3 seeds!
    variant_scale = {"ham30": 0.80, "cnn_tf": 0.65, "drop_tf": 0.72, "fno_tf": 1.0, "early_fno": 0.60}

    expected_seed_preds: Dict[str, Any] = {
        s: np.empty((len(slc.VARIANTS), len(leads), len(months), len(slc.SEEDS), slc.N_YEARS), dtype=np.float64)
        for s in slc.STAGES
    }
    expected_soda_preds = np.empty(
        (len(slc.VARIANTS), len(leads), len(months), len(slc.SEEDS), len(slc.CURVE_EPOCHS), slc.SODA_N),
        dtype=np.float64,
    )

    for vi, v in enumerate(slc.VARIANTS):
        for li, L in enumerate(leads):
            for mi, M in enumerate(months):
                spec = tg.window_spec(L, M)
                truth_vec = grid_arrays["truth"][L - 1, M - 1]
                st_arr = soda_truth_by_m[M]
                ct_arr = cmip5_truth_by_m[M]

                for si, S in enumerate(slc.SEEDS):
                    tid = tg.encode_task(L, M, S)
                    rd = runs_root / v / sg.run_name(L, M, S)
                    rd.mkdir(parents=True, exist_ok=True)

                    if v == "fno_tf":
                        pre_vec = grid_arrays["pre"][L - 1, M - 1] + seed_offsets[S] + parity_offset
                        post_vec = grid_arrays["post"][L - 1, M - 1] + seed_offsets[S] + parity_offset
                    elif v == const_pred_variant:
                        pre_vec = np.full(slc.N_YEARS, 0.25, dtype=np.float64)
                        post_vec = np.full(slc.N_YEARS, 0.25, dtype=np.float64)
                    else:
                        sc = variant_scale[v]
                        pre_vec = sc * truth_vec + 0.35 * rng.normal(size=slc.N_YEARS) + seed_offsets[S]
                        post_vec = (sc + 0.08) * truth_vec + 0.28 * rng.normal(size=slc.N_YEARS) + seed_offsets[S]

                    expected_seed_preds["pre"][vi, li, mi, si] = pre_vec
                    expected_seed_preds["post"][vi, li, mi, si] = post_vec

                    lc.atomic_write_predictions_csv(
                        rd / "predictions.csv",
                        slc.YEARS,
                        truth_vec.tolist(),
                        {"pre": pre_vec.tolist(), "post": post_vec.tolist()},
                    )

                    # Pretrain curves (float32); drift slightly worse from ep 8 -> ep 24 on SODA
                    soda_pred_ep = np.empty((len(slc.CURVE_EPOCHS), slc.SODA_N), dtype=np.float32)
                    cmip_pred_ep = np.empty((len(slc.CURVE_EPOCHS), slc.CMIP5_SUBSET_N), dtype=np.float32)
                    for ei, ep in enumerate(slc.CURVE_EPOCHS):
                        if v == const_curve_variant:
                            soda_pred_ep[ei] = np.float32(0.5)
                            cmip_pred_ep[ei] = np.float32(0.5)
                        else:
                            noise_s = 0.25 + 0.015 * float(ep) + 0.02 * vi
                            noise_c = max(0.08, 0.45 - 0.012 * float(ep))
                            soda_pred_ep[ei] = (
                                0.7 * st_arr + noise_s * rng.normal(size=slc.SODA_N)
                            ).astype(np.float32)
                            cmip_pred_ep[ei] = (
                                0.8 * ct_arr + noise_c * rng.normal(size=slc.CMIP5_SUBSET_N)
                            ).astype(np.float32)
                    expected_soda_preds[vi, li, mi, si] = soda_pred_ep.astype(np.float64)

                    lc.atomic_write_pretrain_curves_npz(
                        rd / lc.CURVES_FILENAME,
                        epochs=list(slc.CURVE_EPOCHS),
                        soda_rows=soda_rows,
                        soda_truth=st_arr.tolist(),
                        soda_pred=soda_pred_ep.tolist(),
                        cmip5_rows=cmip5_rows,
                        cmip5_truth=ct_arr.tolist(),
                        cmip5_pred=cmip_pred_ep.tolist(),
                    )

                    soda_ms = [lc._curve_metrics(soda_pred_ep[ei].tolist(), st_arr.tolist()) for ei in range(len(slc.CURVE_EPOCHS))]
                    cmip_ms = [lc._curve_metrics(cmip_pred_ep[ei].tolist(), ct_arr.tolist()) for ei in range(len(slc.CURVE_EPOCHS))]

                    # Non-empty placeholder weight files (never opened with torch)
                    (rd / "pre.pt").write_bytes(b"synthetic-pre-weights")
                    (rd / "post.pt").write_bytes(b"synthetic-post-weights")

                    pre_mse = [round(1.0 - 0.02 * i, 6) for i in range(24)]
                    post_mse = [round(0.4 - 0.02 * i, 6) for i in range(10)]
                    record = {
                        "schema_version": lc.SCHEMA_VERSION,
                        "status": "completed",
                        "variant": v,
                        "task_id": tid,
                        "lead": L,
                        "month": M,
                        "seed": S,
                        "months": 3,
                        "target_months": list(spec["target_months"]),
                        "input_slice": list(spec["input_slice"]),
                        "label_kind": "3mv",
                        "train_label_source": "archive_3mv",
                        "godas_label_file": tg.SOURCES["GODAS"]["label"],
                        "input_files": dict(slc.EXPECTED_INPUT_FILES),
                        "label_files": dict(slc.EXPECTED_LABEL_FILES),
                        "n_train": dict(slc.EXPECTED_N_TRAIN),
                        "n_eval": slc.N_YEARS,
                        "parameters": slc.EXPECTED_PARAMETERS[v],
                        "pre_epochs": 24,
                        "ft_epochs": 10,
                        "pre_lr": 0.002,
                        "ft_lr": 0.0005,
                        "pre_batch_size": 128,
                        "ft_batch_size": 20,
                        "weight_decay": 0.0001,
                        "grad_clip": 1.0,
                        "train_mse": {"pre": pre_mse, "post": post_mse},
                        "final_train_mse": {"pre": pre_mse[-1], "post": post_mse[-1]},
                        "pretrain_curves": {
                            "file": lc.CURVES_FILENAME,
                            "epochs": list(slc.CURVE_EPOCHS),
                            "soda_n": slc.SODA_N,
                            "cmip5_subset_n": slc.CMIP5_SUBSET_N,
                            "cmip5_monitor_per_member": slc.CMIP5_PER_MEMBER,
                            "soda_mse": [m["mse"] for m in soda_ms],
                            "soda_rmse": [m["rmse"] for m in soda_ms],
                            "soda_r": [m["r"] for m in soda_ms],
                            "cmip5_subset_mse": [m["mse"] for m in cmip_ms],
                            "cmip5_subset_rmse": [m["rmse"] for m in cmip_ms],
                            "cmip5_subset_r": [m["r"] for m in cmip_ms],
                        },
                        "weights": dict(lc.WEIGHT_FILENAMES),
                        "weights_saved_before_eval": True,
                        "predictions_file": "predictions.csv",
                        "smoke": False,
                        "code_sha256": dict(hashes),
                    }
                    (rd / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    return {
        "runs_root": runs_root,
        "grid_path": grid_path,
        "grid_arrays": grid_arrays,
        "seed_preds": expected_seed_preds,
        "soda_truth_by_m": soda_truth_by_m,
        "soda_preds": expected_soda_preds,
    }


def _read_csv(path: Path) -> Tuple[Sequence[str], Sequence[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    return hdr, [dict(zip(hdr, r)) for r in rows[1:]]


@unittest.skipIf(np is None, "numpy is required")
class TestScoreLeadControls(unittest.TestCase):
    def test_no_torch_imported_and_full_grid_constants(self) -> None:
        _, _, slc, _ = _load_modules()
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, scripts.score_lead_controls; "
                "assert 'torch' not in sys.modules and 'models.lead_controls' not in sys.modules",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(
            slc.EXPECTED_PARAMETERS,
            {"ham30": 117511, "cnn_tf": 43165, "drop_tf": 75155, "fno_tf": 75155, "early_fno": 66491},
        )
        self.assertEqual(len(slc.expected_tasks()), 1260)
        scopes = slc.scope_defs()
        self.assertEqual(
            [s[0] for s in scopes],
            ["L03", "L07", "L12", "L15", "L18", "L21", "L23", "LONG", "ALL"],
        )
        self.assertEqual(len(dict(scopes)["LONG"]), 4)
        self.assertEqual(len(dict(scopes)["ALL"]), 7)
        self.assertEqual(len(slc.PAIRED_COMPARISONS), 11)
        self.assertEqual(len(slc.METHOD_SPECS), 13)

    def test_boot_metrics_moments_equivalence_and_edge_cases(self) -> None:
        _, sg, slc, _ = _load_modules()
        rng = np.random.RandomState(7)
        n_cells, n_years, draws = 14, 34, 250
        truth = rng.normal(0.0, 1.2, size=(n_cells, n_years))
        pred = 0.7 * truth + 0.5 * rng.normal(size=(n_cells, n_years))
        # Make cell 0 identically zero and cell 1 non-zero constant
        pred[0, :] = 0.0
        pred[1, :] = 3.7

        idx = sg.block_indices(n_years, block=3, draws=draws, seed=999)
        W = slc.bootstrap_weights(idx, n_years)
        r_mom, rmse_mom = slc.boot_metrics_moments(pred, truth, W, idx)
        r_ref, rmse_ref = sg.boot_metrics(pred, truth, idx)

        np.testing.assert_allclose(rmse_mom, rmse_ref, atol=1e-12, rtol=1e-12)
        self.assertTrue(np.isnan(r_mom[:, 0]).all())
        self.assertTrue(np.isnan(r_mom[:, 1]).all())
        np.testing.assert_allclose(r_mom[:, 2:], r_ref[:, 2:], atol=1e-12, rtol=1e-12)

        # Subset-constant resampled prediction: non-zero overall variance, constant on draw 0
        pred_sub = np.array([[1.0] * 30 + [1.0, 2.0, 3.0, 4.0], truth[2] * 0.8 + 0.1], dtype=np.float64)
        truth_sub = truth[2:4].copy()
        idx_edge = idx[:10].copy()
        idx_edge[0] = np.arange(30)[np.arange(n_years) % 30]  # all in 0..29 -> pred_sub[0] is constant 1.0
        idx_edge[1] = np.arange(n_years)  # full set -> non-zero variance
        W_edge = slc.bootstrap_weights(idx_edge, n_years)
        r_e, rmse_e = slc.boot_metrics_moments(pred_sub, truth_sub, W_edge, idx_edge)
        r_e_ref, rmse_e_ref = sg.boot_metrics(pred_sub, truth_sub, idx_edge)
        self.assertTrue(math.isnan(float(r_e[0, 0])))
        self.assertTrue(math.isfinite(float(r_e[1, 0])))
        self.assertTrue(np.array_equal(np.isnan(r_e), np.isnan(r_e_ref)))
        np.testing.assert_allclose(rmse_e, rmse_e_ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(r_e, r_e_ref, atol=1e-12, rtol=1e-12, equal_nan=True)

        # Subset-constant resampled truth must raise ValueError
        truth_bad = np.array([[5.0] * 30 + [5.0, 6.0, 7.0, 8.0]], dtype=np.float64)
        pred_ok = truth[:1].copy()
        with self.assertRaisesRegex(ValueError, "zero-variance truth"):
            slc.boot_metrics_moments(pred_ok, truth_bad, W_edge, idx_edge)

        # _r_interval contract: finite point + NaN draw keeps finite delta_r and blanks CI
        dr, lo, hi = slc._r_interval(0.12, np.array([0.1, np.nan, 0.2]))
        self.assertAlmostEqual(dr, 0.12)
        self.assertTrue(math.isnan(lo) and math.isnan(hi))
        dr2, lo2, hi2 = slc._r_interval(float("nan"), np.array([0.1, 0.2]))
        self.assertTrue(math.isnan(dr2) and math.isnan(lo2) and math.isnan(hi2))

    def test_end_to_end_synthetic_scoring_and_cli(self) -> None:
        _, sg, slc, _ = _load_modules()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            leads, months = slc.LEADS, (1, 2)  # All 7 leads -> all 9 scopes (L03..L23, LONG, ALL)
            with _patch_grid(slc, leads, months):
                fx = _make_synthetic_suite(base, leads, months, include_ignored_dirs=True)
                out_dir = base / "scores-out"
                buf = io.StringIO()
                with redirect_stdout(buf), mock.patch.dict(
                    sys.modules, {"torch": None, "models.lead_controls": None}
                ):
                    rc = slc.main([
                        "--runs-root", str(fx["runs_root"]),
                        "--grid", str(fx["grid_path"]),
                        "--out", str(out_dir),
                        "--draws", "120",
                        "--seed", "20261225",
                    ])
                self.assertEqual(rc, 0)
                self.assertIn("fno_tf parity max_abs_diff=", buf.getvalue())

                expected_files = {
                    "cells.csv", "summary.csv", "seeds.csv",
                    "curves.csv", "paired.csv", "soda_drift.csv", "audit.json",
                }
                self.assertEqual(set(p.name for p in out_dir.iterdir()), expected_files)
                self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())

                # Verify headers, row counts, and path-free cleanliness
                expected_counts = {
                    "cells.csv": (slc.CELLS_HEADER, 7 * 2 * 13),
                    "summary.csv": (slc.SUMMARY_HEADER, 9 * 13),
                    "seeds.csv": (slc.SEEDS_HEADER, 5 * 2 * 3 * 9),
                    "curves.csv": (slc.CURVES_HEADER, 2 * 5 * 6 * 9),
                    "paired.csv": (slc.PAIRED_HEADER, 11 * 9),
                    "soda_drift.csv": (slc.SODA_DRIFT_HEADER, 5 * 9),
                }
                parsed: Dict[str, Sequence[Dict[str, str]]] = {}
                for fname, (want_hdr, want_n) in expected_counts.items():
                    text = (out_dir / fname).read_text(encoding="utf-8")
                    self.assertIsNone(sg._PATHLIKE.search(text), f"path-like text in {fname}")
                    hdr, rows = _read_csv(out_dir / fname)
                    self.assertEqual(hdr, want_hdr)
                    self.assertEqual(len(rows), want_n)
                    parsed[fname] = rows

                # Verify audit.json metadata & cleanliness
                audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
                sg.check_json_clean(audit)
                self.assertEqual(audit["n_tasks"], 5 * 7 * 2 * 3)
                self.assertFalse(audit["code_hash_drift"])
                self.assertTrue(audit["fno_tf_parity"]["passed"])
                self.assertLessEqual(audit["fno_tf_parity"]["max_abs_diff"], slc.PARITY_TOL)
                self.assertEqual(audit["rows"], {k: v[1] for k, v in expected_counts.items()})
                self.assertEqual(audit["undefined_r_counts"]["godas_cells"]["zero"], 14)

                # Verify numerical values: zero baseline r blank, LONG equal-weight average
                zero_summary = {r["scope"]: r for r in parsed["summary.csv"] if r["method"] == "zero"}
                self.assertEqual(zero_summary["ALL"]["r"], "")
                self.assertTrue(math.isfinite(float(zero_summary["ALL"]["rmse"])))

                ham30_cells = [r for r in parsed["cells.csv"] if r["method"] == "ham30_post"]
                long_cells = [r for r in ham30_cells if int(r["lead"]) in slc.LONG_LEADS]
                self.assertEqual(len(long_cells), 8)
                ham30_long = [r for r in parsed["summary.csv"] if r["method"] == "ham30_post" and r["scope"] == "LONG"][0]
                self.assertAlmostEqual(
                    float(ham30_long["rmse"]),
                    sum(float(r["rmse"]) for r in long_cells) / len(long_cells),
                    places=12,
                )
                self.assertAlmostEqual(
                    float(ham30_long["r"]),
                    sum(float(r["r"]) for r in long_cells) / len(long_cells),
                    places=12,
                )

                # Verify per-seed summaries in seeds.csv match direct seed computation
                ham30_s42 = [
                    r for r in parsed["seeds.csv"]
                    if r["variant"] == "ham30" and r["stage"] == "post" and int(r["seed"]) == 42 and r["scope"] == "ALL"
                ][0]
                truth_sub = fx["grid_arrays"]["truth"][np.ix_([L - 1 for L in leads], [M - 1 for M in months])]
                direct_s42 = slc.compute_metrics(fx["seed_preds"]["post"][0, :, :, 0, :], truth_sub)
                self.assertAlmostEqual(float(ham30_s42["rmse"]), float(direct_s42["rmse"].mean()), places=12)
                self.assertAlmostEqual(float(ham30_s42["r"]), float(direct_s42["r"].mean()), places=12)

                # Verify no per-year columns in any CSV
                for fname in expected_counts:
                    hdr, _ = _read_csv(out_dir / fname)
                    self.assertNotIn("year", hdr)
                    for y in slc.YEARS:
                        self.assertNotIn(str(y), hdr)

                # Verify paired.csv delta_rmse matches summary.csv difference & CI ordering
                sum_idx = {(r["scope"], r["method"]): r for r in parsed["summary.csv"]}
                for row in parsed["paired.csv"]:
                    exp_dm = float(sum_idx[(row["scope"], row["a"])]["rmse"]) - float(
                        sum_idx[(row["scope"], row["b"])]["rmse"]
                    )
                    self.assertAlmostEqual(float(row["delta_rmse"]), exp_dm, places=12)
                    self.assertLessEqual(float(row["rmse_low"]), float(row["rmse_high"]))
                    self.assertLessEqual(float(row["r_low"]), float(row["r_high"]))

                # Verify curves.csv delta vs ep8 and soda_drift.csv match
                curves_idx = {
                    (r["dataset"], r["variant"], int(r["epoch"]), r["scope"]): r for r in parsed["curves.csv"]
                }
                for v in slc.VARIANTS:
                    self.assertAlmostEqual(float(curves_idx[("soda", v, 8, "ALL")]["delta_rmse_vs_ep8"]), 0.0, places=12)
                    self.assertAlmostEqual(float(curves_idx[("soda", v, 8, "ALL")]["delta_r_vs_ep8"]), 0.0, places=12)
                for row in parsed["soda_drift.csv"]:
                    self.assertEqual(int(row["epoch_a"]), 24)
                    self.assertEqual(int(row["epoch_b"]), 8)
                    self.assertEqual(int(row["n_years"]), 100)
                    c24 = curves_idx[("soda", row["variant"], 24, row["scope"])]
                    self.assertAlmostEqual(float(row["delta_rmse"]), float(c24["delta_rmse_vs_ep8"]), places=12)
                    self.assertLessEqual(float(row["rmse_low"]), float(row["rmse_high"]))

    def test_validation_hard_failures_and_edge_cases(self) -> None:
        lc, sg, slc, _ = _load_modules()
        leads, months = (3, 15), (1,)  # compact 30-task fixture for fast multi-case checks

        with _patch_grid(slc, leads, months):
            # 1. Missing task dir, extra task dir, file named "smoke"
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                fx = _make_synthetic_suite(base, leads, months)
                missing_dir = fx["runs_root"] / "ham30" / "L03-M01-S42"
                renamed = fx["runs_root"] / "ham30" / "L03-M01-S99"
                missing_dir.rename(renamed)
                with self.assertRaisesRegex(ValueError, "task dir mismatch"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out1", draws=20)
                renamed.rename(missing_dir)

                (fx["runs_root"] / "smoke").write_text("not a dir", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "runs-root mismatch"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out2", draws=20)
                (fx["runs_root"] / "smoke").unlink()

                # 2. failed.json present alongside run.json
                rd = fx["runs_root"] / "cnn_tf" / "L03-M01-S42"
                (rd / "failed.json").write_text('{"status": "failed"}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "failed.json"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out3", draws=20)
                (rd / "failed.json").unlink()

                # 3. smoke=True and wrong parameters and NaN in run.json
                rj = rd / "run.json"
                orig_rj = rj.read_text(encoding="utf-8")
                rec = json.loads(orig_rj)
                rec["smoke"] = True
                rj.write_text(json.dumps(rec), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "smoke"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out4", draws=20)

                rec["smoke"] = False
                rec["parameters"] = 999999
                rj.write_text(json.dumps(rec), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "parameters"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out5", draws=20)

                rj.write_text(orig_rj.replace('"grad_clip": 1.0', '"grad_clip": NaN'), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out6", draws=20)
                rj.write_text(orig_rj, encoding="utf-8")

                # 4. predictions.csv truth mismatch vs grid.npz
                pcsv = rd / "predictions.csv"
                orig_pcsv = pcsv.read_text(encoding="utf-8")
                lines = orig_pcsv.splitlines()
                parts = lines[1].split(",")
                parts[1] = repr(float(parts[1]) + 0.01)
                lines[1] = ",".join(parts)
                pcsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "truth differs"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out7", draws=20)
                pcsv.write_text(orig_pcsv, encoding="utf-8")

                # 5. Malformed pretrain_curves.npz (bad keys, bad cmip5_rows, bad shape, truth mismatch, JSON diff)
                cpath = rd / lc.CURVES_FILENAME
                orig_cbytes = cpath.read_bytes()
                with np.load(str(cpath), allow_pickle=False) as z:
                    cd = {k: z[k].copy() for k in z.files}

                bad_keys = dict(cd)
                del bad_keys["cmip5_rows"]
                np.savez(str(cpath), **bad_keys)
                with self.assertRaisesRegex(ValueError, "keys mismatch"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out8", draws=20)

                bad_rows = dict(cd)
                bad_rows["cmip5_rows"] = cd["cmip5_rows"].copy()
                bad_rows["cmip5_rows"][0] = np.int32(99)
                np.savez(str(cpath), **bad_rows)
                with self.assertRaisesRegex(ValueError, "cmip5_rows"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out9", draws=20)

                bad_srows = dict(cd)
                bad_srows["soda_rows"] = cd["soda_rows"].copy()
                bad_srows["soda_rows"][0] = np.int32(5)
                np.savez(str(cpath), **bad_srows)
                with self.assertRaisesRegex(ValueError, "soda_rows"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out9b", draws=20)

                bad_shape = dict(cd)
                bad_shape["soda_pred"] = cd["soda_pred"][:5]
                np.savez(str(cpath), **bad_shape)
                with self.assertRaisesRegex(ValueError, "soda_pred"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out10", draws=20)

                # soda_truth mismatch across leads for same month (update its JSON metrics so npz-json check passes!)
                bad_truth = dict(cd)
                bad_truth["soda_truth"] = cd["soda_truth"] + np.float32(0.05)
                np.savez(str(cpath), **bad_truth)
                rec2 = json.loads(orig_rj)
                ms_new = [lc._curve_metrics(bad_truth["soda_pred"][i].tolist(), bad_truth["soda_truth"].tolist()) for i in range(6)]
                rec2["pretrain_curves"]["soda_mse"] = [m["mse"] for m in ms_new]
                rec2["pretrain_curves"]["soda_rmse"] = [m["rmse"] for m in ms_new]
                rec2["pretrain_curves"]["soda_r"] = [m["r"] for m in ms_new]
                rj.write_text(json.dumps(rec2), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "soda_truth inconsistent"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out11", draws=20)
                cpath.write_bytes(orig_cbytes)

                # JSON metric mismatch vs npz
                rec3 = json.loads(orig_rj)
                rec3["pretrain_curves"]["soda_rmse"][0] += 0.01
                rj.write_text(json.dumps(rec3), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "disagrees with npz"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out12", draws=20)
                rj.write_text(orig_rj, encoding="utf-8")

                # 6. Zero-variance truth in grid.npz
                bad_grid = base / "bad_grid.npz"
                ga_bad = {k: v.copy() for k, v in fx["grid_arrays"].items()}
                ga_bad["truth"][2, 0, :] = 1.23  # Lead 3, Month 1 constant
                np.savez(str(bad_grid), **ga_bad)
                with self.assertRaisesRegex(ValueError, "zero variance"):
                    slc.run_scoring(fx["runs_root"], bad_grid, base / "out13", draws=20)

                # 7. Output directory safety: existing out, existing .partial, refusing results/
                existing = base / "existing_out"
                existing.mkdir()
                with self.assertRaises(FileExistsError):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], existing, draws=20)

                target_p = base / "has_partial"
                target_p.with_name(target_p.name + ".partial").mkdir()
                with self.assertRaises(FileExistsError):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], target_p, draws=20)

                with self.assertRaisesRegex(ValueError, "results/"):
                    slc.run_scoring(
                        fx["runs_root"], fx["grid_path"], REPO_ROOT / "results" / "forbidden_test_out", draws=20
                    )

    def test_code_hash_drift_parity_and_constant_predictions(self) -> None:
        lc, _, slc, _ = _load_modules()
        leads, months = (3, 15), (1,)
        with _patch_grid(slc, leads, months):
            # Code hash drift: rejected by default, accepted with allow_code_hash_drift=True
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                drifted = {k: "0" * 64 for k in lc.CODE_FILES}
                fx = _make_synthetic_suite(base, leads, months, code_hashes=drifted)
                with self.assertRaisesRegex(ValueError, "code_sha256 differs from disk"):
                    slc.run_scoring(fx["runs_root"], fx["grid_path"], base / "out_fail", draws=20)
                out_ok, audit = slc.run_scoring(
                    fx["runs_root"], fx["grid_path"], base / "out_ok", draws=20, allow_code_hash_drift=True
                )
                self.assertTrue(out_ok.is_dir())
                self.assertTrue(audit["code_hash_drift"])
                self.assertTrue(audit["allow_code_hash_drift"])

                # Mixed code_sha256 across tasks is rejected even with allow_code_hash_drift=True
                rj_one = fx["runs_root"] / "ham30" / "L03-M01-S42" / "run.json"
                rec_one = json.loads(rj_one.read_text(encoding="utf-8"))
                rec_one["code_sha256"]["scripts/lead_controls.py"] = "f" * 64
                rj_one.write_text(json.dumps(rec_one), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "not identical across tasks"):
                    slc.run_scoring(
                        fx["runs_root"], fx["grid_path"], base / "out_mixed", draws=20, allow_code_hash_drift=True
                    )

            # Parity failure (> 2e-5) vs pass (<= 2e-5)
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                fx_fail = _make_synthetic_suite(base / "f", leads, months, parity_offset=3e-5)
                with self.assertRaisesRegex(ValueError, "parity violation"):
                    slc.run_scoring(fx_fail["runs_root"], fx_fail["grid_path"], base / "out_pf", draws=20)

                fx_pass = _make_synthetic_suite(base / "p", leads, months, parity_offset=1.5e-5)
                _, audit_p = slc.run_scoring(fx_pass["runs_root"], fx_pass["grid_path"], base / "out_pp", draws=20)
                self.assertAlmostEqual(audit_p["fno_tf_parity"]["max_abs_diff"], 1.5e-5, places=10)

            # Constant prediction and constant curve prediction -> blank r, valid RMSE
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                fx_c = _make_synthetic_suite(
                    base, leads, months, const_pred_variant="ham30", const_curve_variant="early_fno"
                )
                out_c, audit_c = slc.run_scoring(fx_c["runs_root"], fx_c["grid_path"], base / "out_c", draws=30)
                self.assertEqual(audit_c["undefined_r_counts"]["godas_cells"]["ham30_post"], 2)
                self.assertEqual(audit_c["undefined_r_counts"]["curves_cells"]["soda"]["early_fno"], 12)
                _, sum_rows = _read_csv(out_c / "summary.csv")
                ham30_all = [r for r in sum_rows if r["method"] == "ham30_post" and r["scope"] == "ALL"][0]
                self.assertEqual(ham30_all["r"], "")
                self.assertTrue(math.isfinite(float(ham30_all["rmse"])))
                _, paired_rows = _read_csv(out_c / "paired.csv")
                p_row = [r for r in paired_rows if r["a"] == "ham30_post" and r["scope"] == "ALL"][0]
                self.assertEqual((p_row["delta_r"], p_row["r_low"], p_row["r_high"]), ("", "", ""))
                self.assertTrue(math.isfinite(float(p_row["delta_rmse"])))
                _, curve_rows = _read_csv(out_c / "curves.csv")
                ef_row = [r for r in curve_rows if r["variant"] == "early_fno" and r["dataset"] == "soda" and r["scope"] == "ALL"][0]
                self.assertEqual((ef_row["r"], ef_row["delta_r_vs_ep8"]), ("", ""))
                self.assertTrue(math.isfinite(float(ef_row["rmse"])))
                _, drift_rows = _read_csv(out_c / "soda_drift.csv")
                ef_drift = [r for r in drift_rows if r["variant"] == "early_fno"]
                self.assertTrue(len(ef_drift) > 0)
                for drow in ef_drift:
                    self.assertEqual((drow["delta_r"], drow["r_low"], drow["r_high"]), ("", "", ""))
                    self.assertTrue(math.isfinite(float(drow["delta_rmse"])))
                    self.assertTrue(math.isfinite(float(drow["rmse_low"])))
                    self.assertTrue(math.isfinite(float(drow["rmse_high"])))


if __name__ == "__main__":
    unittest.main()
