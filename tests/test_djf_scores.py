"""Standard-library-only unit and contract tests for scripts/score_djf.py.

Python 3.9 compatible. Requires only the Python standard library; optional
NumPy-vs-stdlib parity verification runs automatically if NumPy is installed.
"""

import csv
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import score_djf  # noqa: E402
import train_djf  # noqa: E402


_TRAIN_HASH = "a" * 64
_MODEL_HASH = "b" * 64

_PARAMS_MAP = {
    "cnn_lstm": 41201,
    "cnn_transformer": 48321,
    "unet_lstm": 92541,
    "unet_transformer": 99661,
    "fno_lstm": 76121,
    "fno_transformer": 83241,
}


def _make_truth_series() -> List[float]:
    """Deterministic 34-year synthetic DJF Nino3.4 truth with 1997 & 2015 peaks."""
    series: List[float] = []
    for idx, year in enumerate(score_djf.YEARS):
        if year == 1997:
            series.append(2.40)
        elif year == 2015:
            series.append(2.60)
        else:
            val = 1.15 * math.sin(0.73 * idx + 0.25) + 0.45 * math.cos(1.27 * idx)
            series.append(round(val, 8))
    return series


def _make_elapsed_dict(tid: int) -> Dict[str, float]:
    pre = round(10.0 + 0.25 * tid, 3)
    post = round(1.5 + 0.05 * tid, 3)
    scratch = round(1.4 + 0.05 * tid, 3)
    eval_sec = round(0.3 + 0.01 * tid, 3)
    total = round(pre + post + scratch + eval_sec, 3)
    return {
        "pre": pre,
        "post": post,
        "scratch": scratch,
        "eval": eval_sec,
        "total": total,
    }


def _make_run_predictions(
    truth: List[float],
    spatial_idx: int,
    temporal_idx: int,
    seed: int,
) -> Dict[str, List[float]]:
    """Generate distinct deterministic pre/post/scratch forecasts per run."""
    scale_base = 0.72 + 0.04 * spatial_idx + 0.03 * temporal_idx
    seed_offset = (seed - 43) * 0.05
    preds: Dict[str, List[float]] = {"pre": [], "post": [], "scratch": []}
    for idx, year in enumerate(score_djf.YEARS):
        y = truth[idx]
        wave = 0.08 * math.sin(0.9 * idx + spatial_idx + 0.5 * temporal_idx + seed)
        pre_val = scale_base * y + 0.12 * math.cos(idx + seed) + seed_offset
        post_val = (scale_base + 0.12) * y + wave + 0.5 * seed_offset
        scratch_val = 0.55 * y - 0.15 * math.sin(idx + 2 * seed) + seed_offset

        # Deliberate sign checks on strong El Nino events for cnn_lstm post:
        # 1997 underestimated (error < 0), 2015 overestimated (error > 0).
        if spatial_idx == 0 and temporal_idx == 0:
            if year == 1997:
                post_val = y - 0.85 + 0.05 * (seed - 43)
            elif year == 2015:
                post_val = y + 0.35 + 0.05 * (seed - 43)

        preds["pre"].append(round(pre_val, 9))
        preds["post"].append(round(post_val, 9))
        preds["scratch"].append(round(scratch_val, 9))
    return preds


def _write_predictions_csv(
    path: Path,
    years: List[int],
    truth: List[float],
    preds: Dict[str, List[float]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["year", "truth", "pre", "post", "scratch"])
        for idx, yr in enumerate(years):
            writer.writerow(
                [
                    yr,
                    f"{truth[idx]:.10f}",
                    f"{preds['pre'][idx]:.10f}",
                    f"{preds['post'][idx]:.10f}",
                    f"{preds['scratch'][idx]:.10f}",
                ]
            )


def _write_canonical_midterm(
    midterm_dir: Path,
    truth: List[float],
    c_values: Tuple[int, ...] = score_djf.EXPECTED_MIDTERM_C,
    h_values: Tuple[int, ...] = score_djf.EXPECTED_MIDTERM_H,
    seed_values: Tuple[int, ...] = score_djf.EXPECTED_MIDTERM_SEEDS,
) -> Tuple[List[List[float]], List[List[float]]]:
    midterm_djf = midterm_dir / "DJF"
    midterm_djf.mkdir(parents=True, exist_ok=True)

    midterm_cmip5_members: List[List[float]] = []
    midterm_soda_members: List[List[float]] = []
    for c_val in c_values:
        for h_val in h_values:
            for m_seed in seed_values:
                offset = 0.02 * (m_seed - 43) + 0.001 * (c_val - 40)
                cmip5_series = [
                    round(0.78 * truth[i] + 0.05 * math.sin(i + m_seed) + offset, 9)
                    for i in range(score_djf.N_YEARS)
                ]
                soda_series = [
                    round(0.84 * truth[i] - 0.04 * math.cos(i + m_seed) + offset, 9)
                    for i in range(score_djf.N_YEARS)
                ]
                midterm_cmip5_members.append(cmip5_series)
                midterm_soda_members.append(soda_series)
                payload = {
                    "c": c_val,
                    "h": h_val,
                    "seed": m_seed,
                    "season": "DJF",
                    "lead": 7,
                    "years": list(score_djf.YEARS),
                    "truth": list(truth),
                    "CMIP5": cmip5_series,
                    "SODA": soda_series,
                }
                fname = f"C{c_val}H{h_val}_seed{m_seed}.json"
                (midterm_djf / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return midterm_cmip5_members, midterm_soda_members


def _build_synthetic_workspace(base_dir: Path) -> Tuple[Path, Path, List[float], Dict[str, Any]]:
    """Create a complete valid 18-run + 12-midterm synthetic workspace."""
    runs_root = base_dir / "runs"
    midterm_dir = base_dir / "midterm"
    runs_root.mkdir(parents=True)

    # Unrelated file in runs_root should be ignored cleanly.
    (runs_root / "slurm-99999.out").write_text("cluster log\n", encoding="utf-8")

    truth = _make_truth_series()
    raw_runs: Dict[Tuple[str, str, int], Dict[str, List[float]]] = {}
    elapsed_by_tid: Dict[int, Dict[str, float]] = {}

    for tid, spatial, temporal, seed in score_djf.canonical_run_specs():
        s_idx = score_djf.SPATIALS.index(spatial)
        t_idx = score_djf.TEMPORALS.index(temporal)
        method = f"{spatial}_{temporal}"
        run_dir = runs_root / f"{spatial}-{temporal}-{seed}"
        run_dir.mkdir(parents=True)

        for stage in score_djf.STAGES:
            (run_dir / f"{stage}.pt").write_bytes(f"weights-{tid}-{stage}".encode("utf-8"))

        elapsed_dict = _make_elapsed_dict(tid)
        elapsed_by_tid[tid] = elapsed_dict

        run_info = {
            "schema_version": "djf_v1",
            "status": "completed",
            "task_id": tid,
            "spatial": spatial,
            "temporal": temporal,
            "seed": seed,
            "season": "DJF",
            "target_column": 12,
            "input_slice": [27, 30],
            "months": 3,
            "lead": 7,
            "parameters": _PARAMS_MAP[method],
            "pre_epochs": 24,
            "ft_epochs": 10,
            "pre_batch_size": 128,
            "ft_batch_size": 20,
            "pre_lr": 0.002,
            "ft_lr": 0.0005,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "smoke": False,
            "synthetic": False,
            "weights": {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"},
            "weights_saved_before_eval": True,
            "n_train": {"CMIP5": 2961, "SODA": 100},
            "train_mse": {
                "pre": [round(0.9 - 0.02 * e, 6) for e in range(24)],
                "post": [round(0.45 - 0.015 * e, 6) for e in range(10)],
                "scratch": [round(0.65 - 0.02 * e, 6) for e in range(10)],
            },
            "elapsed_seconds": elapsed_dict,
            "code_sha256": {
                "train_djf.py": _TRAIN_HASH,
                "factorial.py": _MODEL_HASH,
            },
            "versions": {
                "python": "3.9.18",
                "torch": "2.1.0",
                "numpy": "1.26.4",
                "scipy": "1.11.4",
            },
            "slurm_job_id": "123456",
            "slurm_array_task_id": str(tid),
            "error": None,
        }
        (run_dir / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

        preds = _make_run_predictions(truth, s_idx, t_idx, seed)
        raw_runs[(spatial, temporal, seed)] = preds
        _write_predictions_csv(run_dir / "predictions.csv", list(score_djf.YEARS), truth, preds)

    midterm_cmip5_members, midterm_soda_members = _write_canonical_midterm(midterm_dir, truth)

    meta = {
        "raw_runs": raw_runs,
        "elapsed_by_tid": elapsed_by_tid,
        "midterm_cmip5_members": midterm_cmip5_members,
        "midterm_soda_members": midterm_soda_members,
    }
    return runs_root, midterm_dir, truth, meta


class TestMetricsAnalytical(unittest.TestCase):
    def test_constant_bias_exact(self) -> None:
        truth = [-2.0, -1.0, 0.0, 1.0, 2.0]
        pred = [y + 1.0 for y in truth]
        m = score_djf.compute_metrics(pred, truth)
        self.assertAlmostEqual(m["r"], 1.0, places=12)
        self.assertAlmostEqual(m["rmse_C"], 1.0, places=12)
        self.assertAlmostEqual(m["mae_C"], 1.0, places=12)
        self.assertAlmostEqual(m["bias_C"], 1.0, places=12)
        self.assertAlmostEqual(m["sd_ratio"], 1.0, places=12)

    def test_hand_solved_asymmetric_example(self) -> None:
        truth = [-1.0, 1.0, -1.0, 1.0]
        pred = [-2.0, 1.0, 0.0, 3.0]
        m = score_djf.compute_metrics(pred, truth)
        self.assertAlmostEqual(m["r"], 3.0 / math.sqrt(13.0), places=12)
        self.assertAlmostEqual(m["rmse_C"], math.sqrt(1.5), places=12)
        self.assertAlmostEqual(m["mae_C"], 1.0, places=12)
        self.assertAlmostEqual(m["bias_C"], 0.5, places=12)
        self.assertAlmostEqual(m["sd_ratio"], math.sqrt(3.25), places=12)

    def test_zero_variance_non_finite_and_bool_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_djf.compute_metrics([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])
        with self.assertRaises(ValueError):
            score_djf.compute_metrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            score_djf.compute_metrics([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            score_djf.compute_metrics([1.0, float("inf"), 3.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            score_djf.compute_metrics([True, 2.0, 3.0], [1.0, 2.0, 3.0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            score_djf.compute_metrics([1.0, 2.0, 3.0], [False, 2.0, 3.0])  # type: ignore[list-item]


class TestEnsembleThenScore(unittest.TestCase):
    def test_ensemble_then_score_differs_from_score_then_average(self) -> None:
        truth = [-2.0, -1.0, 0.0, 1.0, 2.0]
        e1 = [1.0, -1.0, 1.0, -1.0, 0.0]
        e2 = [-1.0, 0.0, -1.0, 1.0, 1.0]
        e3 = [0.0, 1.0, 0.0, 0.0, -1.0]
        seeds = [
            [y + e for y, e in zip(truth, err)]
            for err in (e1, e2, e3)
        ]

        per_seed = [score_djf.compute_metrics(s, truth) for s in seeds]
        mean_seed_rmse = sum(m["rmse_C"] for m in per_seed) / 3.0
        mean_seed_r = sum(m["r"] for m in per_seed) / 3.0

        ens = score_djf.compute_ensemble(seeds)
        ens_metrics = score_djf.compute_metrics(ens, truth)

        self.assertAlmostEqual(ens_metrics["rmse_C"], 0.0, places=12)
        self.assertAlmostEqual(ens_metrics["mae_C"], 0.0, places=12)
        self.assertAlmostEqual(ens_metrics["bias_C"], 0.0, places=12)
        self.assertAlmostEqual(ens_metrics["r"], 1.0, places=12)
        self.assertAlmostEqual(ens_metrics["sd_ratio"], 1.0, places=12)
        self.assertGreater(mean_seed_rmse, 0.7)
        self.assertLess(mean_seed_r, 0.95)


class TestStrongEventSign(unittest.TestCase):
    def test_underestimation_negative_overestimation_positive(self) -> None:
        observed = 2.50
        under_pred = 1.56
        over_pred = 2.90
        self.assertAlmostEqual(under_pred - observed, -0.94, places=12)
        self.assertLess(under_pred - observed, 0.0)
        self.assertAlmostEqual(over_pred - observed, 0.40, places=12)
        self.assertGreater(over_pred - observed, 0.0)


class TestPairedBootstrap(unittest.TestCase):
    def test_linear_quantile_exact(self) -> None:
        vals = [0.0, 10.0, 20.0, 30.0]
        self.assertAlmostEqual(score_djf.linear_quantile(vals, 0.0), 0.0, places=12)
        self.assertAlmostEqual(score_djf.linear_quantile(vals, 0.25), 7.5, places=12)
        self.assertAlmostEqual(score_djf.linear_quantile(vals, 0.5), 15.0, places=12)
        self.assertAlmostEqual(score_djf.linear_quantile(vals, 1.0), 30.0, places=12)

        seq = [float(i) for i in range(100)]
        self.assertAlmostEqual(score_djf.linear_quantile(seq, 0.025), 0.025 * 99.0, places=12)
        self.assertAlmostEqual(score_djf.linear_quantile(seq, 0.975), 0.975 * 99.0, places=12)

    def test_circular_block_indices_wrap_and_determinism(self) -> None:
        idx1 = score_djf.generate_circular_block_indices(10, 3, 200, 20261224)
        idx2 = score_djf.generate_circular_block_indices(10, 3, 200, 20261224)
        self.assertEqual(idx1, idx2)
        self.assertEqual(len(idx1), 200)
        wrapped_seen = False
        for row in idx1:
            self.assertEqual(len(row), 10)
            for b_start in (0, 3, 6):
                a, b, c = row[b_start], row[b_start + 1], row[b_start + 2]
                self.assertEqual(b, (a + 1) % 10)
                self.assertEqual(c, (a + 2) % 10)
                if a in (8, 9):
                    wrapped_seen = True
        self.assertTrue(wrapped_seen)

    def test_direction_symmetry_and_zero_crossing(self) -> None:
        truth = _make_truth_series()
        a = [0.95 * y + 0.03 * math.sin(i) for i, y in enumerate(truth)]
        b = [0.55 * y - 0.15 * math.cos(i) for i, y in enumerate(truth)]

        res_ab = score_djf.paired_circular_bootstrap(
            a, b, truth, block=3, draws=400, bootstrap_seed=777, backend="stdlib"
        )
        res_ba = score_djf.paired_circular_bootstrap(
            b, a, truth, block=3, draws=400, bootstrap_seed=777, backend="stdlib"
        )

        # a is strictly better than b: delta_r > 0, delta_rmse < 0, delta_mae < 0
        self.assertGreater(res_ab["delta_r"], 0.0)
        self.assertLess(res_ab["delta_rmse_C"], 0.0)
        self.assertLess(res_ab["delta_mae_C"], 0.0)
        self.assertFalse(res_ab["r_crosses_zero"])
        self.assertFalse(res_ab["rmse_crosses_zero"])
        self.assertFalse(res_ab["mae_crosses_zero"])

        # Exact antisymmetry when swapping a and b with the same shared indices
        self.assertAlmostEqual(res_ab["delta_r"], -res_ba["delta_r"], places=12)
        self.assertAlmostEqual(res_ab["r_ci_low"], -res_ba["r_ci_high"], places=12)
        self.assertAlmostEqual(res_ab["r_ci_high"], -res_ba["r_ci_low"], places=12)
        self.assertAlmostEqual(res_ab["delta_rmse_C"], -res_ba["delta_rmse_C"], places=12)
        self.assertAlmostEqual(res_ab["rmse_ci_low"], -res_ba["rmse_ci_high"], places=12)
        self.assertAlmostEqual(res_ab["rmse_ci_high"], -res_ba["rmse_ci_low"], places=12)
        self.assertAlmostEqual(res_ab["delta_mae_C"], -res_ba["delta_mae_C"], places=12)
        self.assertAlmostEqual(res_ab["mae_ci_low"], -res_ba["mae_ci_high"], places=12)
        self.assertAlmostEqual(res_ab["mae_ci_high"], -res_ba["mae_ci_low"], places=12)

        # Identical series -> delta = 0, closed CI [0, 0] crosses zero
        res_eq = score_djf.paired_circular_bootstrap(
            a, a, truth, block=3, draws=100, bootstrap_seed=777, backend="stdlib"
        )
        self.assertEqual(res_eq["delta_r"], 0.0)
        self.assertEqual(res_eq["r_ci_low"], 0.0)
        self.assertEqual(res_eq["r_ci_high"], 0.0)
        self.assertTrue(res_eq["r_crosses_zero"])
        self.assertTrue(res_eq["rmse_crosses_zero"])
        self.assertTrue(res_eq["mae_crosses_zero"])

    def test_degenerate_and_out_of_range_bootstrap_indices_rejected(self) -> None:
        truth = [-1.0, 0.0, 1.0, 2.0, -2.0, 0.5]
        a_const = [1.0] * 6
        b = [0.8 * y for y in truth]
        with self.assertRaises(ValueError):
            score_djf.paired_circular_bootstrap(
                a_const, b, truth, block=2, draws=20, backend="stdlib"
            )

        # Degenerate draw forced via explicit indices repeating a constant sub-block
        a_var = [1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        bad_indices = [[0, 1, 0, 1, 0, 1]]
        with self.assertRaises(ValueError):
            score_djf.paired_circular_bootstrap(
                a_var, b, truth, block=2, draws=1, indices=bad_indices, backend="stdlib"
            )

        # Negative, upper-out-of-range, and bool custom indices rejected (no silent wrap)
        for invalid in (
            [[-1, 0, 1, 2, 3, 4]],
            [[0, 1, 2, 3, 4, 6]],
            [[True, 1, 2, 3, 4, 5]],
        ):
            with self.assertRaises(ValueError):
                score_djf.paired_circular_bootstrap(
                    a_var, b, truth, block=2, draws=1, indices=invalid, backend="stdlib"
                )
            if score_djf.np is not None:
                with self.assertRaises(ValueError):
                    score_djf.paired_circular_bootstrap(
                        a_var, b, truth, block=2, draws=1, indices=invalid, backend="numpy"
                    )

        if score_djf.np is not None:
            for arr in (
                score_djf.np.asarray([[-1, 0, 1, 2, 3, 4]], dtype=score_djf.np.intp),
                score_djf.np.asarray([[0, 1, 2, 3, 4, 6]], dtype=score_djf.np.intp),
                score_djf.np.asarray([[True, False, True, False, True, False]]),
            ):
                with self.assertRaises(ValueError):
                    score_djf.paired_circular_bootstrap(
                        a_var, b, truth, block=2, draws=1, indices_arr=arr, backend="numpy"
                    )

    def test_numpy_and_stdlib_backends_match_when_numpy_available(self) -> None:
        if score_djf.np is None:
            self.skipTest("NumPy is not installed in this environment")
        truth = _make_truth_series()
        a = [0.92 * y + 0.05 * math.sin(i) for i, y in enumerate(truth)]
        b = [0.76 * y - 0.07 * math.cos(i) for i, y in enumerate(truth)]
        res_std = score_djf.paired_circular_bootstrap(
            a, b, truth, block=3, draws=500, bootstrap_seed=20261224, backend="stdlib"
        )
        res_np = score_djf.paired_circular_bootstrap(
            a, b, truth, block=3, draws=500, bootstrap_seed=20261224, backend="numpy"
        )
        for key in (
            "delta_r",
            "r_ci_low",
            "r_ci_high",
            "delta_rmse_C",
            "rmse_ci_low",
            "rmse_ci_high",
            "delta_mae_C",
            "mae_ci_low",
            "mae_ci_high",
        ):
            self.assertAlmostEqual(res_std[key], res_np[key], places=12)
        for key in ("r_crosses_zero", "rmse_crosses_zero", "mae_crosses_zero"):
            self.assertEqual(res_std[key], res_np[key])


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_djf_scores_"))
        self.runs_root, self.midterm_dir, self.truth, self.meta = _build_synthetic_workspace(
            self.tmpdir
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _read_csv(self, path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames is not None
            return list(reader.fieldnames), list(reader)

    def test_full_end_to_end_outputs_and_no_raw_or_path_leakage(self) -> None:
        out_dir = self.tmpdir / "scores_out"
        summary = score_djf.score_djf(
            runs_root=self.runs_root,
            midterm_dir=self.midterm_dir,
            out_dir=out_dir,
            blocks=(3, 2, 5),
            draws=200,
            bootstrap_seed=20261224,
            backend="stdlib",
        )

        # Exactly the 6 publishable files exist; no raw per-year predictions file
        written_files = sorted(p.name for p in out_dir.iterdir())
        self.assertEqual(written_files, sorted(score_djf.OUTPUT_FILENAMES))
        self.assertEqual(summary["compute_backend"], "stdlib")

        # 1. ocean_stage_methods.csv (74 rows)
        h_ocean, ocean_rows = self._read_csv(out_dir / "ocean_stage_methods.csv")
        self.assertEqual(h_ocean, score_djf.OCEAN_STAGE_HEADER)
        self.assertEqual(len(ocean_rows), 74)

        # 2. ensemble_metrics.csv (20 rows)
        h_ens, ens_rows = self._read_csv(out_dir / "ensemble_metrics.csv")
        self.assertEqual(h_ens, score_djf.OCEAN_STAGE_HEADER)
        self.assertEqual(len(ens_rows), 20)
        self.assertTrue(all(r["member"] == "ensemble" for r in ens_rows))

        # Verify ensemble-then-scored values independently for cnn_lstm post & midterm_cnn post
        cnn_lstm_post_ens = score_djf.compute_ensemble(
            [self.meta["raw_runs"][("cnn", "lstm", s)]["post"] for s in (42, 43, 44)]
        )
        expected_cnn_m = score_djf.compute_metrics(cnn_lstm_post_ens, self.truth)
        cnn_row = next(
            r for r in ens_rows if r["method"] == "cnn_lstm" and r["stage"] == "post"
        )
        self.assertAlmostEqual(float(cnn_row["r"]), expected_cnn_m["r"], places=8)
        self.assertAlmostEqual(float(cnn_row["rmse_C"]), expected_cnn_m["rmse_C"], places=8)
        self.assertAlmostEqual(float(cnn_row["mae_C"]), expected_cnn_m["mae_C"], places=8)
        self.assertAlmostEqual(float(cnn_row["bias_C"]), expected_cnn_m["bias_C"], places=8)
        self.assertAlmostEqual(float(cnn_row["sd_ratio"]), expected_cnn_m["sd_ratio"], places=8)
        # Deliberate strong event signs: 1997 underestimated (-0.85), 2015 overestimated (+0.35)
        self.assertAlmostEqual(float(cnn_row["err_1997_C"]), -0.85, places=8)
        self.assertAlmostEqual(float(cnn_row["err_2015_C"]), 0.35, places=8)

        midterm_post_ens = score_djf.compute_ensemble(self.meta["midterm_soda_members"])
        expected_mid_m = score_djf.compute_metrics(midterm_post_ens, self.truth)
        mid_row = next(
            r for r in ens_rows if r["method"] == "midterm_cnn" and r["stage"] == "post"
        )
        self.assertAlmostEqual(float(mid_row["r"]), expected_mid_m["r"], places=8)
        self.assertAlmostEqual(float(mid_row["rmse_C"]), expected_mid_m["rmse_C"], places=8)

        # 3. seed_metrics.csv (54 rows, explicit integer seed)
        h_seed, seed_rows = self._read_csv(out_dir / "seed_metrics.csv")
        self.assertEqual(h_seed, score_djf.SEED_METRICS_HEADER)
        self.assertEqual(len(seed_rows), 54)
        self.assertEqual({int(r["seed"]) for r in seed_rows}, {42, 43, 44})

        # 4. paired_comparisons.csv (9 groups, 40 pairs x 3 blocks = 120 rows)
        h_pair, pair_rows = self._read_csv(out_dir / "paired_comparisons.csv")
        self.assertEqual(h_pair, score_djf.PAIRED_COMPARISONS_HEADER)
        self.assertEqual(len(pair_rows), 120)
        group_counts: Dict[str, int] = {}
        for row in pair_rows:
            g = row["comparison_group"]
            group_counts[g] = group_counts.get(g, 0) + 1
            self.assertEqual(int(row["n_years"]), 34)
            self.assertEqual(int(row["draws"]), 200)
            self.assertIn(row["r_crosses_zero"], ("True", "False"))
            self.assertIn(row["rmse_crosses_zero"], ("True", "False"))
            self.assertIn(row["mae_crosses_zero"], ("True", "False"))
        self.assertEqual(
            group_counts,
            {
                "vs_midterm_post": 18,
                "midterm_transfer": 3,
                "temporal_within_spatial_post": 9,
                "temporal_within_spatial_pre": 9,
                "temporal_within_spatial_scratch": 9,
                "spatial_within_temporal_post": 18,
                "transfer_post_vs_pre": 18,
                "transfer_post_vs_scratch": 18,
                "transfer_pre_vs_scratch": 18,
            },
        )

        # 5. strong_events.csv (148 rows)
        h_ev, ev_rows = self._read_csv(out_dir / "strong_events.csv")
        self.assertEqual(h_ev, score_djf.STRONG_EVENTS_HEADER)
        self.assertEqual(len(ev_rows), 148)
        for row in ev_rows:
            obs = float(row["observed_C"])
            pred = float(row["predicted_C"])
            err = float(row["error_C"])
            self.assertAlmostEqual(err, pred - obs, places=8)
        ev_1997 = next(
            r
            for r in ev_rows
            if r["year"] == "1997"
            and r["method"] == "cnn_lstm"
            and r["stage"] == "post"
            and r["member"] == "ensemble"
        )
        self.assertEqual(ev_1997["winter"], "1997/98")
        self.assertAlmostEqual(float(ev_1997["error_C"]), -0.85, places=8)
        ev_2015 = next(
            r
            for r in ev_rows
            if r["year"] == "2015"
            and r["method"] == "cnn_lstm"
            and r["stage"] == "post"
            and r["member"] == "ensemble"
        )
        self.assertEqual(ev_2015["winter"], "2015/16")
        self.assertAlmostEqual(float(ev_2015["error_C"]), 0.35, places=8)

        # 6. run_config.json (strict whitelist keys, 5-key elapsed_seconds, no paths/raw leakage)
        cfg_text = (out_dir / "run_config.json").read_text(encoding="utf-8")
        cfg = json.loads(cfg_text)
        self.assertEqual(cfg["schema_version"], "djf_v1")
        self.assertEqual(cfg["n_years"], 34)
        self.assertEqual(cfg["first_year"], 1984)
        self.assertEqual(cfg["last_year"], 2017)
        self.assertEqual(cfg["n_runs"], 18)
        self.assertEqual(cfg["midterm_members"], 12)
        self.assertEqual(cfg["blocks"], [3, 2, 5])
        self.assertEqual(cfg["bootstrap_draws"], 200)
        self.assertEqual(cfg["bootstrap_seed"], 20261224)
        self.assertEqual(cfg["parameters_by_method"], _PARAMS_MAP)
        self.assertEqual(set(cfg["code_sha256"].keys()), {"train_djf.py", "factorial.py"})
        self.assertEqual(cfg["code_sha256"]["train_djf.py"], _TRAIN_HASH)
        self.assertEqual(cfg["code_sha256"]["factorial.py"], _MODEL_HASH)
        self.assertEqual(set(cfg["score_code_sha256"].keys()), {"score_djf.py"})
        self.assertEqual(
            set(cfg["train_versions"].keys()), {"python", "torch", "numpy", "scipy"}
        )
        self.assertEqual(set(cfg["score_versions"].keys()), {"python", "numpy"})
        self.assertNotIn("truth", cfg)
        self.assertNotIn("predictions", cfg)
        self.assertNotIn("slurm_job_id", cfg)
        self.assertNotIn(str(self.tmpdir), cfg_text)
        self.assertNotIn("/", cfg_text)
        self.assertNotIn("\\", cfg_text)

        self.assertEqual(len(cfg["runs"]), 18)
        expected_total_elapsed = sum(
            self.meta["elapsed_by_tid"][tid]["total"] for tid in range(18)
        )
        self.assertAlmostEqual(
            cfg["elapsed_seconds_summary"]["total"], expected_total_elapsed, places=9
        )
        for run_entry in cfg["runs"]:
            self.assertEqual(
                set(run_entry["elapsed_seconds"].keys()),
                {"pre", "post", "scratch", "eval", "total"},
            )
            self.assertEqual(
                run_entry["elapsed_seconds"],
                self.meta["elapsed_by_tid"][run_entry["task_id"]],
            )

    def test_train_versions_per_run_fallback_preserves_all_18_runs(self) -> None:
        # Mutate one run's torch version to None (different from other 17 runs)
        p = self.runs_root / "fno-transformer-44" / "run.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["versions"]["torch"] = None
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

        out_dir = self.tmpdir / "mixed_versions_out"
        score_djf.score_djf(
            runs_root=self.runs_root,
            midterm_dir=self.midterm_dir,
            out_dir=out_dir,
            blocks=(3,),
            draws=30,
            backend="stdlib",
        )
        cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cfg["train_versions"]), 18)
        self.assertIsNone(cfg["train_versions"]["fno-transformer-44"]["torch"])
        for run_key, ver_map in cfg["train_versions"].items():
            self.assertEqual(set(ver_map.keys()), {"python", "torch", "numpy", "scipy"})

    def test_cli_accepts_preexisting_empty_out_dir_and_truth_within_tol(self) -> None:
        # Perturb midterm truth by 5e-8 (within 1e-7 tolerance) -> must succeed
        mid_file = sorted((self.midterm_dir / "DJF").glob("C*H*_seed*.json"))[0]
        payload = json.loads(mid_file.read_text(encoding="utf-8"))
        payload["truth"][0] = payload["truth"][0] + 5e-8
        mid_file.write_text(json.dumps(payload), encoding="utf-8")

        empty_out = self.tmpdir / "empty_out"
        empty_out.mkdir()
        rc = score_djf.main(
            [
                "--runs-root",
                str(self.runs_root),
                "--midterm-dir",
                str(self.midterm_dir),
                "--out",
                str(empty_out),
                "--blocks",
                "3",
                "--draws",
                "50",
                "--bootstrap-seed",
                "12345",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            sorted(p.name for p in empty_out.iterdir()),
            sorted(score_djf.OUTPUT_FILENAMES),
        )


class TestTrainDjfContractIntegration(unittest.TestCase):
    """Cross-module regression test using the real frozen train_djf.build_initial_run_record."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_m2_m3_contract_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_real_train_djf_record_builder_accepted_end_to_end(self) -> None:
        runs_root = self.tmpdir / "m2_runs"
        midterm_dir = self.tmpdir / "midterm"
        out_dir = self.tmpdir / "m3_scores"
        runs_root.mkdir(parents=True)

        truth = _make_truth_series()
        _write_canonical_midterm(midterm_dir, truth)

        expected_total_elapsed = 0.0
        for tid in range(18):
            spatial, temporal, seed = train_djf.task_id_to_config(tid)
            s_idx = train_djf.SPATIALS.index(spatial)
            t_idx = train_djf.TEMPORALS.index(temporal)
            method = f"{spatial}_{temporal}"
            run_dir = runs_root / train_djf.run_dir_name(spatial, temporal, seed)
            run_dir.mkdir(parents=True)

            record = train_djf.build_initial_run_record(
                task_id=tid,
                spatial=spatial,
                temporal=temporal,
                seed=seed,
                pre_epochs=train_djf.DEFAULT_PRE_EPOCHS,
                ft_epochs=train_djf.DEFAULT_FT_EPOCHS,
                pre_batch_size=train_djf.DEFAULT_PRE_BATCH_SIZE,
                ft_batch_size=train_djf.DEFAULT_FT_BATCH_SIZE,
                pre_lr=train_djf.DEFAULT_PRE_LR,
                ft_lr=train_djf.DEFAULT_FT_LR,
                weight_decay=train_djf.DEFAULT_WEIGHT_DECAY,
                grad_clip=train_djf.DEFAULT_GRAD_CLIP,
                smoke=False,
                synthetic=False,
                code_sha256={"train_djf.py": _TRAIN_HASH, "factorial.py": _MODEL_HASH},
            )
            record["parameters"] = _PARAMS_MAP[method]
            record["n_train"] = {"CMIP5": 2961, "SODA": 100}
            record["train_mse"] = {
                "pre": [round(0.8 - 0.01 * e, 6) for e in range(train_djf.DEFAULT_PRE_EPOCHS)],
                "post": [round(0.4 - 0.01 * e, 6) for e in range(train_djf.DEFAULT_FT_EPOCHS)],
                "scratch": [round(0.6 - 0.01 * e, 6) for e in range(train_djf.DEFAULT_FT_EPOCHS)],
            }
            record["elapsed_seconds"] = _make_elapsed_dict(tid)
            expected_total_elapsed += record["elapsed_seconds"]["total"]
            record["weights"] = dict(train_djf.WEIGHT_FILENAMES)
            record["weights_saved_before_eval"] = True
            record["versions"] = {
                "python": "3.9.18",
                "torch": "2.1.2+cpu",
                "numpy": "1.26.4",
                "scipy": "1.11.4",
            }
            record["status"] = "completed"
            record["error"] = None

            for fname in train_djf.WEIGHT_FILENAMES.values():
                (run_dir / fname).write_bytes(b"frozen-state-dict")

            preds = _make_run_predictions(truth, s_idx, t_idx, seed)
            train_djf.atomic_write_predictions_csv(
                run_dir / "predictions.csv",
                years=train_djf.GODAS_YEARS,
                truth=truth,
                preds=preds,
            )
            train_djf.atomic_write_json(run_dir / "run.json", record)

            # Confirm M2's own inspector also accepts the run directory
            ok, reason = train_djf.inspect_completed_run(
                run_dir=run_dir,
                task_id=tid,
                spatial=spatial,
                temporal=temporal,
                seed=seed,
                smoke=False,
                synthetic=False,
            )
            self.assertTrue(ok, reason)

        summary = score_djf.score_djf(
            runs_root=runs_root,
            midterm_dir=midterm_dir,
            out_dir=out_dir,
            blocks=(3, 2, 5),
            draws=100,
            bootstrap_seed=20261224,
            backend="stdlib",
        )
        self.assertEqual(
            summary["counts"],
            {
                "ocean_stage_methods": 74,
                "ensemble_metrics": 20,
                "seed_metrics": 54,
                "paired_comparisons": 120,
                "strong_events": 148,
            },
        )
        cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            cfg["elapsed_seconds_summary"]["total"], expected_total_elapsed, places=9
        )
        self.assertEqual(set(cfg["code_sha256"].keys()), {"train_djf.py", "factorial.py"})
        self.assertEqual(
            set(cfg["train_versions"].keys()), {"python", "torch", "numpy", "scipy"}
        )


class TestContractRejections(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_djf_reject_"))
        self.runs_root, self.midterm_dir, self.truth, _ = _build_synthetic_workspace(self.tmpdir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _run_expect_error(
        self,
        exc_type: Any,
        out_dir: Optional[Path] = None,
        blocks: Tuple[Any, ...] = (3,),
    ) -> None:
        target = out_dir if out_dir is not None else (self.tmpdir / "should_not_exist")
        with self.assertRaises(exc_type):
            score_djf.score_djf(
                runs_root=self.runs_root,
                midterm_dir=self.midterm_dir,
                out_dir=target,
                blocks=blocks,
                draws=20,
                backend="stdlib",
            )
        if out_dir is None:
            self.assertFalse(target.exists())

    def _mutate_run_json(self, run_name: str, updates: Dict[str, Any], allow_nan: bool = False) -> None:
        p = self.runs_root / run_name / "run.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data.update(updates)
        p.write_text(json.dumps(data, indent=2, allow_nan=allow_nan), encoding="utf-8")

    def test_reject_missing_run(self) -> None:
        shutil.rmtree(self.runs_root / "fno-transformer-44")
        self._run_expect_error(ValueError)

    def test_reject_non_completed_status(self) -> None:
        self._mutate_run_json("cnn-lstm-42", {"status": "failed"})
        self._run_expect_error(ValueError)

    def test_reject_smoke_and_synthetic_flags(self) -> None:
        self._mutate_run_json("cnn-lstm-42", {"smoke": True})
        self._run_expect_error(ValueError)
        self._mutate_run_json("cnn-lstm-42", {"smoke": False, "synthetic": True})
        self._run_expect_error(ValueError)

    def test_reject_weights_not_saved_before_eval_or_non_null_error(self) -> None:
        self._mutate_run_json("unet-lstm-43", {"weights_saved_before_eval": False})
        self._run_expect_error(ValueError)
        self._mutate_run_json(
            "unet-lstm-43", {"weights_saved_before_eval": True, "error": "boom"}
        )
        self._run_expect_error(ValueError)

    def test_reject_empty_weight_file_and_invalid_weights_manifest(self) -> None:
        self._mutate_run_json(
            "unet-transformer-42",
            {"weights": {"pre": "wrong.pt", "post": "post.pt", "scratch": "scratch.pt"}},
        )
        self._run_expect_error(ValueError)

        self._mutate_run_json(
            "unet-transformer-42",
            {
                "weights": {
                    "pre": "pre.pt",
                    "post": "post.pt",
                    "scratch": "scratch.pt",
                    "extra": "extra.pt",
                }
            },
        )
        self._run_expect_error(ValueError)

        self._mutate_run_json(
            "unet-transformer-42",
            {"weights": {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"}},
        )
        (self.runs_root / "unet-transformer-42" / "post.pt").write_bytes(b"")
        self._run_expect_error(ValueError)

    def test_reject_invalid_elapsed_seconds_variants(self) -> None:
        valid_elapsed = _make_elapsed_dict(0)

        # Scalar float
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": 12.5})
        self._run_expect_error(ValueError)

        # Missing key
        missing_eval = {k: v for k, v in valid_elapsed.items() if k != "eval"}
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": missing_eval})
        self._run_expect_error(ValueError)

        # Extra key
        extra_key = dict(valid_elapsed)
        extra_key["extra"] = 1.0
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": extra_key})
        self._run_expect_error(ValueError)

        # Negative value
        neg_val = dict(valid_elapsed)
        neg_val["pre"] = -0.1
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": neg_val})
        self._run_expect_error(ValueError)

        # NaN and Inf
        nan_val = dict(valid_elapsed)
        nan_val["total"] = float("nan")
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": nan_val}, allow_nan=True)
        self._run_expect_error(ValueError)

        inf_val = dict(valid_elapsed)
        inf_val["post"] = float("inf")
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": inf_val}, allow_nan=True)
        self._run_expect_error(ValueError)

        # Bool value (isinstance(True, int) pitfall)
        bool_val = dict(valid_elapsed)
        bool_val["scratch"] = True  # type: ignore[assignment]
        self._mutate_run_json("cnn-lstm-42", {"elapsed_seconds": bool_val})
        self._run_expect_error(ValueError)

    def test_reject_bad_versions_and_extra_code_sha256_keys(self) -> None:
        # Missing versions field
        p = self.runs_root / "cnn-lstm-43" / "run.json"
        orig_text = p.read_text(encoding="utf-8")
        data = json.loads(orig_text)
        del data["versions"]
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self._run_expect_error(ValueError)

        # Extra version key (e.g. hostname)
        p.write_text(orig_text, encoding="utf-8")
        self._mutate_run_json(
            "cnn-lstm-43",
            {
                "versions": {
                    "python": "3.9.18",
                    "torch": "2.1.0",
                    "numpy": "1.26.4",
                    "scipy": "1.11.4",
                    "hostname": "login01",
                }
            },
        )
        self._run_expect_error(ValueError)

        # Path separator or newline in version string
        for bad_ver in ("/usr/bin/python3.9", "C:\\Python39\\python.exe", "3.9.18\nextra", "   "):
            self._mutate_run_json(
                "cnn-lstm-43",
                {
                    "versions": {
                        "python": bad_ver,
                        "torch": "2.1.0",
                        "numpy": "1.26.4",
                        "scipy": "1.11.4",
                    }
                },
            )
            self._run_expect_error(ValueError)

        # Extra key in code_sha256
        p.write_text(orig_text, encoding="utf-8")
        self._mutate_run_json(
            "cnn-lstm-43",
            {
                "code_sha256": {
                    "train_djf.py": _TRAIN_HASH,
                    "factorial.py": _MODEL_HASH,
                    "/abs/path/extra.py": "c" * 64,
                }
            },
        )
        self._run_expect_error(ValueError)

    def test_reject_bad_csv_header_and_year_errors(self) -> None:
        csv_path = self.runs_root / "cnn-lstm-42" / "predictions.csv"
        orig_csv = csv_path.read_text(encoding="utf-8")

        # Reordered CSV header
        lines = orig_csv.splitlines()
        bad_header = ["year,truth,post,pre,scratch"] + lines[1:]
        csv_path.write_text("\n".join(bad_header) + "\n", encoding="utf-8")
        self._run_expect_error(ValueError)

        # Missing year (33 rows)
        csv_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        self._run_expect_error(ValueError)

        # Duplicate year
        dup_lines = list(lines)
        dup_lines[2] = dup_lines[1]
        csv_path.write_text("\n".join(dup_lines) + "\n", encoding="utf-8")
        self._run_expect_error(ValueError)

        # Out-of-order years
        swap_lines = list(lines)
        swap_lines[5], swap_lines[6] = swap_lines[6], swap_lines[5]
        csv_path.write_text("\n".join(swap_lines) + "\n", encoding="utf-8")
        self._run_expect_error(ValueError)

    def test_reject_non_finite_value_in_predictions(self) -> None:
        csv_path = self.runs_root / "fno-lstm-43" / "predictions.csv"
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        cols = lines[10].split(",")
        cols[3] = "nan"
        lines[10] = ",".join(cols)
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._run_expect_error(ValueError)

    def test_reject_cross_run_truth_mismatch(self) -> None:
        csv_path = self.runs_root / "fno-lstm-44" / "predictions.csv"
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        cols = lines[4].split(",")
        cols[1] = f"{float(cols[1]) + 1e-4:.10f}"
        lines[4] = ",".join(cols)
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._run_expect_error(ValueError)

    def test_reject_midterm_truth_grid_and_filename_violations(self) -> None:
        djf_dir = self.midterm_dir / "DJF"
        mid_files = sorted(djf_dir.glob("C*H*_seed*.json"))
        orig0 = mid_files[0].read_text(encoding="utf-8")

        # 1. Truth mismatch > 1e-7
        payload = json.loads(orig0)
        payload["truth"][3] = payload["truth"][3] + 1e-4
        mid_files[0].write_text(json.dumps(payload), encoding="utf-8")
        self._run_expect_error(ValueError)
        mid_files[0].write_text(orig0, encoding="utf-8")

        # 2. Filename vs content mismatch (swap contents of two valid grid files)
        orig1 = mid_files[1].read_text(encoding="utf-8")
        mid_files[0].write_text(orig1, encoding="utf-8")
        mid_files[1].write_text(orig0, encoding="utf-8")
        self._run_expect_error(ValueError)
        mid_files[0].write_text(orig0, encoding="utf-8")
        mid_files[1].write_text(orig1, encoding="utf-8")

        # 3. 12 distinct files but out-of-grid c=40 replacing C30H30_seed42.json
        target_f = djf_dir / "C30H30_seed42.json"
        saved_c30 = target_f.read_text(encoding="utf-8")
        c40_payload = json.loads(saved_c30)
        c40_payload["c"] = 40
        target_f.unlink()
        c40_file = djf_dir / "C40H30_seed42.json"
        c40_file.write_text(json.dumps(c40_payload), encoding="utf-8")
        self._run_expect_error(ValueError)
        c40_file.unlink()
        target_f.write_text(saved_c30, encoding="utf-8")

        # 4. 12 distinct files with invalid seeds (1, 2, 3) instead of (42, 43, 44)
        bad_midterm = self.tmpdir / "midterm_bad_seeds"
        _write_canonical_midterm(bad_midterm, self.truth, seed_values=(1, 2, 3))
        with self.assertRaises(ValueError):
            score_djf.score_djf(
                runs_root=self.runs_root,
                midterm_dir=bad_midterm,
                out_dir=self.tmpdir / "bad_mid_out",
                blocks=(3,),
                draws=20,
                backend="stdlib",
            )
        self.assertFalse((self.tmpdir / "bad_mid_out").exists())

        # 5. Missing midterm file (11 < 12)
        mid_files[-1].unlink()
        self._run_expect_error(ValueError)

    def test_reject_hyperparam_n_train_and_train_mse_violations(self) -> None:
        self._mutate_run_json("cnn-transformer-42", {"ft_epochs": 9})
        self._run_expect_error(ValueError)

        self._mutate_run_json("cnn-transformer-42", {"ft_epochs": 10, "pre_lr": 0.001})
        self._run_expect_error(ValueError)

        self._mutate_run_json("cnn-transformer-42", {"pre_lr": 0.002, "task_id": 99})
        self._run_expect_error(ValueError)

        self._mutate_run_json(
            "cnn-transformer-42",
            {"task_id": 3, "n_train": {"CMIP5": 2960, "SODA": 100}},
        )
        self._run_expect_error(ValueError)

        # Wrong train_mse length
        self._mutate_run_json(
            "cnn-transformer-42",
            {
                "n_train": {"CMIP5": 2961, "SODA": 100},
                "train_mse": {
                    "pre": [0.5] * 24,
                    "post": [0.3] * 9,
                    "scratch": [0.4] * 10,
                },
            },
        )
        self._run_expect_error(ValueError)

        # Negative train_mse value
        self._mutate_run_json(
            "cnn-transformer-42",
            {
                "train_mse": {
                    "pre": [0.5] * 24,
                    "post": [0.3] * 9 + [-0.01],
                    "scratch": [0.4] * 10,
                },
            },
        )
        self._run_expect_error(ValueError)

    def test_reject_code_hash_and_parameter_inconsistency(self) -> None:
        self._mutate_run_json(
            "unet-lstm-44",
            {"code_sha256": {"train_djf.py": "c" * 64, "factorial.py": _MODEL_HASH}},
        )
        self._run_expect_error(ValueError)

        self._mutate_run_json(
            "unet-lstm-44",
            {
                "code_sha256": {"train_djf.py": _TRAIN_HASH, "factorial.py": _MODEL_HASH},
                "parameters": _PARAMS_MAP["unet_lstm"] + 1,
            },
        )
        self._run_expect_error(ValueError)

    def test_reject_invalid_and_duplicate_blocks(self) -> None:
        for bad_blocks in ((), (0,), (-2,), (35,), (True,), (3, 3)):
            self._run_expect_error(ValueError, blocks=bad_blocks)

    def test_reject_non_empty_out_dir_and_file_out_path(self) -> None:
        non_empty = self.tmpdir / "occupied"
        non_empty.mkdir()
        sentinel = non_empty / "existing.txt"
        sentinel.write_text("do not overwrite\n", encoding="utf-8")
        self._run_expect_error(FileExistsError, out_dir=non_empty)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not overwrite\n")

        file_path = self.tmpdir / "not_a_dir.txt"
        file_path.write_text("file\n", encoding="utf-8")
        self._run_expect_error(FileExistsError, out_dir=file_path)


if __name__ == "__main__":
    unittest.main()
