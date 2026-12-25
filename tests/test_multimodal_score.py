"""Unit and end-to-end tests for scripts/multimodal_score.py (Python 3.9, unittest/pytest)."""

from __future__ import annotations

import csv
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Tuple
import unittest
from unittest import mock

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np
    from scripts import multimodal_score as ms


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _read_csv(path: Path) -> Tuple[List[str], List[List[str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _make_csv_bytes(header: List[str], rows: List[List[Any]]) -> bytes:
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(repr(x) if isinstance(x, float) else str(x) for x in row))
    return ("\n".join(lines) + "\n").encode("utf-8")


@unittest.skipUnless(HAS_NUMPY, "numpy is required")
class TestMetricsAndBootstrap(unittest.TestCase):
    """Verify mathematical definitions without filesystem fixtures."""

    def test_hand_metrics_and_season_first_all(self) -> None:
        truth = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        pred = np.array([2.0, 2.0, 4.0, 4.0], dtype=np.float64)
        m = ms.metrics(pred, truth)
        # err = [1, 0, 1, 0] -> mse=0.5, rmse=sqrt(0.5), mae=0.5, bias=0.5
        # pd = [-1, -1, 1, 1], td = [-1.5, -0.5, 0.5, 1.5]
        # sp = 1.0, st = sqrt(1.25), cov = 1.0 -> r = 1 / sqrt(1.25)
        self.assertAlmostEqual(float(m["rmse"]), np.sqrt(0.5), places=12)
        self.assertAlmostEqual(float(m["mae"]), 0.5, places=12)
        self.assertAlmostEqual(float(m["bias"]), 0.5, places=12)
        self.assertAlmostEqual(float(m["sd_ratio"]), 1.0 / np.sqrt(1.25), places=12)
        self.assertAlmostEqual(float(m["r"]), 1.0 / np.sqrt(1.25), places=12)

        # Verify ALL is the arithmetic mean of 12 seasonal metrics, NOT flattened 216 points.
        rng = np.random.RandomState(11)
        base_t = rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        season_shifts = np.linspace(-5.0, 5.0, 12)[:, None]
        t12 = base_t + season_shifts
        p12 = base_t * 0.8 + season_shifts + 0.2 * rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        p_by_step = {
            st: {
                v: np.broadcast_to(p12[:, :, None, None], (12, ms.N_YEARS, 3, 3)).copy()
                for v in ms.VARIANTS
            }
            for st in ms.STEPS
        }
        raw_o = np.broadcast_to(p12[:, :, None], (12, ms.N_YEARS, 3)).copy()
        ref_o = np.broadcast_to(p12[:, :, None], (12, ms.N_YEARS, 3)).copy()
        pcounts = {v: {"total": 100, "trainable": 50} for v in ms.VARIANTS}
        rows = ms.metrics_rows(t12, raw_o, ref_o, p_by_step, pcounts)
        self.assertEqual(len(rows), 1001)
        joint60_all = [r for r in rows if r[0] == "joint" and r[1] == 60 and r[2] == "ALL"][0]
        m12 = ms.metrics(p12, t12)
        flat = ms.metrics(p12.reshape(-1), t12.reshape(-1))
        self.assertAlmostEqual(joint60_all[7], float(m12["rmse"].mean()), places=12)
        self.assertAlmostEqual(joint60_all[8], float(m12["r"].mean()), places=12)
        self.assertAlmostEqual(joint60_all[9], float(m12["mae"].mean()), places=12)
        self.assertAlmostEqual(joint60_all[10], float(m12["bias"].mean()), places=12)
        self.assertAlmostEqual(joint60_all[11], float(m12["sd_ratio"].mean()), places=12)
        self.assertGreater(abs(joint60_all[8] - float(flat["r"])), 1e-2)

    def test_undefined_r_and_zero_variance_truth(self) -> None:
        truth = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        const_pred = np.full(4, 2.5, dtype=np.float64)
        m = ms.metrics(const_pred, truth)
        self.assertTrue(np.isnan(m["r"]))
        self.assertAlmostEqual(float(m["rmse"]), np.sqrt(1.25), places=12)
        self.assertAlmostEqual(float(m["sd_ratio"]), 0.0, places=12)

        with self.assertRaises(ValueError):
            ms.metrics(const_pred, np.full(4, 1.0, dtype=np.float64))

    def test_ensemble_before_scoring(self) -> None:
        rng = np.random.RandomState(23)
        truth = rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        offsets = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        # Members cancel in BOTH ocean and adapter dimensions: mean error == 0.
        members = (
            truth[:, :, None, None]
            + offsets[None, None, :, None]
            + offsets[None, None, None, :]
        )
        p_by_step = {st: {v: members.copy() for v in ms.VARIANTS} for st in ms.STEPS}
        raw_o = truth[:, :, None] + offsets[None, None, :]
        ref_o = truth[:, :, None] + offsets[None, None, :]
        pcounts = {v: {"total": 10, "trainable": 5} for v in ms.VARIANTS}
        rows = ms.metrics_rows(truth, raw_o, ref_o, p_by_step, pcounts)
        for row in rows:
            if row[2] in ("JFM", "DJF", "ALL"):
                self.assertAlmostEqual(row[7], 0.0, places=12)
                self.assertAlmostEqual(row[8], 1.0, places=12)
        # Confirm member-level mean RMSE would have been strictly positive.
        self.assertGreater(float(ms.metrics(members[:, :, 0, 0], truth)["rmse"].mean()), 1.0)

    def test_circular_block_bootstrap_repro_sync_and_nan(self) -> None:
        draws = 40
        for block in ms.BLOCKS:
            got = ms.block_indices(ms.N_YEARS, block, draws, ms.BOOTSTRAP_SEED)
            rng = np.random.RandomState([ms.BOOTSTRAP_SEED, block])
            n_blocks = -(-ms.N_YEARS // block)
            starts = rng.randint(0, ms.N_YEARS, size=(draws, n_blocks))
            exp = ((starts[:, :, None] + np.arange(block)[None, None, :]) % ms.N_YEARS)
            exp = exp.reshape(draws, n_blocks * block)[:, :ms.N_YEARS].astype(np.intp)
            np.testing.assert_array_equal(got, exp)
        # Circular wraparound check on block=5 with many draws.
        big = ms.block_indices(ms.N_YEARS, 5, 200, ms.BOOTSTRAP_SEED)
        wrapped = any(
            big[d, j] == ms.N_YEARS - 1 and big[d, j + 1] == 0
            for d in range(200)
            for j in range(ms.N_YEARS - 1)
        )
        self.assertTrue(wrapped)

        # Synchronous identical models yield exact zero deltas and zero-width CIs.
        rng = np.random.RandomState(31)
        truth = rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        same = truth + 0.3 * rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        names = set(ms.VARIANTS) | {"raw", "monthly_ocean"}
        ens = {name: same.copy() for name in names}
        prows = ms.paired_rows(ens, truth, draws=30, chunk=11)
        self.assertEqual(len(prows), 30 * 13 * 3)
        for row in prows:
            for col_idx in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
                self.assertAlmostEqual(row[col_idx], 0.0, places=12)

        # Compare ALL CI explicitly to percentile of mean-of-12-seasonal-diffs.
        ens_diff = {name: same.copy() for name in names}
        ens_diff["joint"] = truth + 0.1 * rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        prows2 = ms.paired_rows(ens_diff, truth, draws=60, chunk=17)
        target = [
            r for r in prows2 if r[0] == "joint" and r[1] == "ocean" and r[2] == "ALL" and r[3] == 3
        ][0]
        idx3 = ms.block_indices(ms.N_YEARS, 3, 60, ms.BOOTSTRAP_SEED)
        ra, rma = ms.boot_metrics(ens_diff["joint"], truth, idx3, chunk=17)
        rb, rmb = ms.boot_metrics(ens_diff["ocean"], truth, idx3, chunk=17)
        lo_m, hi_m = np.percentile((rma - rmb).mean(axis=1), [2.5, 97.5])
        lo_r, hi_r = np.percentile((ra - rb).mean(axis=1), [2.5, 97.5])
        self.assertAlmostEqual(target[5], float(lo_m), places=12)
        self.assertAlmostEqual(target[6], float(hi_m), places=12)
        self.assertAlmostEqual(target[8], float(lo_r), places=12)
        self.assertAlmostEqual(target[9], float(hi_r), places=12)

        # Constant forecast in season 0 -> blank delta_r/r_low/r_high in JFM and ALL.
        ens_const = {name: same.copy() for name in names}
        ens_const["ocean"] = same.copy()
        ens_const["ocean"][0, :] = 0.0
        prows3 = ms.paired_rows(ens_const, truth, draws=30, chunk=15)
        for s_name in ("JFM", "ALL"):
            r3 = [
                r for r in prows3
                if r[0] == "joint" and r[1] == "ocean" and r[2] == s_name and r[3] == 3
            ][0]
            self.assertTrue(all(np.isnan(r3[c]) for c in (7, 8, 9)))
            self.assertTrue(np.isfinite(r3[4]))

        # Non-constant full sample [0..0, 1] where bootstrap draws drop the 1 -> NaN draw -> blank.
        ens_spike = {name: same.copy() for name in names}
        ens_spike["ocean"] = same.copy()
        ens_spike["ocean"][2, :] = 0.0
        ens_spike["ocean"][2, -1] = 1.0
        self.assertTrue(np.isfinite(ms.metrics(ens_spike["ocean"][2], truth[2])["r"]))
        prows4 = ms.paired_rows(ens_spike, truth, draws=50, chunk=25)
        mam_row = [
            r for r in prows4
            if r[0] == "joint" and r[1] == "ocean" and r[2] == "MAM" and r[3] == 3
        ][0]
        self.assertTrue(all(np.isnan(mam_row[c]) for c in (7, 8, 9)))
        all_row = [
            r for r in prows4
            if r[0] == "joint" and r[1] == "ocean" and r[2] == "ALL" and r[3] == 3
        ][0]
        self.assertTrue(all(np.isnan(all_row[c]) for c in (7, 8, 9)))

        with self.assertRaises(ValueError):
            ms.boot_metrics(ens_diff["joint"], truth, idx3, chunk=0)

    def test_stability_grouping(self) -> None:
        rng = np.random.RandomState(41)
        truth = rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        alpha = np.array([-0.3, 0.0, 0.3], dtype=np.float64)
        beta = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        grid = (
            truth[:, :, None, None]
            + alpha[None, None, :, None]
            + beta[None, None, None, :]
        )
        preds_primary = {v: grid.copy() for v in ms.VARIANTS}
        raw_o = truth[:, :, None] + alpha[None, None, :]
        ref_o = truth[:, :, None] + (2.0 * alpha[None, None, :])
        srows = ms.stability_rows(truth, raw_o, ref_o, preds_primary)
        self.assertEqual(len(srows), 762)

        def find_row(var: str, gtype: str, gid: str, season: str) -> List[Any]:
            hits = [
                r for r in srows
                if r[0] == var and r[2] == gtype and r[3] == gid and r[7] == season
            ]
            self.assertEqual(len(hits), 1)
            return hits[0]

        s42 = find_row("joint", "ocean_seed", "S42", "ALL")
        self.assertAlmostEqual(s42[9], 0.3, places=12)
        self.assertEqual(s42[5], "mean")
        self.assertEqual(s42[6], 3)

        a101 = find_row("joint", "adapter_seed", "A101", "DJF")
        self.assertAlmostEqual(a101[9], 0.5, places=12)
        self.assertEqual(a101[4], "mean")
        self.assertEqual(a101[6], 3)

        m42_101 = find_row("joint", "member", "S42-A101", "ALL")
        self.assertAlmostEqual(m42_101[9], 0.8, places=12)
        self.assertEqual(m42_101[6], 1)

        for base in ("raw", "monthly_ocean"):
            b_rows = [r for r in srows if r[0] == base]
            self.assertEqual(len(b_rows), 6)
            self.assertTrue(all(r[2] == "member" and r[5] == "none" and r[6] == 1 for r in b_rows))
        self.assertAlmostEqual(find_row("raw", "member", "S42", "ALL")[9], 0.3, places=12)
        self.assertAlmostEqual(find_row("monthly_ocean", "member", "S42", "ALL")[9], 0.6, places=12)

    def test_loo_and_excl_2015_2016(self) -> None:
        rng = np.random.RandomState(53)
        truth = rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        pred_b = truth + 0.2 * rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        pred_a = pred_b.copy()
        # Inject large spikes in 2015 (idx 15) and 2016 (idx 16).
        pred_a[:, 15] += 5.0
        pred_a[:, 16] += 2.0

        names = set(ms.VARIANTS) | {"raw", "monthly_ocean"}
        ens = {name: pred_b.copy() for name in names}
        ens["joint"] = pred_a
        prows = ms.paired_rows(ens, truth, draws=20, chunk=20)

        for season, k in (("JFM", 0), ("DJF", 11), ("ALL", -1)):
            row = [
                r for r in prows
                if r[0] == "joint" and r[1] == "ocean" and r[2] == season and r[3] == 3
            ][0]
            loo_vals = []
            for drop in range(ms.N_YEARS):
                keep = [j for j in range(ms.N_YEARS) if j != drop]
                da = ms.metrics(pred_a[:, keep], truth[:, keep])["rmse"]
                db = ms.metrics(pred_b[:, keep], truth[:, keep])["rmse"]
                loo_vals.append(float((da - db).mean()) if k < 0 else float(da[k] - db[k]))
            keep_1516 = [j for j in range(ms.N_YEARS) if j not in (15, 16)]
            da16 = ms.metrics(pred_a[:, keep_1516], truth[:, keep_1516])["rmse"]
            db16 = ms.metrics(pred_b[:, keep_1516], truth[:, keep_1516])["rmse"]
            exp_1516 = float((da16 - db16).mean()) if k < 0 else float(da16[k] - db16[k])

            self.assertAlmostEqual(row[10], min(loo_vals), places=12)
            self.assertAlmostEqual(row[11], max(loo_vals), places=12)
            self.assertAlmostEqual(row[12], loo_vals[15], places=12)
            self.assertAlmostEqual(row[13], exp_1516, places=12)
            self.assertLessEqual(row[10], row[12])
            self.assertLessEqual(row[12], row[11])
            self.assertAlmostEqual(exp_1516, 0.0, places=12)

    def test_check_json_clean(self) -> None:
        ms.check_json_clean({"variants": list(ms.VARIANTS), "ok": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            ms.check_json_clean({"bad": "a/b"})
        with self.assertRaises(ValueError):
            ms.check_json_clean({"bad": "C:\\temp\\x"})
        with self.assertRaises(ValueError):
            ms.check_json_clean({"years": [float(i) for i in range(ms.N_YEARS)]})
        user = getpass.getuser()
        if user and len(user) >= 3:
            with self.assertRaises(ValueError):
                ms.check_json_clean({"msg": f"owned by {user} here"})
        home = os.path.expanduser("~")
        if home and home != "~" and len(home) >= 2:
            with self.assertRaises(ValueError):
                ms.check_json_clean({"home": home})


@unittest.skipUnless(HAS_NUMPY, "numpy is required")
class TestEndToEndAndRejections(unittest.TestCase):
    """Full 162-task + 36-reference synthetic fixture with backup-and-restore fault tests."""

    tmpdir: tempfile.TemporaryDirectory[str]
    root: Path
    repo_root: Path
    runs_root: Path
    ref_root: Path
    truth: np.ndarray
    code_hashes: Dict[str, str]
    ref_code_hashes: Dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="mm_score_test_")
        cls.root = Path(cls.tmpdir.name)
        cls.repo_root = cls.root / "repo"
        cls.runs_root = cls.root / "runs_mm"
        cls.ref_root = cls.root / "runs_ref"
        cls.runs_root.mkdir()
        cls.ref_root.mkdir()

        # Allowed top-level ignored dirs inside runs_root.
        (cls.runs_root / "smoke").mkdir()
        (cls.runs_root / "logs").mkdir()

        # Protected dirs and 7 dummy source files inside synthetic repo_root.
        for pdir in ms.PROTECTED_DIRS:
            (cls.repo_root / pdir).mkdir(parents=True, exist_ok=True)
        cls.code_hashes = {}
        for key, rel in ms.CODE_FILES.items():
            src = cls.repo_root / rel
            src.parent.mkdir(parents=True, exist_ok=True)
            data = f"# dummy source {key}\n".encode("utf-8")
            src.write_bytes(data)
            cls.code_hashes[key] = _sha256_bytes(data)

        rng = np.random.RandomState(2026)
        cls.truth = rng.normal(0.0, 1.0, size=(12, ms.N_YEARS))
        fields_sha = _sha256_bytes(b"fields-v1")
        phys_sha = _sha256_bytes(b"phys-v1")
        post_shas = {s: _sha256_bytes(f"post-{s}".encode("utf-8")) for s in ms.OCEAN_SEEDS}
        pcounts = {
            v: {"total": 200 + i * 10, "trainable": 100 + i * 10}
            for i, v in enumerate(ms.VARIANTS)
        }
        train_losses = {v: {str(st): 0.5 / st for st in ms.STEPS} for v in ms.VARIANTS}
        zero_checks = {
            v: {"max_z_abs_diff": 0.0, "max_pred_abs_diff": 1e-7}
            for v in ms.VARIANTS
        }
        optimizer = {
            "name": "AdamW",
            "lr": 0.005,
            "weight_decay": 0.01,
            "grad_clip_norm": 1.0,
            "micro_batch_size": 0,
            "full_batch_equivalent": True,
        }

        # Create all 162 multimodal task dirs with shuffled predictions.csv rows.
        for year, oseed, aseed, tid, tname in ms.expected_tasks():
            tdir = cls.runs_root / tname
            tdir.mkdir()
            y_idx = year - ms.FIRST_YEAR
            s_idx = ms.OCEAN_SEEDS.index(oseed)
            a_idx = ms.ADAPTER_SEEDS.index(aseed)

            adap_bytes = f"adapters-{tname}".encode("utf-8")
            (tdir / "adapters.pt").write_bytes(adap_bytes)
            adap_sha = _sha256_bytes(adap_bytes)

            pred_rows: List[List[Any]] = []
            for m in range(1, 13):
                t_val = float(cls.truth[m - 1, y_idx])
                raw_val = t_val + 0.1 * (s_idx - 1)
                pred_rows.append([year, m, oseed, aseed, "raw", 0, t_val, raw_val])
                for v_idx, var in enumerate(ms.VARIANTS):
                    for st in ms.STEPS:
                        p_val = (
                            t_val
                            + 0.01 * (v_idx + 1)
                            + 0.02 * (s_idx - 1)
                            + 0.03 * (a_idx - 1)
                            + 0.001 * st
                        )
                        pred_rows.append([year, m, oseed, aseed, var, st, t_val, p_val])
            perm = rng.permutation(len(pred_rows))
            shuffled = [pred_rows[int(i)] for i in perm]
            pred_bytes = _make_csv_bytes(ms.PRED_HEADER, shuffled)
            (tdir / "predictions.csv").write_bytes(pred_bytes)
            pred_sha = _sha256_bytes(pred_bytes)

            run_meta = {
                "schema_version": "mm-run-v1",
                "adapters_schema": "mm-adapters-v1",
                "status": "completed",
                "smoke": False,
                "task_id": tid,
                "task_name": tname,
                "year": year,
                "ocean_seed": oseed,
                "adapter_seed": aseed,
                "lead": ms.LEAD,
                "variants": list(ms.VARIANTS),
                "steps": list(ms.STEPS),
                "primary_step": ms.PRIMARY_STEP,
                "n_train": 12 * (year - 1985),
                "n_test": 12,
                "train_end_year": year - 2,
                "prediction_rows": ms.EXPECTED_PRED_ROWS,
                "param_counts": pcounts,
                "optimizer": optimizer,
                "seeds": {
                    "ocean_seed": oseed,
                    "adapter_seed": aseed,
                    "threads": 4,
                    "deterministic_algorithms": True,
                },
                "train_losses": train_losses,
                "zero_init_checks": zero_checks,
                "code_sha256": dict(cls.code_hashes),
                "fields_sha256": fields_sha,
                "physical_fields_sha256": phys_sha,
                "post_sha256": post_shas[oseed],
                "adapters_sha256": adap_sha,
                "predictions_sha256": pred_sha,
            }
            _write_json(tdir / "run.json", run_meta)

        # Create explicit 36 L07 reference dirs.
        cls.ref_code_hashes = {
            k: _sha256_bytes(f"ref-{k}".encode("utf-8"))
            for k in sorted(ms.REF_CODE_KEYS)
        }
        for month in range(1, 13):
            for s_idx, seed in enumerate(ms.OCEAN_SEEDS):
                rdir = cls.ref_root / ms.ref_name(month, seed)
                rdir.mkdir()
                ref_rows: List[List[Any]] = []
                for idx, yr in enumerate(ms.REF_YEARS):
                    t_val = 0.0 if idx < ms.REF_SLICE_START else float(
                        cls.truth[month - 1, idx - ms.REF_SLICE_START]
                    )
                    post_val = t_val + 0.05 * (s_idx - 1)
                    ref_rows.append([yr, t_val, post_val + 0.1, post_val, post_val - 0.1])
                (rdir / "predictions.csv").write_bytes(_make_csv_bytes(ms.REF_HEADER, ref_rows))
                (rdir / "post.pt").write_bytes(
                    f"ref-post-{month}-{seed}".encode("utf-8")
                )
                _write_json(
                    rdir / "run.json",
                    {
                        "schema_version": "grid_v1",
                        "status": "completed",
                        "smoke": False,
                        "task_id": ms.ref_task_id(month, seed),
                        "lead": 7,
                        "month": month,
                        "seed": seed,
                        "spatial": "fno",
                        "temporal": "transformer",
                        "months": 3,
                        "label_kind": "3mv",
                        "target_months": ms.ref_target_months(month),
                        "input_slice": ms.ref_input_slice(month),
                        "weights": {
                            "pre": "pre.pt",
                            "post": "post.pt",
                            "scratch": "scratch.pt",
                        },
                        "weights_saved_before_eval": True,
                        "code_sha256": dict(cls.ref_code_hashes),
                    },
                )

        # Poisoned L06 dir must never be traversed or read.
        poison = cls.ref_root / "L06-M01-S42"
        poison.mkdir()
        (poison / "failed.json").write_text("{not valid json", encoding="utf-8")
        (poison / "run.json").write_text("{not valid json", encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def _score_to(self, out_dir: Path, draws: int = 50, chunk: int = 17) -> Path:
        return ms.run_scoring(
            self.runs_root,
            self.ref_root,
            out_dir,
            draws=draws,
            chunk=chunk,
            repo_root=self.repo_root,
        )

    def _assert_rejected(self, mutate_and_restore: Callable[[Callable[[], None]], None]) -> None:
        out_dir = self.root / "rejected_out"
        if out_dir.exists():
            shutil.rmtree(out_dir)

        def run_once() -> None:
            with self.assertRaises((ValueError, FileNotFoundError, FileExistsError)):
                self._score_to(out_dir, draws=10, chunk=10)
            self.assertFalse(out_dir.exists())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())

        mutate_and_restore(run_once)

    def _with_run_json(
        self,
        tdir: Path,
        modifier: Callable[[Dict[str, Any]], None],
    ) -> None:
        rj = tdir / "run.json"
        orig = rj.read_bytes()
        try:
            data = json.loads(orig.decode("utf-8"))
            modifier(data)
            _write_json(rj, data)
            out_dir = self.root / "rejected_out"
            partial = out_dir.with_name(out_dir.name + ".partial")
            with self.assertRaises(ValueError):
                self._score_to(out_dir, draws=10, chunk=10)
            self.assertFalse(out_dir.exists())
            self.assertFalse(partial.exists())
        finally:
            rj.write_bytes(orig)

    def test_end_to_end_and_non_overwrite(self) -> None:
        out_dir = self.root / "out_ok"
        res = self._score_to(out_dir, draws=50, chunk=17)
        self.assertEqual(res, out_dir.resolve())
        self.assertEqual(
            sorted(p.name for p in out_dir.iterdir()),
            ["audit.json", "metrics.csv", "paired.csv", "stability.csv"],
        )

        m_hdr, m_rows = _read_csv(out_dir / "metrics.csv")
        self.assertEqual(m_hdr, ms.METRICS_HEADER)
        self.assertEqual(len(m_rows), 1001)

        p_hdr, p_rows = _read_csv(out_dir / "paired.csv")
        self.assertEqual(p_hdr, ms.PAIRED_HEADER)
        self.assertEqual(len(p_rows), 1170)
        seen_pairs: List[Tuple[str, str]] = []
        for r in p_rows:
            pair = (r[0], r[1])
            if not seen_pairs or seen_pairs[-1] != pair:
                seen_pairs.append(pair)
        self.assertEqual(seen_pairs, list(ms.PAIRED_PAIRS))

        s_hdr, s_rows = _read_csv(out_dir / "stability.csv")
        self.assertEqual(s_hdr, ms.STABILITY_HEADER)
        self.assertEqual(len(s_rows), 762)

        audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
        ms.check_json_clean(audit)
        self.assertEqual(audit["n_tasks"], 162)
        self.assertEqual(audit["n_reference_tasks"], 36)
        self.assertEqual(audit["schema_version"], "mm-run-v1")
        self.assertEqual(audit["adapters_schema"], "mm-adapters-v1")
        self.assertEqual(audit["code_sha256"], audit["code_sha256_on_disk"])
        self.assertEqual(audit["reference_code_sha256"], self.ref_code_hashes)
        for fname in ("metrics.csv", "paired.csv", "stability.csv"):
            self.assertEqual(audit["output_sha256"][fname], _sha256_file(out_dir / fname))
        self.assertEqual(audit["script_sha256"], _sha256_file(Path(ms.__file__).resolve()))

        # Non-overwrite refusal on existing out directory.
        with self.assertRaises(FileExistsError):
            self._score_to(out_dir, draws=10, chunk=10)

        # Non-overwrite refusal on stale .partial directory.
        out2 = self.root / "out_stale"
        partial = out2.with_name(out2.name + ".partial")
        partial.mkdir()
        with self.assertRaises(FileExistsError):
            self._score_to(out2, draws=10, chunk=10)
        partial.rmdir()

        # Protected directory refusal.
        with self.assertRaises(ValueError):
            self._score_to(self.repo_root / "results" / "blocked", draws=10, chunk=10)

        # CLI must not accept --draws or --allow-code-hash-drift.
        with self.assertRaises(SystemExit):
            ms.main([
                "--runs-root", str(self.runs_root),
                "--reference", str(self.ref_root),
                "--out", str(self.root / "cli_bad"),
                "--draws", "10",
            ])
        with self.assertRaises(SystemExit):
            ms.main([
                "--runs-root", str(self.runs_root),
                "--reference", str(self.ref_root),
                "--out", str(self.root / "cli_bad2"),
                "--allow-code-hash-drift",
            ])

        # CLI happy path forwards exact 3 flags and exits 0.
        cli_out = self.root / "cli_ok"
        with mock.patch.object(ms, "run_scoring", return_value=cli_out) as patched:
            rc = ms.main([
                "--runs-root", str(self.runs_root),
                "--reference", str(self.ref_root),
                "--out", str(cli_out),
            ])
        self.assertEqual(rc, 0)
        patched.assert_called_once_with(self.runs_root, self.ref_root, cli_out)

    def test_rejections_listing_and_files(self) -> None:
        first_dir = self.runs_root / "Y2000-S42-A101"

        # Missing task directory.
        moved = self.root / "moved_task"
        first_dir.rename(moved)
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            moved.rename(first_dir)

        # Extra top-level directory in runs_root.
        extra_dir = self.runs_root / "unexpected_dir"
        extra_dir.mkdir()
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            extra_dir.rmdir()

        # Extra file in task dir.
        extra_file = first_dir / "notes.txt"
        extra_file.write_text("x", encoding="utf-8")
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            extra_file.unlink()

        # failed.json in task dir.
        failed = first_dir / "failed.json"
        failed.write_text("{}", encoding="utf-8")
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            failed.unlink()

        # Tampered adapters.pt.
        adap = first_dir / "adapters.pt"
        orig_adap = adap.read_bytes()
        adap.write_bytes(orig_adap + b"!")
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            adap.write_bytes(orig_adap)

        # Tampered predictions.csv.
        pred = first_dir / "predictions.csv"
        orig_pred = pred.read_bytes()
        pred.write_bytes(orig_pred + b"\n")
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            pred.write_bytes(orig_pred)

        # Disk code drift.
        src = self.repo_root / ms.CODE_FILES["multimodal_train.py"]
        orig_src = src.read_bytes()
        src.write_bytes(orig_src + b"# drifted\n")
        try:
            self._assert_rejected(lambda fn: fn())
        finally:
            src.write_bytes(orig_src)

    def test_rejections_manifest_fields(self) -> None:
        t0 = self.runs_root / "Y2000-S42-A101"
        t1 = self.runs_root / "Y2000-S42-A102"
        bad_hex = "0" * 64

        mutations: List[Tuple[Path, Callable[[Dict[str, Any]], None]]] = [
            (t0, lambda d: d.__setitem__("schema_version", "mm-run-v2")),
            (t0, lambda d: d.__setitem__("adapters_schema", "mm-adapters-v2")),
            (t0, lambda d: d.__setitem__("status", "failed")),
            (t0, lambda d: d.__setitem__("smoke", True)),
            (t1, lambda d: d["code_sha256"].__setitem__("physical.py", bad_hex)),
            (t1, lambda d: d.__setitem__("fields_sha256", bad_hex)),
            (t1, lambda d: d.__setitem__("physical_fields_sha256", bad_hex)),
            (t1, lambda d: d.__setitem__("post_sha256", bad_hex)),
            (t0, lambda d: d.__setitem__("train_end_year", 1999)),
            (t0, lambda d: d.__setitem__("n_train", 192)),
            (t0, lambda d: d.__setitem__("n_test", 11)),
            (t0, lambda d: d.__setitem__("primary_step", 20)),
            (t1, lambda d: d["param_counts"]["joint"].__setitem__("trainable", 105)),
            (t1, lambda d: d["optimizer"].__setitem__("lr", 0.001)),
            (t0, lambda d: d["zero_init_checks"]["joint"].__setitem__("max_z_abs_diff", 1e-9)),
            (t0, lambda d: d["train_losses"]["joint"].__setitem__("60", -0.1)),
            (t0, lambda d: d["seeds"].__setitem__("deterministic_algorithms", False)),
            (t0, lambda d: d.__setitem__("smoke", 0)),
            (t0, lambda d: d.__setitem__("lead", True)),
        ]
        for tdir, mod in mutations:
            self._with_run_json(tdir, mod)

    def test_rejections_predictions_content_and_reference(self) -> None:
        tdir = self.runs_root / "Y2000-S42-A101"
        pred_path = tdir / "predictions.csv"
        rj_path = tdir / "run.json"
        orig_pred = pred_path.read_bytes()
        orig_rj = rj_path.read_bytes()

        def test_csv_rewrite(transform: Callable[[List[List[str]]], List[List[str]]]) -> None:
            try:
                hdr, body = _read_csv(pred_path)
                new_body = transform(body)
                new_bytes = _make_csv_bytes(hdr, new_body)
                pred_path.write_bytes(new_bytes)
                meta = json.loads(orig_rj.decode("utf-8"))
                meta["predictions_sha256"] = _sha256_bytes(new_bytes)
                _write_json(rj_path, meta)
                out_dir = self.root / "rejected_out"
                partial = out_dir.with_name(out_dir.name + ".partial")
                with self.assertRaises(ValueError):
                    self._score_to(out_dir, draws=10, chunk=10)
                self.assertFalse(out_dir.exists())
                self.assertFalse(partial.exists())
            finally:
                pred_path.write_bytes(orig_pred)
                rj_path.write_bytes(orig_rj)

        # Duplicate prediction key (replace row 1 with row 0).
        test_csv_rewrite(lambda body: [body[0]] + body[1:-1] + [body[0]])

        # Wrong row count (missing 1 row).
        test_csv_rewrite(lambda body: body[:-1])

        # Within-task truth mismatch (> TRUTH_TOL).
        def shift_one_truth(body: List[List[str]]) -> List[List[str]]:
            out = [list(r) for r in body]
            out[0][6] = repr(float(out[0][6]) + 1e-4)
            return out

        test_csv_rewrite(shift_one_truth)

        # NaN prediction.
        def inject_nan(body: List[List[str]]) -> List[List[str]]:
            out = [list(r) for r in body]
            out[0][7] = "nan"
            return out

        test_csv_rewrite(inject_nan)

        # Raw step 0 mismatch across adapter seeds (> RAW_TOL).
        def shift_raw(body: List[List[str]]) -> List[List[str]]:
            out = [list(r) for r in body]
            for row in out:
                if row[4] == "raw":
                    row[7] = repr(float(row[7]) + 1e-4)
                    break
            return out

        test_csv_rewrite(shift_raw)

        # Reference truth mismatch (> TRUTH_TOL).
        rdir = self.ref_root / "L07-M01-S42"
        rpred = rdir / "predictions.csv"
        orig_rpred = rpred.read_bytes()
        try:
            hdr, body = _read_csv(rpred)
            body[ms.REF_SLICE_START][1] = repr(float(body[ms.REF_SLICE_START][1]) + 1e-4)
            rpred.write_bytes(_make_csv_bytes(hdr, body))
            out_dir = self.root / "rejected_out"
            with self.assertRaises(ValueError):
                self._score_to(out_dir, draws=10, chunk=10)
            self.assertFalse(out_dir.exists())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())
        finally:
            rpred.write_bytes(orig_rpred)

        # Reference manifest checks on L07-M01-S42 and cross-run code hash drift on S43.
        rdir2 = self.ref_root / "L07-M01-S43"
        ref_mutations: List[Tuple[Path, Callable[[Dict[str, Any]], None]]] = [
            (rdir, lambda d: d.__setitem__("schema_version", "grid_v2")),
            (rdir, lambda d: d.__setitem__("smoke", True)),
            (rdir, lambda d: d.__setitem__("lead", 6)),
            (rdir, lambda d: d.__setitem__("month", 2)),
            (rdir, lambda d: d.__setitem__("seed", 43)),
            (rdir, lambda d: d.__setitem__("spatial", "cnn")),
            (rdir, lambda d: d.__setitem__("temporal", "gru")),
            (rdir, lambda d: d.__setitem__("months", 2)),
            (rdir, lambda d: d.__setitem__("months", True)),
            (rdir, lambda d: d.__setitem__("label_kind", "2mv")),
            (rdir, lambda d: d.__setitem__("target_months", [1, 2, 4])),
            (rdir, lambda d: d.__setitem__("target_months", [1, 2])),
            (rdir, lambda d: d.__setitem__("input_slice", [15, 18])),
            (rdir, lambda d: d.__setitem__("input_slice", [16, 20])),
            (rdir, lambda d: d.__setitem__("task_id", 217)),
            (rdir, lambda d: d.__setitem__("weights_saved_before_eval", False)),
            (rdir, lambda d: d.__setitem__("weights", {"post": "pre.pt"})),
            (rdir, lambda d: d.__setitem__("weights", {})),
            (rdir, lambda d: d["code_sha256"].pop("factorial.py")),
            (rdir, lambda d: d["code_sha256"].__setitem__("extra.py", "0" * 64)),
            (rdir, lambda d: d["code_sha256"].__setitem__("factorial.py", "NOTHEX")),
            (rdir2, lambda d: d["code_sha256"].__setitem__("factorial.py", "a" * 64)),
        ]
        for ref_dir, mod in ref_mutations:
            self._with_run_json(ref_dir, mod)

        # Reference post.pt rejections: missing, empty, symlink.
        post_path = rdir / "post.pt"
        orig_post = post_path.read_bytes()
        moved_post = self.root / "moved_ref_post.pt"
        post_path.rename(moved_post)
        try:
            out_dir = self.root / "rejected_out"
            with self.assertRaises(FileNotFoundError):
                self._score_to(out_dir, draws=10, chunk=10)
            self.assertFalse(out_dir.exists())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())
        finally:
            moved_post.rename(post_path)

        post_path.write_bytes(b"")
        try:
            out_dir = self.root / "rejected_out"
            with self.assertRaises(ValueError):
                self._score_to(out_dir, draws=10, chunk=10)
            self.assertFalse(out_dir.exists())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())
        finally:
            post_path.write_bytes(orig_post)

        link_target = self.root / "ref_post_target.pt"
        link_target.write_bytes(orig_post)
        post_path.unlink()
        try:
            try:
                os.symlink(str(link_target), str(post_path))
            except (OSError, NotImplementedError):
                pass
            else:
                out_dir = self.root / "rejected_out"
                with self.assertRaises(ValueError):
                    self._score_to(out_dir, draws=10, chunk=10)
                self.assertFalse(out_dir.exists())
                self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())
        finally:
            if post_path.is_symlink() or post_path.exists():
                post_path.unlink()
            post_path.write_bytes(orig_post)
            if link_target.exists():
                link_target.unlink()

        # Reference failed.json.
        ref_failed = rdir / "failed.json"
        ref_failed.write_text("{}", encoding="utf-8")
        try:
            out_dir = self.root / "rejected_out"
            with self.assertRaises(ValueError):
                self._score_to(out_dir, draws=10, chunk=10)
            self.assertFalse(out_dir.exists())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())
        finally:
            ref_failed.unlink()


if __name__ == "__main__":
    unittest.main()
