"""Unit tests for scripts/score_seasonal_residual.py (synthetic fixtures only).

Works with both unittest and pytest:
    python -B -m unittest tests/test_score_seasonal_residual.py -v
    python -B -m pytest tests/test_score_seasonal_residual.py -v
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if np is not None:
    from scripts import multimodal_score as ms
    from scripts import score_seasonal_residual as ssr


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_csv(path: Path, header: List[str], rows: List[List[Any]]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(
            [repr(float(v)) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        )
    data = buf.getvalue().encode("utf-8")
    path.write_bytes(data)
    return data


def _read_csv_dicts(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    return header, [dict(zip(header, r)) for r in rows[1:]]


def _hex(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _build_synthetic_fixture(root: Path) -> Dict[str, Any]:
    """Create valid synthetic residual (162), pooled (162), and reference (36) batches."""
    rng = np.random.RandomState(20260101)
    n_y = ms.N_YEARS
    n_o = len(ms.OCEAN_SEEDS)
    n_a = len(ms.ADAPTER_SEEDS)

    # Full truth covering 1984..2017 for reference; 2000..2017 slice shared across all batches.
    ref_truth_all = rng.normal(0.0, 0.9, size=(12, ms.REF_N_YEARS))
    truth = ref_truth_all[:, ms.REF_SLICE_START : ms.REF_SLICE_END].copy()

    # Reference ocean baseline (matches residual raw step 0, DISTINCT from pooled raw).
    ref_ocean_all = ref_truth_all[:, :, None] + rng.normal(
        0.0, 0.55, size=(12, ms.REF_N_YEARS, n_o)
    )
    ref_ocean = ref_ocean_all[:, ms.REF_SLICE_START : ms.REF_SLICE_END, :].copy()
    pooled_raw = truth[:, :, None] + rng.normal(0.0, 0.85, size=(12, n_y, n_o)) + 0.65

    res_preds: Dict[int, Dict[str, np.ndarray]] = {s: {} for s in ms.STEPS}
    pool_preds: Dict[int, Dict[str, np.ndarray]] = {s: {} for s in ms.STEPS}

    # Step 60 has realistic error and member spread; steps 20 & 120 have near-zero error.
    for v_idx, var in enumerate(ssr.RESIDUAL_VARIANTS):
        scale60 = 0.35 + 0.08 * v_idx
        res_preds[60][var] = truth[:, :, None, None] + rng.normal(
            0.04 * (v_idx - 2), scale60, size=(12, n_y, n_o, n_a)
        )
        res_preds[20][var] = truth[:, :, None, None] + rng.normal(
            0.0, 0.01, size=(12, n_y, n_o, n_a)
        )
        res_preds[120][var] = truth[:, :, None, None] + rng.normal(
            0.0, 0.015, size=(12, n_y, n_o, n_a)
        )

    for v_idx, var in enumerate(ms.VARIANTS):
        scale60 = 0.48 + 0.05 * (v_idx % 5)
        pool_preds[60][var] = truth[:, :, None, None] + rng.normal(
            0.02 * ((v_idx % 4) - 1), scale60, size=(12, n_y, n_o, n_a)
        )
        pool_preds[20][var] = truth[:, :, None, None] + rng.normal(
            0.0, 0.03, size=(12, n_y, n_o, n_a)
        )
        pool_preds[120][var] = truth[:, :, None, None] + rng.normal(
            0.0, 0.04, size=(12, n_y, n_o, n_a)
        )

    # Shared hashes across residual and pooled.
    fields_sha = _hex("fields-v1")
    phys_sha = _hex("physical-fields-v1")
    post_shas = {s: _hex(f"post-S{s}") for s in ms.OCEAN_SEEDS}
    res_code_sha = {k: _hex(f"res-{k}") for k in sorted(ssr.RESIDUAL_CODE_KEYS)}
    pool_code_sha = {k: _hex(f"pool-{k}") for k in sorted(ssr.POOLED_CODE_KEYS)}
    ref_code_sha = {k: _hex(f"ref-{k}") for k in sorted(ms.REF_CODE_KEYS)}
    res_pcounts = {
        v: {"total": ssr.TRAINABLE_PARAMS[v] + 100, "trainable": ssr.TRAINABLE_PARAMS[v]}
        for v in ssr.RESIDUAL_VARIANTS
    }
    res_opt = {
        "name": "AdamW",
        "lr": ms.OPT_LR,
        "weight_decay": ms.OPT_WEIGHT_DECAY,
        "grad_clip_norm": ms.OPT_GRAD_CLIP,
        "micro_batch_size": 0,
        "full_batch_equivalent": True,
    }
    res_losses = {v: {"20": 0.4, "60": 0.3, "120": 0.2} for v in ssr.RESIDUAL_VARIANTS}
    res_zchecks = {
        v: {"max_z_abs_diff": 0.0, "max_delta_abs_diff": 0.0, "max_pred_abs_diff": 0.0}
        for v in ssr.RESIDUAL_VARIANTS
    }
    res_frozen = {s: True for s in ssr.BACKBONE_FROZEN_STAGES}

    res_dir = root / "residual-v1"
    pool_dir = root / "mm-v1"
    ref_dir = root / "lead-v1"
    res_dir.mkdir()
    pool_dir.mkdir()
    ref_dir.mkdir()

    # 36 reference dirs.
    ref_pred_shas: Dict[int, Dict[str, str]] = {s: {} for s in ms.OCEAN_SEEDS}
    for month in range(1, 13):
        m_idx = month - 1
        for s_idx, seed in enumerate(ms.OCEAN_SEEDS):
            rname = ms.ref_name(month, seed)
            rdir = ref_dir / rname
            rdir.mkdir()
            (rdir / ms.REF_POST_FILENAME).write_bytes(b"post-weights")
            ref_rows = [
                [
                    y,
                    float(ref_truth_all[m_idx, y_i]),
                    float(ref_ocean_all[m_idx, y_i, s_idx] + 0.1),
                    float(ref_ocean_all[m_idx, y_i, s_idx]),
                    float(ref_ocean_all[m_idx, y_i, s_idx] + 0.2),
                ]
                for y_i, y in enumerate(ms.REF_YEARS)
            ]
            ref_pred_shas[seed][rname] = _sha256_bytes(
                _write_csv(rdir / "predictions.csv", ms.REF_HEADER, ref_rows)
            )
            rinfo = {
                "schema_version": ms.REF_SCHEMA_VERSION,
                "status": "completed",
                "smoke": False,
                "error": None,
                "synthetic": False,
                "task_id": ms.ref_task_id(month, seed),
                "lead": ms.LEAD,
                "month": month,
                "seed": seed,
                "spatial": ms.REF_SPATIAL,
                "temporal": ms.REF_TEMPORAL,
                "months": ms.REF_MONTHS,
                "label_kind": ms.REF_LABEL_KIND,
                "target_months": ms.ref_target_months(month),
                "input_slice": ms.ref_input_slice(month),
                "weights_saved_before_eval": True,
                "weights": {"post": ms.REF_POST_FILENAME},
                "code_sha256": dict(ref_code_sha),
            }
            (rdir / "run.json").write_text(json.dumps(rinfo), encoding="utf-8")

    # 162 residual + 162 pooled dirs.
    adap_bytes = b"synthetic-adapters-pt"
    adap_sha = _sha256_bytes(adap_bytes)
    for year, oseed, aseed, tid, tname in ms.expected_tasks():
        y_idx = year - ms.FIRST_YEAR
        s_idx = ms.OCEAN_SEEDS.index(oseed)
        a_idx = ms.ADAPTER_SEEDS.index(aseed)

        # Residual task.
        rtdir = res_dir / tname
        rtdir.mkdir()
        (rtdir / "adapters.pt").write_bytes(adap_bytes)
        r_rows: List[List[Any]] = []
        for month in range(1, 13):
            m_idx = month - 1
            tval = float(truth[m_idx, y_idx])
            r_rows.append(
                [year, month, oseed, aseed, "raw", 0, tval, float(ref_ocean[m_idx, y_idx, s_idx])]
            )
            for var in ssr.RESIDUAL_VARIANTS:
                for step in ms.STEPS:
                    r_rows.append(
                        [
                            year,
                            month,
                            oseed,
                            aseed,
                            var,
                            step,
                            tval,
                            float(res_preds[step][var][m_idx, y_idx, s_idx, a_idx]),
                        ]
                    )
        r_pred_sha = _sha256_bytes(_write_csv(rtdir / "predictions.csv", ms.PRED_HEADER, r_rows))
        r_manifest = {
            "schema_version": ssr.RESIDUAL_SCHEMA_VERSION,
            "adapters_schema": ssr.RESIDUAL_ADAPTERS_SCHEMA,
            "status": "completed",
            "smoke": False,
            "error": None,
            "synthetic": False,
            "task_id": tid,
            "task_name": tname,
            "year": year,
            "ocean_seed": oseed,
            "adapter_seed": aseed,
            "lead": ms.LEAD,
            "primary_step": ms.PRIMARY_STEP,
            "steps": list(ms.STEPS),
            "variants": list(ssr.RESIDUAL_VARIANTS),
            "n_train": 12 * (year - 1985),
            "n_test": 12,
            "train_end_year": year - 2,
            "prediction_rows": ssr.EXPECTED_RESIDUAL_PRED_ROWS,
            "param_counts": res_pcounts,
            "optimizer": dict(res_opt),
            "seeds": {
                "ocean_seed": oseed,
                "adapter_seed": aseed,
                "threads": 1,
                "deterministic_algorithms": True,
            },
            "train_losses": res_losses,
            "zero_init_checks": res_zchecks,
            "backbone_frozen_checks": dict(res_frozen),
            "reference_truth_max_abs_diff": 0.0,
            "code_sha256": dict(res_code_sha),
            "fields_sha256": fields_sha,
            "physical_fields_sha256": phys_sha,
            "post_sha256": post_shas[oseed],
            "reference_sha256": dict(ref_pred_shas[oseed]),
            "adapters_sha256": adap_sha,
            "predictions_sha256": r_pred_sha,
        }
        (rtdir / "run.json").write_text(json.dumps(r_manifest), encoding="utf-8")

        # Pooled task (25 variants, distinct pooled_raw).
        ptdir = pool_dir / tname
        ptdir.mkdir()
        (ptdir / "adapters.pt").write_bytes(adap_bytes)
        p_rows: List[List[Any]] = []
        for month in range(1, 13):
            m_idx = month - 1
            tval = float(truth[m_idx, y_idx])
            p_rows.append(
                [year, month, oseed, aseed, "raw", 0, tval, float(pooled_raw[m_idx, y_idx, s_idx])]
            )
            for var in ms.VARIANTS:
                for step in ms.STEPS:
                    p_rows.append(
                        [
                            year,
                            month,
                            oseed,
                            aseed,
                            var,
                            step,
                            tval,
                            float(pool_preds[step][var][m_idx, y_idx, s_idx, a_idx]),
                        ]
                    )
        p_pred_sha = _sha256_bytes(_write_csv(ptdir / "predictions.csv", ms.PRED_HEADER, p_rows))
        p_manifest = {
            "schema_version": ms.MM_SCHEMA_VERSION,
            "adapters_schema": ms.MM_ADAPTERS_SCHEMA,
            "status": "completed",
            "smoke": False,
            "error": None,
            "synthetic": False,
            "task_id": tid,
            "task_name": tname,
            "year": year,
            "ocean_seed": oseed,
            "adapter_seed": aseed,
            "lead": ms.LEAD,
            "primary_step": ms.PRIMARY_STEP,
            "steps": list(ms.STEPS),
            "variants": list(ms.VARIANTS),
            "n_train": 12 * (year - 1985),
            "n_test": 12,
            "train_end_year": year - 2,
            "prediction_rows": ms.EXPECTED_PRED_ROWS,
            "code_sha256": dict(pool_code_sha),
            "fields_sha256": fields_sha,
            "physical_fields_sha256": phys_sha,
            "post_sha256": post_shas[oseed],
            "adapters_sha256": adap_sha,
            "predictions_sha256": p_pred_sha,
        }
        (ptdir / "run.json").write_text(json.dumps(p_manifest), encoding="utf-8")

    return {
        "res_dir": res_dir,
        "pool_dir": pool_dir,
        "ref_dir": ref_dir,
        "truth": truth,
        "ref_ocean": ref_ocean,
        "pooled_raw": pooled_raw,
        "res_preds": res_preds,
        "pool_preds": pool_preds,
        "res_code_sha": res_code_sha,
        "pool_code_sha": pool_code_sha,
        "ref_pred_shas": ref_pred_shas,
        "fields_sha": fields_sha,
        "phys_sha": phys_sha,
        "post_shas": post_shas,
    }


def _independent_block_indices(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState([seed, block])
    n_blocks = (n + block - 1) // block
    starts = rng.randint(0, n, size=(draws, n_blocks))
    out = np.empty((draws, n), dtype=np.intp)
    for d in range(draws):
        seq: List[int] = []
        for s in starts[d]:
            for off in range(block):
                seq.append((int(s) + off) % n)
        out[d] = seq[:n]
    return out


def _independent_metrics(pred: np.ndarray, truth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    err = pred - truth
    rmse = np.sqrt((err * err).mean(axis=-1))
    pd = pred - pred.mean(axis=-1, keepdims=True)
    td = truth - truth.mean(axis=-1, keepdims=True)
    denom = np.sqrt((pd * pd).mean(axis=-1) * (td * td).mean(axis=-1))
    r = np.where(denom > 1e-12, (pd * td).mean(axis=-1) / denom, np.nan)
    return r, rmse


@unittest.skipIf(np is None, "numpy is required")
class TestScoreSeasonalResidual(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory
    _work: Path
    _fx: Dict[str, Any]
    _base_out: Path
    _draws = 200

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._work = Path(cls._tmpdir.name)
        cls._fx = _build_synthetic_fixture(cls._work)
        cls._base_out = cls._work / "baseline-out"
        ssr.run_scoring(
            cls._fx["res_dir"],
            cls._fx["pool_dir"],
            cls._fx["ref_dir"],
            cls._base_out,
            draws=cls._draws,
            seed=ms.BOOTSTRAP_SEED,
            chunk=64,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _fresh_out(self, name: str) -> Path:
        return self._work / f"out-{name}-{random.randint(100000, 999999)}"

    def _run(
        self,
        res_dir: Optional[Path] = None,
        pool_dir: Optional[Path] = None,
        ref_dir: Optional[Path] = None,
        out: Optional[Path] = None,
        draws: int = 20,
        repo_root: Optional[Path] = None,
    ) -> Path:
        return ssr.run_scoring(
            res_dir if res_dir is not None else self._fx["res_dir"],
            pool_dir if pool_dir is not None else self._fx["pool_dir"],
            ref_dir if ref_dir is not None else self._fx["ref_dir"],
            out if out is not None else self._fresh_out("tmp"),
            draws=draws,
            seed=ms.BOOTSTRAP_SEED,
            chunk=64,
            repo_root=repo_root if repo_root is not None else ssr.REPO_ROOT,
        )

    def _backup_and_run(
        self,
        files: List[Path],
        mutate: Callable[[], None],
        label: str,
        expect_error: bool = True,
    ) -> Optional[Path]:
        backups = {p: p.read_bytes() for p in files}
        try:
            mutate()
            out = self._fresh_out(label)
            if expect_error:
                with self.assertRaises(ValueError):
                    self._run(out=out)
                self.assertFalse(out.exists())
                self.assertFalse(out.with_name(out.name + ".partial").exists())
                return None
            return self._run(out=out, draws=self._draws)
        finally:
            for p, data in backups.items():
                p.write_bytes(data)

    def _update_manifest_pred_sha(self, task_dir: Path, pred_path: Path) -> None:
        rpath = task_dir / "run.json"
        info = json.loads(rpath.read_text(encoding="utf-8"))
        info["predictions_sha256"] = _sha256_file(pred_path)
        rpath.write_text(json.dumps(info), encoding="utf-8")

    # 1. End-to-end CLI, schema, trainable params, and audit cleanliness
    def test_cli_and_schema(self) -> None:
        entries = sorted(p.name for p in self._base_out.iterdir())
        self.assertEqual(entries, ["audit.json", "interaction.csv", "metrics.csv", "paired.csv"])
        self.assertFalse(self._base_out.with_name(self._base_out.name + ".partial").exists())

        m_hdr, m_rows = _read_csv_dicts(self._base_out / "metrics.csv")
        p_hdr, p_rows = _read_csv_dicts(self._base_out / "paired.csv")
        i_hdr, i_rows = _read_csv_dicts(self._base_out / "interaction.csv")
        self.assertEqual(m_hdr, ssr.METRICS_HEADER)
        self.assertEqual(p_hdr, ssr.PAIRED_HEADER)
        self.assertEqual(i_hdr, ssr.INTERACTION_HEADER)
        self.assertEqual(len(m_rows), 208)
        self.assertEqual(len(p_rows), 104)
        self.assertEqual(len(i_rows), 39)

        for r in m_rows:
            self.assertEqual(int(r["trainable"]), ssr.TRAINABLE_PARAMS[r["variant"]])
            self.assertEqual(int(r["n_years"]), 18)
            self.assertEqual(int(r["windows"]), 216 if r["season"] == "ALL" else 18)
            self.assertEqual(int(r["members"]), 3 if r["variant"] == "raw" else 9)

        # Fixture guarantees pooled raw != reference post, confirming pooled raw is not checked against ref.
        self.assertGreater(float(np.abs(self._fx["pooled_raw"] - self._fx["ref_ocean"]).max()), 1.0)

        audit = json.loads((self._base_out / "audit.json").read_text(encoding="utf-8"))
        ms.check_json_clean(audit)
        self.assertEqual(audit["residual_schema_version"], ssr.RESIDUAL_SCHEMA_VERSION)
        self.assertEqual(audit["residual_adapters_schema"], ssr.RESIDUAL_ADAPTERS_SCHEMA)
        self.assertEqual(audit["pooled_schema_version"], ms.MM_SCHEMA_VERSION)
        self.assertEqual(audit["pooled_adapters_schema"], ms.MM_ADAPTERS_SCHEMA)
        self.assertEqual(audit["residual_optimizer"]["name"], "AdamW")
        self.assertEqual(set(audit["residual_param_counts"].keys()), set(ssr.RESIDUAL_VARIANTS))
        self.assertEqual(
            audit["rows"], {"metrics.csv": 208, "paired.csv": 104, "interaction.csv": 39}
        )
        self.assertEqual(audit["n_tasks"], 162)
        self.assertEqual(audit["n_pooled_tasks"], 162)
        self.assertEqual(audit["n_reference_tasks"], 36)
        self.assertEqual(audit["bootstrap"]["block_years"], 3)
        self.assertEqual(audit["bootstrap"]["seed"], ms.BOOTSTRAP_SEED)
        self.assertTrue(audit["checks"]["reference_sha256_verified"])
        self.assertTrue(audit["checks"]["backbone_frozen_verified"])
        self.assertLessEqual(audit["checks"]["max_truth_pooled_vs_reference"], ms.TRUTH_TOL)
        self.assertEqual(audit["checks"]["zero_init_pred_tol"], ms.ZERO_INIT_PRED_TOL)
        self.assertGreaterEqual(audit["checks"]["max_residual_raw_vs_reference"], 0.0)
        self.assertLessEqual(audit["checks"]["max_residual_raw_vs_reference"], ms.RAW_TOL)

        # CLI argument forwarding + stdout + return code
        fake_out = self._fresh_out("cli")
        stdout_buf = io.StringIO()
        with mock.patch.object(ssr, "run_scoring", return_value=fake_out) as mocked:
            with mock.patch.object(sys, "stdout", stdout_buf):
                rc = ssr.main(
                    [
                        "--runs-root",
                        str(self._fx["res_dir"]),
                        "--pooled-runs",
                        str(self._fx["pool_dir"]),
                        "--reference",
                        str(self._fx["ref_dir"]),
                        "--out",
                        str(fake_out),
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertEqual(stdout_buf.getvalue().strip(), f"wrote 4 files to {fake_out.name}")
        mocked.assert_called_once_with(
            self._fx["res_dir"], self._fx["pool_dir"], self._fx["ref_dir"], fake_out
        )

    # 2. Order-of-operations: average members first, then seasonal metrics, then equal-weight ALL
    def test_aggregation_order(self) -> None:
        _, m_rows = _read_csv_dicts(self._base_out / "metrics.csv")
        by_key = {(r["variant"], int(r["step"]), r["season"]): r for r in m_rows}
        truth = self._fx["truth"]
        joint4 = self._fx["res_preds"][60]["joint"]
        ens = joint4.mean(axis=(2, 3))
        r_s, rmse_s = _independent_metrics(ens, truth)

        for k, season in enumerate(ms.SEASONS):
            row = by_key[("joint", 60, season)]
            self.assertAlmostEqual(float(row["rmse"]), float(rmse_s[k]), places=12)
            self.assertAlmostEqual(float(row["r"]), float(r_s[k]), places=12)

        all_row = by_key[("joint", 60, "ALL")]
        self.assertAlmostEqual(float(all_row["rmse"]), float(rmse_s.mean()), places=12)
        self.assertAlmostEqual(float(all_row["r"]), float(r_s.mean()), places=12)

        member_rmses = [
            float(_independent_metrics(joint4[:, :, s, a], truth)[1].mean())
            for s in range(3)
            for a in range(3)
        ]
        self.assertGreater(abs(float(all_row["rmse"]) - float(np.mean(member_rmses))), 0.01)
        flat_rmse = float(np.sqrt(((ens - truth) ** 2).mean()))
        self.assertGreater(abs(float(all_row["rmse"]) - flat_rmse), 1e-4)

    # 3. Steps 20 & 120 reported in metrics.csv only; paired & interaction strictly use step 60
    def test_step_20_120_not_used_in_paired_or_interaction(self) -> None:
        _, m_rows = _read_csv_dicts(self._base_out / "metrics.csv")
        _, p_rows = _read_csv_dicts(self._base_out / "paired.csv")
        _, i_rows = _read_csv_dicts(self._base_out / "interaction.csv")
        m_map = {(r["variant"], int(r["step"]), r["season"]): float(r["rmse"]) for r in m_rows}
        p_map = {(r["a"], r["b"], r["season"]): float(r["delta_rmse"]) for r in p_rows}
        i_map = {(r["a"], r["b"], r["season"]): float(r["delta_rmse"]) for r in i_rows}

        truth = self._fx["truth"]
        exp_res: Dict[Tuple[str, int], float] = {}
        for var in ("joint", "ocean"):
            for step in ms.STEPS:
                ens = self._fx["res_preds"][step][var].mean(axis=(2, 3))
                exp_val = float(_independent_metrics(ens, truth)[1].mean())
                exp_res[(var, step)] = exp_val
                self.assertAlmostEqual(m_map[(var, step, "ALL")], exp_val, places=12)

        exp_pool_60 = {
            var: float(
                _independent_metrics(self._fx["pool_preds"][60][var].mean(axis=(2, 3)), truth)[
                    1
                ].mean()
            )
            for var in ("joint", "ocean")
        }
        want_60 = exp_res[("joint", 60)] - exp_res[("ocean", 60)]
        want_20 = exp_res[("joint", 20)] - exp_res[("ocean", 20)]
        want_120 = exp_res[("joint", 120)] - exp_res[("ocean", 120)]
        self.assertAlmostEqual(p_map[("joint", "ocean", "ALL")], want_60, places=12)
        self.assertGreater(abs(p_map[("joint", "ocean", "ALL")] - want_20), 1e-3)
        self.assertGreater(abs(p_map[("joint", "ocean", "ALL")] - want_120), 1e-3)

        want_inter_60 = want_60 - (exp_pool_60["joint"] - exp_pool_60["ocean"])
        self.assertAlmostEqual(i_map[("joint", "ocean", "ALL")], want_inter_60, places=12)

        # Primary-step isolation: alter ONLY steps 20 & 120 in residual and pooled CSVs.
        files: List[Path] = []
        targets: List[Path] = []
        for _, _, _, _, tname in ms.expected_tasks():
            for root in (self._fx["res_dir"], self._fx["pool_dir"]):
                tdir = root / tname
                files.extend([tdir / "predictions.csv", tdir / "run.json"])
                targets.append(tdir)

        def mutate_non_primary() -> None:
            for tdir in targets:
                ppath = tdir / "predictions.csv"
                with ppath.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                for row in rows[1:]:
                    st = int(row[5])
                    if st == 20:
                        row[7] = row[6]
                    elif st == 120:
                        row[7] = repr(float(row[7]) + 5.0)
                _write_csv(ppath, rows[0], rows[1:])
                self._update_manifest_pred_sha(tdir, ppath)

        out = self._backup_and_run(files, mutate_non_primary, "iso-60", expect_error=False)
        assert out is not None
        self.assertEqual(
            (out / "paired.csv").read_bytes(), (self._base_out / "paired.csv").read_bytes()
        )
        self.assertEqual(
            (out / "interaction.csv").read_bytes(),
            (self._base_out / "interaction.csv").read_bytes(),
        )

        _, m_after = _read_csv_dicts(out / "metrics.csv")
        m_after_map = {
            (r["variant"], int(r["step"]), r["season"]): float(r["rmse"]) for r in m_after
        }
        self.assertAlmostEqual(m_after_map[("joint", 20, "ALL")], 0.0, delta=1e-12)
        self.assertGreater(m_after_map[("joint", 120, "ALL")], 4.0)
        self.assertEqual(m_after_map[("joint", 60, "ALL")], m_map[("joint", 60, "ALL")])
        self.assertEqual(m_after_map[("raw", 0, "ALL")], m_map[("raw", 0, "ALL")])

    # 4. Row-order invariance across residual and pooled predictions.csv
    def test_row_order_invariance(self) -> None:
        files: List[Path] = []
        targets: List[Path] = []
        for year, oseed, aseed, _, tname in ms.expected_tasks():
            for root in (self._fx["res_dir"], self._fx["pool_dir"]):
                tdir = root / tname
                files.extend([tdir / "predictions.csv", tdir / "run.json"])
                targets.append(tdir)

        def mutate() -> None:
            py_rng = random.Random(99)
            for tdir in targets:
                ppath = tdir / "predictions.csv"
                lines = ppath.read_text(encoding="utf-8").splitlines(keepends=True)
                header, body = lines[0], lines[1:]
                py_rng.shuffle(body)
                ppath.write_text(header + "".join(body), encoding="utf-8")
                self._update_manifest_pred_sha(tdir, ppath)

        out = self._backup_and_run(files, mutate, "shuffle", expect_error=False)
        assert out is not None
        for name in ("metrics.csv", "paired.csv", "interaction.csv"):
            self.assertEqual((out / name).read_bytes(), (self._base_out / name).read_bytes())

    # 5. Synchronous bootstrap & exact diff-in-diff recomputation (no CI subtraction)
    def test_synchronous_bootstrap_and_interaction(self) -> None:
        truth = self._fx["truth"]
        res_ens = {v: self._fx["res_preds"][60][v].mean(axis=(2, 3)) for v in ssr.RESIDUAL_VARIANTS}
        res_ens["raw"] = self._fx["ref_ocean"].mean(axis=2)
        pool_ens = {
            v: self._fx["pool_preds"][60][v].mean(axis=(2, 3)) for v in ("ocean", "joint", "both")
        }

        idx = _independent_block_indices(ms.N_YEARS, 3, self._draws, ms.BOOTSTRAP_SEED)
        pt_res = {k: _independent_metrics(v, truth) for k, v in res_ens.items()}
        pt_pool = {k: _independent_metrics(v, truth) for k, v in pool_ens.items()}

        def boot_rm(ens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = ens[:, idx]
            t = truth[:, idx]
            r, rm = _independent_metrics(p, t)
            return r.T, rm.T

        b_res = {k: boot_rm(v) for k, v in res_ens.items()}
        b_pool = {k: boot_rm(v) for k, v in pool_ens.items()}

        _, p_rows = _read_csv_dicts(self._base_out / "paired.csv")
        _, i_rows = _read_csv_dicts(self._base_out / "interaction.csv")
        p_map = {(r["a"], r["b"], r["season"]): r for r in p_rows}
        i_map = {(r["a"], r["b"], r["season"]): r for r in i_rows}

        for a, b in ssr.PAIRED_PAIRS:
            for k, season in enumerate(ms.SEASONS + ("ALL",)):
                row = p_map[(a, b, season)]
                if k < 12:
                    d_rm = float(pt_res[a][1][k] - pt_res[b][1][k])
                    d_rm_b = b_res[a][1][:, k] - b_res[b][1][:, k]
                    d_r = float(pt_res[a][0][k] - pt_res[b][0][k])
                    d_r_b = b_res[a][0][:, k] - b_res[b][0][:, k]
                else:
                    d_rm = float(pt_res[a][1].mean() - pt_res[b][1].mean())
                    d_rm_b = (b_res[a][1] - b_res[b][1]).mean(axis=1)
                    d_r = float(pt_res[a][0].mean() - pt_res[b][0].mean())
                    d_r_b = (b_res[a][0] - b_res[b][0]).mean(axis=1)
                ml, mh = np.percentile(d_rm_b, [2.5, 97.5])
                rl, rh = np.percentile(d_r_b, [2.5, 97.5])
                self.assertAlmostEqual(float(row["delta_rmse"]), d_rm, places=12)
                self.assertAlmostEqual(float(row["rmse_low"]), float(ml), places=12)
                self.assertAlmostEqual(float(row["rmse_high"]), float(mh), places=12)
                self.assertAlmostEqual(float(row["delta_r"]), d_r, places=12)
                self.assertAlmostEqual(float(row["r_low"]), float(rl), places=12)
                self.assertAlmostEqual(float(row["r_high"]), float(rh), places=12)

        naive_diff_found = False
        for a, b in ssr.INTERACTION_PAIRS:
            for k, season in enumerate(ms.SEASONS + ("ALL",)):
                row = i_map[(a, b, season)]
                if k < 12:
                    rd = float(pt_res[a][1][k] - pt_res[b][1][k])
                    pd = float(pt_pool[a][1][k] - pt_pool[b][1][k])
                    rb = b_res[a][1][:, k] - b_res[b][1][:, k]
                    pb = b_pool[a][1][:, k] - b_pool[b][1][:, k]
                else:
                    rd = float(pt_res[a][1].mean() - pt_res[b][1].mean())
                    pd = float(pt_pool[a][1].mean() - pt_pool[b][1].mean())
                    rb = (b_res[a][1] - b_res[b][1]).mean(axis=1)
                    pb = (b_pool[a][1] - b_pool[b][1]).mean(axis=1)
                lo, hi = np.percentile(rb - pb, [2.5, 97.5])
                self.assertAlmostEqual(float(row["residual_delta_rmse"]), rd, places=12)
                self.assertAlmostEqual(float(row["pooled_delta_rmse"]), pd, places=12)
                self.assertAlmostEqual(float(row["delta_rmse"]), rd - pd, places=12)
                self.assertAlmostEqual(float(row["rmse_low"]), float(lo), places=12)
                self.assertAlmostEqual(float(row["rmse_high"]), float(hi), places=12)

                rlo, rhi = np.percentile(rb, [2.5, 97.5])
                plo, phi = np.percentile(pb, [2.5, 97.5])
                if (
                    abs(float(lo) - float(rlo - phi)) > 1e-4
                    and abs(float(lo) - float(rlo - plo)) > 1e-4
                ):
                    naive_diff_found = True
        self.assertTrue(naive_diff_found)

    # 6. Same-baseline interaction exact zero (while pooled raw still differs from reference)
    def test_same_baseline_interaction_exact_zero(self) -> None:
        files: List[Path] = []
        pool_tasks = []
        for year, oseed, aseed, _, tname in ms.expected_tasks():
            tdir = self._fx["pool_dir"] / tname
            files.extend([tdir / "predictions.csv", tdir / "run.json"])
            pool_tasks.append((year, oseed, aseed, tdir))

        def mutate() -> None:
            for year, oseed, aseed, tdir in pool_tasks:
                y_idx = year - ms.FIRST_YEAR
                s_idx = ms.OCEAN_SEEDS.index(oseed)
                a_idx = ms.ADAPTER_SEEDS.index(aseed)
                ppath = tdir / "predictions.csv"
                with ppath.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                for row in rows[1:]:
                    if row[4] in ssr.RESIDUAL_VARIANTS and int(row[5]) == 60:
                        m_idx = int(row[1]) - 1
                        row[7] = repr(
                            float(self._fx["res_preds"][60][row[4]][m_idx, y_idx, s_idx, a_idx])
                        )
                _write_csv(ppath, rows[0], rows[1:])
                self._update_manifest_pred_sha(tdir, ppath)

        out = self._backup_and_run(files, mutate, "same-base", expect_error=False)
        assert out is not None
        _, p_rows = _read_csv_dicts(out / "paired.csv")
        _, i_rows = _read_csv_dicts(out / "interaction.csv")
        p_map = {(r["a"], r["b"], r["season"]): r for r in p_rows}
        self.assertEqual(len(i_rows), 39)
        for row in i_rows:
            self.assertAlmostEqual(
                float(row["residual_delta_rmse"]), float(row["pooled_delta_rmse"]), delta=1e-12
            )
            self.assertAlmostEqual(float(row["delta_rmse"]), 0.0, delta=1e-12)
            self.assertAlmostEqual(float(row["rmse_low"]), 0.0, delta=1e-12)
            self.assertAlmostEqual(float(row["rmse_high"]), 0.0, delta=1e-12)
            prow = p_map[(row["a"], row["b"], row["season"])]
            self.assertNotAlmostEqual(
                float(prow["rmse_low"]) - float(prow["rmse_high"]), 0.0, places=6
            )

    # 7. Undefined r (constant forecast) emits blank r fields while RMSE & interaction stay finite
    def test_undefined_r_constant_forecast(self) -> None:
        files: List[Path] = []
        res_tasks: List[Path] = []
        for _, _, _, _, tname in ms.expected_tasks():
            tdir = self._fx["res_dir"] / tname
            files.extend([tdir / "predictions.csv", tdir / "run.json"])
            res_tasks.append(tdir)

        def mutate() -> None:
            for tdir in res_tasks:
                ppath = tdir / "predictions.csv"
                with ppath.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                for row in rows[1:]:
                    if row[4] == "shift" and int(row[5]) == 60:
                        row[7] = "0.25"
                _write_csv(ppath, rows[0], rows[1:])
                self._update_manifest_pred_sha(tdir, ppath)

        out = self._backup_and_run(files, mutate, "const-r", expect_error=False)
        assert out is not None
        _, m_rows = _read_csv_dicts(out / "metrics.csv")
        _, p_rows = _read_csv_dicts(out / "paired.csv")
        _, i_rows = _read_csv_dicts(out / "interaction.csv")
        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))

        shift_rows = [r for r in m_rows if r["variant"] == "shift" and int(r["step"]) == 60]
        self.assertEqual(len(shift_rows), 13)
        for r in shift_rows:
            self.assertEqual(r["r"], "")
            self.assertTrue(np.isfinite(float(r["rmse"])))
        pair_shift = [r for r in p_rows if (r["a"], r["b"]) == ("joint", "shift")]
        self.assertEqual(len(pair_shift), 13)
        for r in pair_shift:
            self.assertEqual((r["delta_r"], r["r_low"], r["r_high"]), ("", "", ""))
            self.assertTrue(np.isfinite(float(r["delta_rmse"])))
        for r in i_rows:
            self.assertTrue(np.isfinite(float(r["delta_rmse"])))
        self.assertEqual(audit["checks"]["undefined_r_metrics"], 13)
        self.assertEqual(audit["checks"]["undefined_r_paired"], 13)

    # 8. Tampering & failure rejection tests
    def test_missing_and_extra_dirs_rejected(self) -> None:
        tname = "Y2000-S42-A101"
        for key in ("res_dir", "pool_dir"):
            root = self._fx[key]
            src = root / tname
            parked = self._work / f"parked-{key}"
            src.rename(parked)
            try:
                with self.assertRaises(ValueError):
                    self._run()
            finally:
                parked.rename(src)

            extra = root / "UNEXPECTED-DIR"
            extra.mkdir()
            try:
                with self.assertRaises(ValueError):
                    self._run()
            finally:
                extra.rmdir()

    def test_manifest_tampering_rejected(self) -> None:
        tdir = self._fx["res_dir"] / "Y2000-S42-A101"
        rpath = tdir / "run.json"
        orig = json.loads(rpath.read_text(encoding="utf-8"))

        # failed.json present
        failed = tdir / "failed.json"
        failed.write_text('{"error":"boom"}', encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                self._run()
        finally:
            failed.unlink()

        res_code_drift = dict(orig["code_sha256"])
        res_code_drift["seasonal_residual.py"] = _hex("drift")
        res_code_missing = {
            k: v for k, v in orig["code_sha256"].items() if k != "seasonal_residual.py"
        }
        res_code_extra = dict(orig["code_sha256"])
        res_code_extra["extra.py"] = _hex("extra")

        ref_sha_tampered = dict(orig["reference_sha256"])
        ref_sha_tampered[ms.ref_name(1, 42)] = _hex("bad-ref-m01")

        zcheck_bad_delta = {v: dict(e) for v, e in orig["zero_init_checks"].items()}
        zcheck_bad_delta["ocean"]["max_delta_abs_diff"] = 1e-4
        zcheck_bad_z = {v: dict(e) for v, e in orig["zero_init_checks"].items()}
        zcheck_bad_z["ocean"]["max_z_abs_diff"] = 1e-9

        frozen_bad = dict(orig["backbone_frozen_checks"])
        frozen_bad["post_replay"] = False

        opt_bad_lr = dict(orig["optimizer"])
        opt_bad_lr["lr"] = 0.01
        opt_bad_fb = dict(orig["optimizer"])
        opt_bad_fb["full_batch_equivalent"] = False
        opt_drift = dict(orig["optimizer"])
        opt_drift["micro_batch_size"] = 16

        seeds_bad = dict(orig["seeds"])
        seeds_bad["deterministic_algorithms"] = False

        losses_neg = {v: dict(m) for v, m in orig["train_losses"].items()}
        losses_neg["ocean"]["60"] = -0.1
        losses_miss = {v: dict(m) for v, m in orig["train_losses"].items()}
        del losses_miss["ocean"]["120"]

        bad_updates = [
            {"schema_version": "wrong-schema"},
            {"adapters_schema": "wrong-adapters"},
            {"status": "failed"},
            {"smoke": True},
            {"error": "boom"},
            {"synthetic": True},
            {"task_id": 99},
            {"year": 2001},
            {"n_train": 100},
            {"lead": 6},
            {"predictions_sha256": _hex("wrong-pred")},
            {"adapters_sha256": _hex("wrong-adap")},
            {"code_sha256": res_code_drift},
            {"code_sha256": res_code_missing},
            {"code_sha256": res_code_extra},
            {"fields_sha256": _hex("wrong-fields")},
            {"physical_fields_sha256": _hex("wrong-phys")},
            {"post_sha256": _hex("wrong-post")},
            {"reference_sha256": ref_sha_tampered},
            {"reference_truth_max_abs_diff": 1e-4},
            {"zero_init_checks": zcheck_bad_delta},
            {"zero_init_checks": zcheck_bad_z},
            {"backbone_frozen_checks": frozen_bad},
            {"optimizer": opt_bad_lr},
            {"optimizer": opt_bad_fb},
            {"optimizer": opt_drift},
            {"seeds": seeds_bad},
            {"train_losses": losses_neg},
            {"train_losses": losses_miss},
            {
                "param_counts": {
                    v: {
                        "total": 1000,
                        "trainable": ssr.TRAINABLE_PARAMS[v] + (1 if v == "ocean" else 0),
                    }
                    for v in ssr.RESIDUAL_VARIANTS
                }
            },
        ]
        for patch in bad_updates:

            def mutate(p: Dict[str, Any] = patch) -> None:
                bad = dict(orig)
                bad.update(p)
                rpath.write_text(json.dumps(bad), encoding="utf-8")

            self._backup_and_run([rpath], mutate, "res-manifest")

        # Pooled schema, digest, and code drift checks
        ptdir = self._fx["pool_dir"] / "Y2000-S42-A101"
        prpath = ptdir / "run.json"
        porig = json.loads(prpath.read_text(encoding="utf-8"))
        pool_code_drift = dict(porig["code_sha256"])
        pool_code_drift["multimodal_train.py"] = _hex("pool-drift")
        for patch in (
            {"schema_version": "wrong-mm-schema"},
            {"adapters_schema": "wrong-mm-adapters"},
            {"predictions_sha256": _hex("wrong-pool-pred")},
            {"adapters_sha256": _hex("wrong-pool-adap")},
            {"code_sha256": pool_code_drift},
        ):

            def mutate_p(p: Dict[str, Any] = patch) -> None:
                bad = dict(porig)
                bad.update(p)
                prpath.write_text(json.dumps(bad), encoding="utf-8")

            self._backup_and_run([prpath], mutate_p, "pool-manifest")

        # Cross-batch hash mismatches (consistent within pooled batch, differs from residual).
        all_pool_runs = [
            self._fx["pool_dir"] / tname / "run.json" for _, _, _, _, tname in ms.expected_tasks()
        ]
        for key, val in (
            ("fields_sha256", _hex("other-fields")),
            ("physical_fields_sha256", _hex("other-phys")),
        ):

            def mutate_all(k: str = key, v: str = val) -> None:
                for p in all_pool_runs:
                    info = json.loads(p.read_text(encoding="utf-8"))
                    info[k] = v
                    p.write_text(json.dumps(info), encoding="utf-8")

            self._backup_and_run(all_pool_runs, mutate_all, f"xbatch-{key}")

        s42_pool_runs = [
            self._fx["pool_dir"] / tname / "run.json"
            for _, oseed, _, _, tname in ms.expected_tasks()
            if oseed == 42
        ]

        def mutate_s42_post() -> None:
            for p in s42_pool_runs:
                info = json.loads(p.read_text(encoding="utf-8"))
                info["post_sha256"] = _hex("other-post-s42")
                p.write_text(json.dumps(info), encoding="utf-8")

        self._backup_and_run(s42_pool_runs, mutate_s42_post, "xbatch-post-s42")

    def test_predictions_and_reference_tampering_rejected(self) -> None:
        tdir = self._fx["res_dir"] / "Y2000-S42-A101"
        ppath = tdir / "predictions.csv"
        rpath = tdir / "run.json"

        def read_rows(p: Path) -> Tuple[List[str], List[List[str]]]:
            with p.open("r", encoding="utf-8", newline="") as fh:
                all_r = list(csv.reader(fh))
            return all_r[0], all_r[1:]

        # Duplicate row
        def mut_dup() -> None:
            hdr, body = read_rows(ppath)
            body[-1] = list(body[0])
            _write_csv(ppath, hdr, body)
            self._update_manifest_pred_sha(tdir, ppath)

        self._backup_and_run([ppath, rpath], mut_dup, "dup-row")

        # Missing row
        def mut_miss() -> None:
            hdr, body = read_rows(ppath)
            _write_csv(ppath, hdr, body[:-1])
            self._update_manifest_pred_sha(tdir, ppath)

        self._backup_and_run([ppath, rpath], mut_miss, "miss-row")

        # NaN and inf in pred, and NaN in truth
        for col, bad_val in ((7, "nan"), (7, "inf"), (6, "nan")):

            def mut_nonfinite(c: int = col, val: str = bad_val) -> None:
                hdr, body = read_rows(ppath)
                body[0][c] = val
                _write_csv(ppath, hdr, body)
                self._update_manifest_pred_sha(tdir, ppath)

            self._backup_and_run([ppath, rpath], mut_nonfinite, f"bad-{col}-{bad_val}")

        # Residual raw deviating from reference post by > 1e-6 (shift all 3 adapter seeds together
        # so the cross-source reference check itself is triggered rather than adapter spread).
        raw_tdirs = [self._fx["res_dir"] / f"Y2000-S42-A{a}" for a in ms.ADAPTER_SEEDS]
        raw_files = [p for d in raw_tdirs for p in (d / "predictions.csv", d / "run.json")]

        def mut_raw() -> None:
            for d in raw_tdirs:
                dp = d / "predictions.csv"
                hdr, body = read_rows(dp)
                for row in body:
                    if row[4] == "raw" and int(row[1]) == 1:
                        row[7] = repr(float(row[7]) + 1e-4)
                _write_csv(dp, hdr, body)
                self._update_manifest_pred_sha(d, dp)

        self._backup_and_run(raw_files, mut_raw, "raw-drift")

        # Truth mismatch residual vs pooled
        def mut_truth_res() -> None:
            hdr, body = read_rows(ppath)
            for row in body:
                if int(row[1]) == 1:
                    row[6] = repr(float(row[6]) + 1e-4)
            _write_csv(ppath, hdr, body)
            self._update_manifest_pred_sha(tdir, ppath)

        self._backup_and_run([ppath, rpath], mut_truth_res, "truth-res")

        # Truth mismatch in reference
        ref_ppath = self._fx["ref_dir"] / "L07-M01-S42" / "predictions.csv"

        def mut_truth_ref() -> None:
            hdr, body = read_rows(ref_ppath)
            for row in body:
                if int(row[0]) == 2000:
                    row[1] = repr(float(row[1]) + 1e-4)
                    break
            _write_csv(ref_ppath, hdr, body)

        self._backup_and_run([ref_ppath], mut_truth_ref, "truth-ref")

    def test_output_dir_safety_rejected(self) -> None:
        # Existing out dir
        with self.assertRaises(FileExistsError):
            self._run(out=self._base_out)

        # Stale .partial dir
        out = self._fresh_out("stale")
        partial = out.with_name(out.name + ".partial")
        partial.mkdir()
        try:
            with self.assertRaises(FileExistsError):
                self._run(out=out)
        finally:
            partial.rmdir()

        # Overlapping input dirs (existing roots raise FileExistsError; sub-paths raise ValueError).
        for bad_root in (self._fx["res_dir"], self._fx["pool_dir"], self._fx["ref_dir"]):
            with self.assertRaises((ValueError, FileExistsError)):
                self._run(out=bad_root)
            with self.assertRaises(ValueError):
                self._run(out=bad_root / "sub-out")

        # Inside synthetic repo_root / data
        fake_repo = self._work / "fake-repo"
        with self.assertRaises(ValueError):
            self._run(out=fake_repo / "data" / "scores", repo_root=fake_repo)


if __name__ == "__main__":
    unittest.main()
