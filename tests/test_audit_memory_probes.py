"""Synthetic unit tests for validation/audit_memory_probes.py."""

import ast
import csv
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Optional dependency 'numpy' is not installed")

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from validation import audit_memory_probes as amp  # noqa: E402

_PATHLIKE_RE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell_r_rmse_scalar(p: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
    rmse = math.sqrt(float(np.mean((p - t) ** 2)))
    pd = p - float(np.mean(p))
    td = t - float(np.mean(t))
    sp = math.sqrt(float(np.mean(pd * pd)))
    st = math.sqrt(float(np.mean(td * td)))
    r = float(np.mean(pd * td)) / (sp * st) if sp > 1e-12 else float("nan")
    return r, rmse


def _write_summaries_from_arrays(
    summaries_dir: Path,
    ens_dec: Dict[str, np.ndarray],
    ens_fc: Dict[str, np.ndarray],
    truth_dec: Dict[str, np.ndarray],
    truth_fc: Dict[str, np.ndarray],
) -> None:
    """Write synthetic cell/lead/band summary CSVs matching probe_memory schema."""
    summaries_dir.mkdir(parents=True, exist_ok=True)
    specs = (
        [("decode", rep, tgt, ri, ti) for ri, rep in enumerate(amp.DECODE_REPS) for ti, tgt in enumerate(amp.DECODE_TARGETS)]
        + [("forecast", feat, "nino34", fi, 0) for fi, feat in enumerate(amp.FORECAST_FEATS)]
    )
    fmt = lambda v: "" if math.isnan(v) else repr(float(v))  # noqa: E731
    cell_rows, lead_rows, band_rows = [], [], []
    for rname, period, stage, nev in amp.REGIMES:
        for task, feat, tgt, i0, i1 in specs:
            p_arr = ens_dec[rname][:, :, i0, i1] if task == "decode" else ens_fc[rname][:, :, i0]
            t_arr = truth_dec[period][:, :, i1] if task == "decode" else truth_fc[period]
            r_mat = np.empty((22, 12), dtype=np.float64)
            m_mat = np.empty((22, 12), dtype=np.float64)
            for li, lead in enumerate(amp.LEADS):
                for mi, month in enumerate(amp.MONTHS):
                    rv, mv = _cell_r_rmse_scalar(p_arr[li, mi], t_arr[li, mi])
                    r_mat[li, mi], m_mat[li, mi] = rv, mv
                    cell_rows.append([period, stage, task, feat, tgt, lead, month, amp.SEASONS[mi], nev, fmt(rv), fmt(mv)])
                lead_rows.append([period, stage, task, feat, tgt, lead, 12, nev, fmt(float(np.mean(r_mat[li]))), fmt(float(np.mean(m_mat[li])))])
            for bname, bleads in amp.SUMMARY_BANDS:
                sl = [L - 2 for L in bleads]
                band_rows.append([period, stage, task, feat, tgt, bname, len(bleads), len(bleads) * 12, nev,
                                  fmt(float(np.mean(r_mat[sl, :]))), fmt(float(np.mean(m_mat[sl, :])))])

    base = ["period", "stage", "task", "feature_set", "target"]
    tables = {
        "cell_summary.csv": (base + ["lead", "month", "season", "n_eval_years", "r", "rmse"], cell_rows),
        "lead_summary.csv": (base + ["lead", "n_seasons", "n_eval_years", "r", "rmse"], lead_rows),
        "band_summary.csv": (base + ["lead_band", "n_leads", "n_cells", "n_eval_years", "r", "rmse"], band_rows),
    }
    for fname, (hdr, rows) in tables.items():
        with (summaries_dir / fname).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(hdr)
            w.writerows(rows)


def _build_synthetic_fixture(
    base_dir: Path,
    rng_seed: int = 1234,
    parts: int = 4,
    mutate_fn: Optional[Any] = None,
    write_summaries: bool = True,
) -> Dict[str, Any]:
    """Create a complete synthetic 4-shard probe dataset, summaries, and grid.npz."""
    rng = np.random.RandomState(rng_seed)
    truth_dec = {
        "soda_dev": rng.normal(0.0, 1.0, size=(22, 12, 4, 23)),
        "godas_eval": rng.normal(0.0, 1.0, size=(22, 12, 4, 34)),
    }
    truth_fc = {
        "soda_dev": rng.normal(0.0, 1.0, size=(22, 12, 23)),
        "godas_eval": rng.normal(0.0, 1.0, size=(22, 12, 34)),
    }
    pred_dec: Dict[str, np.ndarray] = {}
    pred_fc: Dict[str, np.ndarray] = {}
    for rname, period, _, nev in amp.REGIMES:
        td = truth_dec[period][:, :, None, None, :, :]
        tf = truth_fc[period][:, :, None, None, :]
        # Distinct per-seed noise so averaging 3 seeds before scoring differs from scoring each seed.
        pred_dec[rname] = 0.7 * td + rng.normal(0.0, 0.55, size=(22, 12, 3, 3, 4, nev))
        pred_fc[rname] = 0.65 * tf + rng.normal(0.0, 0.55, size=(22, 12, 3, 4, nev))

    # GODAS raw4 (feature index 0) is identical across godas_pre and godas_post stages.
    pred_fc["godas_post"][:, :, :, 0, :] = pred_fc["godas_pre"][:, :, :, 0, :].copy()

    # grid.npz: 23 leads (lead 1 intentionally distinct from leads 2..23).
    grid_truth = np.empty((23, 12, 34), dtype=np.float64)
    grid_truth[0] = 99.0 + rng.normal(0.0, 0.2, size=(12, 34))
    grid_truth[1:] = truth_fc["godas_eval"] + rng.normal(0.0, 1e-8, size=(22, 12, 34))
    grid_post = 0.6 * grid_truth + rng.normal(0.0, 0.5, size=(23, 12, 34))
    grid_pre = 0.5 * grid_truth + rng.normal(0.0, 0.6, size=(23, 12, 34))
    grid_years = np.asarray(amp.GODAS_YEARS, dtype=np.int64)

    if mutate_fn is not None:
        mutate_fn(truth_dec, truth_fc, pred_dec, pred_fc, grid_truth, grid_post)

    root_dir = base_dir / "probes"
    summaries_dir = base_dir / "summaries"
    grid_path = base_dir / "grid.npz"
    root_dir.mkdir(parents=True, exist_ok=True)

    run_code_sha = {
        "factorial.py": "1" * 64,
        "train_djf.py": "2" * 64,
        "train_grid.py": "3" * 64,
        "climate_indices.py": "4" * 64,
    }
    base_manifest = {
        "schema_version": amp.SCHEMA_VERSION,
        "months": list(amp.MONTHS),
        "seeds": list(amp.SEEDS),
        "ridge_alpha": amp.RIDGE_ALPHA,
        "const_std_tol": amp.CONST_STD_TOL,
        "decode_reps": list(amp.DECODE_REPS),
        "decode_targets": list(amp.DECODE_TARGETS),
        "forecast_feature_sets": list(amp.FORECAST_FEATS),
        "regimes": [{"name": r, "period": p, "stage": s, "n_eval_years": n} for r, p, s, n in amp.REGIMES],
        "script_sha256": "a" * 64,
        "horizon_data_sha256": "b" * 64,
        "factorial_sha256": "c" * 64,
        "run_code_sha256": run_code_sha,
    }

    for p_idx in range(parts):
        s_leads = [L for L in amp.LEADS if (L - 2) % parts == p_idx]
        li = [L - 2 for L in s_leads]
        npz_name = f"part_{p_idx:02d}_of_{parts:02d}.npz"
        json_name = f"part_{p_idx:02d}_of_{parts:02d}.json"
        npz_path = root_dir / npz_name
        payload: Dict[str, np.ndarray] = {
            "leads": np.asarray(s_leads, dtype=np.int64),
            "months": np.asarray(amp.MONTHS, dtype=np.int64),
            "seeds": np.asarray(amp.SEEDS, dtype=np.int64),
            "truth_soda_dev_decode": truth_dec["soda_dev"][li],
            "truth_soda_dev_forecast": truth_fc["soda_dev"][li],
            "truth_godas_eval_decode": truth_dec["godas_eval"][li],
            "truth_godas_eval_forecast": truth_fc["godas_eval"][li],
        }
        for rname, _, _, _ in amp.REGIMES:
            payload[f"pred_{rname}_decode"] = pred_dec[rname][li]
            payload[f"pred_{rname}_forecast"] = pred_fc[rname][li]
        np.savez(str(npz_path), **payload)
        manifest = dict(
            base_manifest,
            part=p_idx,
            parts=parts,
            leads=s_leads,
            npz_file=npz_name,
            npz_sha256=_sha256_file(npz_path),
        )
        (root_dir / json_name).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    np.savez(str(grid_path), truth=grid_truth, post=grid_post, pre=grid_pre, years=grid_years)

    ens_dec = {r: np.mean(pred_dec[r], axis=2, dtype=np.float64) for r, _, _, _ in amp.REGIMES}
    ens_fc = {r: np.mean(pred_fc[r], axis=2, dtype=np.float64) for r, _, _, _ in amp.REGIMES}
    if write_summaries:
        _write_summaries_from_arrays(summaries_dir, ens_dec, ens_fc, truth_dec, truth_fc)

    return {
        "root": root_dir,
        "summaries": summaries_dir,
        "grid": grid_path,
        "truth_dec": truth_dec,
        "truth_fc": truth_fc,
        "pred_dec": pred_dec,
        "pred_fc": pred_fc,
        "ens_dec": ens_dec,
        "ens_fc": ens_fc,
        "grid_truth": grid_truth,
        "grid_post": grid_post,
    }


def _read_csv_dicts(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    return header, [dict(zip(header, r)) for r in rows[1:]]


class TestAuditMemoryProbes(unittest.TestCase):
    """Comprehensive tests for independent memory-probe audit and bootstrap."""

    _tmp_ctx: Any = None
    _fx: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_ctx = tempfile.TemporaryDirectory()
        cls._fx = _build_synthetic_fixture(Path(cls._tmp_ctx.name) / "base", rng_seed=2026)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()

    def test_ast_strict_independence_no_repo_imports(self) -> None:
        src = (_REPO_ROOT / "validation" / "audit_memory_probes.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        allowed = {"argparse", "csv", "hashlib", "io", "json", "math", "os", "pathlib", "re", "shutil", "typing", "numpy"}
        forbidden = {"scripts", "models", "replication", "validation", "probe_memory", "score_grid", "season_bands"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, allowed, f"Unexpected import: {alias.name}")
                    self.assertNotIn(top, forbidden, f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                self.assertIn(mod, allowed, f"Unexpected from-import: {node.module}")
                self.assertNotIn(mod, forbidden, f"Forbidden from-import: {node.module}")
                for alias in node.names:
                    self.assertNotIn(alias.name, forbidden, f"Forbidden imported name: {alias.name}")

    def test_end_to_end_cli_outputs_and_safeguards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "probe-pairs"
            rc = amp.main([
                "--root", str(self._fx["root"]),
                "--summaries", str(self._fx["summaries"]),
                "--grid", str(self._fx["grid"]),
                "--out", str(out_dir),
                "--draws", "60",
                "--seed", "777",
                "--block-years", "3",
                "--chunk", "17",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_dir.is_dir())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())

            expected_files = {"decode_pairs.csv", "decode_h_lead_contrast.csv", "forecast_pairs.csv", "audit_summary.csv"}
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)

            for fname in expected_files:
                text = (out_dir / fname).read_text(encoding="utf-8")
                self.assertIsNone(_PATHLIKE_RE.search(text), f"Path-like string found in {fname}")

            h_dec, dec_rows = _read_csv_dicts(out_dir / "decode_pairs.csv")
            h_h, h_rows = _read_csv_dicts(out_dir / "decode_h_lead_contrast.csv")
            h_fc, fc_rows = _read_csv_dicts(out_dir / "forecast_pairs.csv")
            h_au, au_rows = _read_csv_dicts(out_dir / "audit_summary.csv")

            self.assertEqual(h_dec, amp.DECODE_PAIRS_HEADER)
            self.assertEqual(h_h, amp.DECODE_H_HEADER)
            self.assertEqual(h_fc, amp.FORECAST_PAIRS_HEADER)
            self.assertEqual(h_au, amp.AUDIT_HEADER)
            self.assertEqual(len(dec_rows), 240)
            self.assertEqual(len(h_rows), 18)
            self.assertEqual(len(fc_rows), 100)
            self.assertEqual(len(au_rows), 1)

            # Check sim_family isolation (metric/period/stage never mixed) and exact family sizes.
            for rows, expected_sizes in (
                (dec_rows, {("soda_dev", "pre"): 8, ("godas_eval", "pre"): 8, ("godas_eval", "post"): 8}),
                (h_rows, {("soda_dev", "pre"): 3, ("godas_eval", "pre"): 3, ("godas_eval", "post"): 3}),
                (fc_rows, {("soda_dev", "pre"): 3, ("godas_eval", "pre"): 3, ("godas_eval", "post"): 4}),
            ):
                fam_meta: Dict[str, set] = {}
                fam_counts: Dict[str, int] = {}
                for row in rows:
                    self.assertEqual(row["time_scale"], amp.TIME_SCALE)
                    self.assertEqual(row["exploratory"], "true")
                    self.assertEqual(int(row["sim_family_size"]), expected_sizes[(row["period"], row["stage"])])
                    fam = row["sim_family"]
                    fam_meta.setdefault(fam, set()).add((row["period"], row["stage"], row["metric"], row["unit"]))
                    fam_counts[fam] = fam_counts.get(fam, 0) + 1
                for fam, metas in fam_meta.items():
                    self.assertEqual(len(metas), 1, f"Mixed period/stage/metric in family {fam}")
                for row in rows:
                    self.assertEqual(fam_counts[row["sim_family"]], int(row["sim_family_size"]))

            # Check forecast evidence_note labeling on GODAS raw4 vs exploratory rows.
            shared_count, expl_count = 0, 0
            for row in fc_rows:
                if row["period"] == "godas_eval" and (row["a"] == "raw4" or row["b"] == "raw4"):
                    self.assertEqual(row["evidence_note"], amp.EVIDENCE_SHARED_RAW4)
                    shared_count += 1
                else:
                    self.assertEqual(row["evidence_note"], amp.EVIDENCE_EXPLORATORY)
                    expl_count += 1
            self.assertEqual(shared_count, 30)
            self.assertEqual(expl_count, 70)

            au = au_rows[0]
            self.assertEqual(int(au["n_shards"]), 4)
            self.assertEqual(int(au["n_cells_verified"]), 12672)
            self.assertEqual(int(au["n_leads_verified"]), 1056)
            self.assertEqual(int(au["n_bands_verified"]), 288)
            self.assertLessEqual(float(au["max_cell_r_err"]), 1e-12)
            self.assertLessEqual(float(au["max_grid_truth_err"]), 1e-6)
            self.assertLessEqual(float(au["max_godas_raw4_stage_err"]), 1e-12)
            self.assertEqual(au["time_scale"], amp.TIME_SCALE)
            self.assertEqual(au["scope_note"], amp.SCOPE_NOTE)

    def test_mathematical_exactness_against_bruteforce(self) -> None:
        draws, seed, block = 40, 202601, 3
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            amp.run_audit(self._fx["root"], self._fx["summaries"], self._fx["grid"], out_dir,
                          draws=draws, seed=seed, block_years=block, chunk=11)
            _, dec_rows = _read_csv_dicts(out_dir / "decode_pairs.csv")
            _, h_rows = _read_csv_dicts(out_dir / "decode_h_lead_contrast.csv")
            _, fc_rows = _read_csv_dicts(out_dir / "forecast_pairs.csv")

        def _brute_idx(n: int) -> np.ndarray:
            rng = np.random.RandomState([seed, block])
            nb = -(-n // block)
            starts = rng.randint(0, n, size=(draws, nb))
            return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(draws, -1)[:, :n]

        def _brute_band(pred_3seed: np.ndarray, truth: np.ndarray, bleads: Tuple[int, ...], idx: np.ndarray, is_already_avg: bool = False) -> Tuple[float, float, np.ndarray, np.ndarray]:
            ens = pred_3seed if is_already_avg else np.mean(pred_3seed, axis=2, dtype=np.float64)
            sl = [L - 2 for L in bleads]
            r_cells, m_cells = [], []
            for li in sl:
                for mi in range(12):
                    rv, mv = _cell_r_rmse_scalar(ens[li, mi], truth[li, mi])
                    r_cells.append(rv)
                    m_cells.append(mv)
            br = np.empty(draws, dtype=np.float64)
            bm = np.empty(draws, dtype=np.float64)
            for d in range(draws):
                sel = idx[d]
                rc_d, mc_d = [], []
                for li in sl:
                    for mi in range(12):
                        rv, mv = _cell_r_rmse_scalar(ens[li, mi, sel], truth[li, mi, sel])
                        rc_d.append(rv)
                        mc_d.append(mv)
                br[d] = float(np.mean(rc_d))
                bm[d] = float(np.mean(mc_d))
            return float(np.mean(r_cells)), float(np.mean(m_cells)), br, bm

        idx_sd = _brute_idx(23)
        idx_gd = _brute_idx(34)

        # Verify seed-average-first differs from average-of-seed-metrics on this fixture.
        p_raw = self._fx["pred_dec"]["soda_dev_pre"][0, 0, :, 2, 1, :]  # (3, 23)
        t_raw = self._fx["truth_dec"]["soda_dev"][0, 0, 1, :]
        r_ens, _ = _cell_r_rmse_scalar(np.mean(p_raw, axis=0), t_raw)
        r_avg_seeds = float(np.mean([_cell_r_rmse_scalar(p_raw[s], t_raw)[0] for s in range(3)]))
        self.assertGreater(abs(r_ens - r_avg_seeds), 1e-3)

        # Brute-force verify Part A2 (H 2-6 vs 19-23 synchronized year contrast) for soda_dev_pre.
        t_h = self._fx["truth_dec"]["soda_dev"][:, :, 1, :]
        b_t32_s = _brute_band(self._fx["pred_dec"]["soda_dev_pre"][:, :, :, 2, 1, :], t_h, tuple(range(2, 7)), idx_sd)
        b_t32_l = _brute_band(self._fx["pred_dec"]["soda_dev_pre"][:, :, :, 2, 1, :], t_h, tuple(range(19, 24)), idx_sd)
        b_s32_s = _brute_band(self._fx["pred_dec"]["soda_dev_pre"][:, :, :, 0, 1, :], t_h, tuple(range(2, 7)), idx_sd)
        b_s32_l = _brute_band(self._fx["pred_dec"]["soda_dev_pre"][:, :, :, 0, 1, :], t_h, tuple(range(19, 24)), idx_sd)
        b_s96_s = _brute_band(self._fx["pred_dec"]["soda_dev_pre"][:, :, :, 1, 1, :], t_h, tuple(range(2, 7)), idx_sd)
        b_s96_l = _brute_band(self._fx["pred_dec"]["soda_dev_pre"][:, :, :, 1, 1, :], t_h, tuple(range(19, 24)), idx_sd)

        for m_idx, metric in ((0, "r"), (1, "rmse")):
            bt_i = m_idx + 2
            cnames = ("temporal32_level", "temporal32_minus_spatial32_did", "temporal32_minus_spatial96_ref_did")
            vas = [b_t32_s[m_idx], b_t32_s[m_idx] - b_s32_s[m_idx], b_t32_s[m_idx] - b_s96_s[m_idx]]
            vbs = [b_t32_l[m_idx], b_t32_l[m_idx] - b_s32_l[m_idx], b_t32_l[m_idx] - b_s96_l[m_idx]]
            pts = [a - b for a, b in zip(vas, vbs)]
            bmat = np.column_stack([
                b_t32_s[bt_i] - b_t32_l[bt_i],
                (b_t32_s[bt_i] - b_s32_s[bt_i]) - (b_t32_l[bt_i] - b_s32_l[bt_i]),
                (b_t32_s[bt_i] - b_s96_s[bt_i]) - (b_t32_l[bt_i] - b_s96_l[bt_i]),
            ])
            sim_hw = float(np.percentile(np.max(np.abs(bmat - np.asarray(pts)[None, :]), axis=1), 95.0))
            sub = [r for r in h_rows if r["period"] == "soda_dev" and r["stage"] == "pre" and r["metric"] == metric]
            self.assertEqual(len(sub), 3)
            for j, row in enumerate(sub):
                lo, hi = np.percentile(bmat[:, j], [2.5, 97.5])
                self.assertEqual(row["contrast"], cnames[j])
                self.assertAlmostEqual(float(row["value_a"]), vas[j], places=12)
                self.assertAlmostEqual(float(row["value_b"]), vbs[j], places=12)
                self.assertAlmostEqual(float(row["delta"]), pts[j], places=12)
                self.assertAlmostEqual(float(row["ci_low"]), float(lo), places=12)
                self.assertAlmostEqual(float(row["ci_high"]), float(hi), places=12)
                self.assertAlmostEqual(float(row["sim_half_width"]), sim_hw, places=12)
                self.assertAlmostEqual(float(row["sim_low"]), float(row["delta"]) - sim_hw, places=12)
                self.assertAlmostEqual(float(row["sim_high"]), float(row["delta"]) + sim_hw, places=12)

        # Brute-force verify Part B godas_post raw4 - grid_post on band 13-23 (excludes lead 1!).
        t_g = self._fx["truth_fc"]["godas_eval"]
        b_r4 = _brute_band(self._fx["pred_fc"]["godas_post"][:, :, :, 0, :], t_g, tuple(range(13, 24)), idx_gd)
        b_gp = _brute_band(self._fx["grid_post"][1:], t_g, tuple(range(13, 24)), idx_gd, is_already_avg=True)
        for m_idx, metric in ((0, "r"), (1, "rmse")):
            row = next(r for r in fc_rows if r["period"] == "godas_eval" and r["stage"] == "post"
                       and r["lead_band"] == "13-23" and r["a"] == "raw4" and r["b"] == "grid_post" and r["metric"] == metric)
            bd = b_r4[m_idx + 2] - b_gp[m_idx + 2]
            lo, hi = np.percentile(bd, [2.5, 97.5])
            self.assertAlmostEqual(float(row["value_a"]), b_r4[m_idx], places=12)
            self.assertAlmostEqual(float(row["value_b"]), b_gp[m_idx], places=12)
            self.assertAlmostEqual(float(row["delta"]), b_r4[m_idx] - b_gp[m_idx], places=12)
            self.assertAlmostEqual(float(row["ci_low"]), float(lo), places=12)
            self.assertAlmostEqual(float(row["ci_high"]), float(hi), places=12)
            self.assertAlmostEqual(float(row["sim_low"]), float(row["delta"]) - float(row["sim_half_width"]), places=12)
            self.assertAlmostEqual(float(row["sim_high"]), float(row["delta"]) + float(row["sim_half_width"]), places=12)

        # Verify simultaneous symmetry identity across ALL rows of decode_pairs.
        for row in dec_rows:
            d, hw = float(row["delta"]), float(row["sim_half_width"])
            self.assertAlmostEqual(float(row["sim_low"]), d - hw, places=12)
            self.assertAlmostEqual(float(row["sim_high"]), d + hw, places=12)

    def test_chunk_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_a, out_b = Path(td) / "out_c7", Path(td) / "out_c50"
            amp.run_audit(self._fx["root"], self._fx["summaries"], self._fx["grid"], out_a, draws=60, seed=999, chunk=7)
            amp.run_audit(self._fx["root"], self._fx["summaries"], self._fx["grid"], out_b, draws=60, seed=999, chunk=50)
            for fname in ("decode_pairs.csv", "decode_h_lead_contrast.csv", "forecast_pairs.csv", "audit_summary.csv"):
                ha, ra = _read_csv_dicts(out_a / fname)
                hb, rb = _read_csv_dicts(out_b / fname)
                self.assertEqual(ha, hb)
                self.assertEqual(len(ra), len(rb))
                for xa, xb in zip(ra, rb):
                    for col in ha:
                        va, vb = xa[col], xb[col]
                        if va == vb:
                            continue
                        self.assertLessEqual(abs(float(va) - float(vb)), 1e-13, f"Chunk drift in {fname} col {col}")

    def test_refuse_existing_out_or_partial_and_cleanup_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            out_exist = tdp / "existing"
            out_exist.mkdir()
            with self.assertRaises(FileExistsError):
                amp.run_audit(self._fx["root"], self._fx["summaries"], self._fx["grid"], out_exist, draws=10)

            out_stale = tdp / "fresh"
            stale_partial = out_stale.with_name(out_stale.name + ".partial")
            stale_partial.mkdir()
            with self.assertRaises(FileExistsError):
                amp.run_audit(self._fx["root"], self._fx["summaries"], self._fx["grid"], out_stale, draws=10)

            # Failed run must leave neither out nor .partial behind.
            out_fail = tdp / "should_not_exist"
            with self.assertRaises(ValueError):
                amp.run_audit(self._fx["root"], self._fx["summaries"], tdp / "missing_grid.npz", out_fail, draws=10)
            self.assertFalse(out_fail.exists())
            self.assertFalse(out_fail.with_name(out_fail.name + ".partial").exists())

    def test_invalid_parameters_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            bad_kwargs = [
                {"draws": 0}, {"draws": True}, {"block_years": 0}, {"block_years": 24},
                {"chunk": 0}, {"seed": -1}, {"seed": 2 ** 32},
                {"metric_atol": -1e-12}, {"truth_atol": float("nan")}, {"metric_atol": float("inf")},
            ]
            for kw in bad_kwargs:
                with self.assertRaises(ValueError, msg=f"Should reject {kw}"):
                    amp.run_audit(self._fx["root"], self._fx["summaries"], self._fx["grid"], out, **kw)

    def test_shard_and_manifest_rejections(self) -> None:
        def _copy_root(dst: Path) -> Path:
            shutil.copytree(self._fx["root"], dst)
            return dst

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1. Missing shard
            r1 = _copy_root(tdp / "r_missing")
            (r1 / "part_03_of_04.json").unlink()
            (r1 / "part_03_of_04.npz").unlink()
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r1)

            # 2. Stray orphan .npz and stray .json
            r2 = _copy_root(tdp / "r_stray_npz")
            np.savez(str(r2 / "orphan.npz"), x=np.zeros(2))
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r2)

            r2b = _copy_root(tdp / "r_stray_json")
            (r2b / "extra.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r2b)

            # 3. Tampered .npz (SHA-256 mismatch)
            r3 = _copy_root(tdp / "r_bad_sha")
            with (r3 / "part_00_of_04.npz").open("ab") as fh:
                fh.write(b"\x00")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r3)

            # 4. Mismatched script_sha256 across shards
            r4 = _copy_root(tdp / "r_mismatch_hash")
            j_path = r4 / "part_01_of_04.json"
            info = json.loads(j_path.read_text(encoding="utf-8"))
            info["script_sha256"] = "f" * 64
            j_path.write_text(json.dumps(info) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r4)

            # 5. Wrong seeds in manifest & wrong n_eval_years in manifest
            r5 = _copy_root(tdp / "r_bad_seeds")
            for jp in r5.glob("*.json"):
                d = json.loads(jp.read_text(encoding="utf-8"))
                d["seeds"] = [42, 43]
                jp.write_text(json.dumps(d) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r5)

            r6 = _copy_root(tdp / "r_bad_nyears")
            for jp in r6.glob("*.json"):
                d = json.loads(jp.read_text(encoding="utf-8"))
                d["regimes"][0]["n_eval_years"] = 22
                jp.write_text(json.dumps(d) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r6)

            # 6. Non-finite JSON constant (NaN)
            r7 = _copy_root(tdp / "r_nan_json")
            jp0 = r7 / "part_00_of_04.json"
            jp0.write_text(jp0.read_text(encoding="utf-8").replace("0.1", "NaN", 1), encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(r7)

    def test_data_integrity_rejections(self) -> None:
        # 1. NaN in shard NPZ prediction
        with tempfile.TemporaryDirectory() as td:
            def _mut_nan(td_m, tf_m, pd_m, pf_m, gt_m, gp_m):
                pd_m["soda_dev_pre"][0, 0, 0, 0, 0, 0] = np.nan
            fx = _build_synthetic_fixture(Path(td), rng_seed=301, mutate_fn=_mut_nan, write_summaries=False)
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(fx["root"])

        # 2. Zero-variance truth in shard NPZ
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_fixture(Path(td) / "ok", rng_seed=302, write_summaries=False)
            npz_p = fx["root"] / "part_00_of_04.npz"
            with np.load(str(npz_p), allow_pickle=False) as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["truth_soda_dev_forecast"][0, 0, :] = 1.5
            np.savez(str(npz_p), **arrs)
            jp = fx["root"] / "part_00_of_04.json"
            info = json.loads(jp.read_text(encoding="utf-8"))
            info["npz_sha256"] = _sha256_file(npz_p)
            jp.write_text(json.dumps(info) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(fx["root"])

        # 2b. Wrong seeds axis inside NPZ (only 2 seeds despite valid manifest SHA-256)
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_fixture(Path(td) / "s2", rng_seed=305, write_summaries=False)
            npz_p = fx["root"] / "part_00_of_04.npz"
            with np.load(str(npz_p), allow_pickle=False) as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["seeds"] = np.asarray([42, 43], dtype=np.int64)
            np.savez(str(npz_p), **arrs)
            jp = fx["root"] / "part_00_of_04.json"
            info = json.loads(jp.read_text(encoding="utf-8"))
            info["npz_sha256"] = _sha256_file(npz_p)
            jp.write_text(json.dumps(info) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(fx["root"])

        # 2c. Stray unexpected key inside shard NPZ (despite valid manifest SHA-256)
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_fixture(Path(td) / "stray_key", rng_seed=306, write_summaries=False)
            npz_p = fx["root"] / "part_00_of_04.npz"
            with np.load(str(npz_p), allow_pickle=False) as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["unexpected_extra_key"] = np.zeros(3, dtype=np.float64)
            np.savez(str(npz_p), **arrs)
            jp = fx["root"] / "part_00_of_04.json"
            info = json.loads(jp.read_text(encoding="utf-8"))
            info["npz_sha256"] = _sha256_file(npz_p)
            jp.write_text(json.dumps(info) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(fx["root"])

        # 3. GODAS raw4 mismatch between pre and post stages (including cancelling per-seed shift)
        with tempfile.TemporaryDirectory() as td:
            def _mut_raw4(td_m, tf_m, pd_m, pf_m, gt_m, gp_m):
                pf_m["godas_post"][0, 0, 0, 0, 0] += 1e-3
            fx = _build_synthetic_fixture(Path(td), rng_seed=303, mutate_fn=_mut_raw4, write_summaries=False)
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(fx["root"])

        with tempfile.TemporaryDirectory() as td:
            def _mut_raw4_cancel(td_m, tf_m, pd_m, pf_m, gt_m, gp_m):
                # Cancelling per-seed deltas (+1e-2, -1e-2, 0.0) preserve the 3-seed mean identically.
                pf_m["godas_post"][0, 0, 0, 0, 0] += 1e-2
                pf_m["godas_post"][0, 0, 1, 0, 0] -= 1e-2
            fx = _build_synthetic_fixture(Path(td), rng_seed=304, mutate_fn=_mut_raw4_cancel, write_summaries=False)
            self.assertAlmostEqual(
                float(np.max(np.abs(fx["ens_fc"]["godas_pre"][:, :, 0] - fx["ens_fc"]["godas_post"][:, :, 0]))),
                0.0,
                places=14,
            )
            with self.assertRaises(ValueError):
                amp.load_and_verify_shards(fx["root"])

        # 4. grid.npz truth mismatch, wrong years, non-finite value, zero-variance truth
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            gt_ok = self._fx["grid_truth"]
            gp_ok = self._fx["grid_post"]
            tf_g = self._fx["truth_fc"]["godas_eval"]

            g_mis = tdp / "g_mis.npz"
            gt_bad = gt_ok.copy()
            gt_bad[5, 0, 0] += 1e-3
            np.savez(str(g_mis), truth=gt_bad, post=gp_ok, years=np.asarray(amp.GODAS_YEARS, dtype=np.int64))
            with self.assertRaises(ValueError):
                amp.load_and_verify_grid(g_mis, tf_g, 1e-6)

            g_yrs = tdp / "g_yrs.npz"
            bad_yrs = np.asarray(amp.GODAS_YEARS, dtype=np.int64)
            bad_yrs[-1] = 2018
            np.savez(str(g_yrs), truth=gt_ok, post=gp_ok, years=bad_yrs)
            with self.assertRaises(ValueError):
                amp.load_and_verify_grid(g_yrs, tf_g, 1e-6)

            g_inf = tdp / "g_inf.npz"
            gp_inf = gp_ok.copy()
            gp_inf[2, 3, 4] = np.inf
            np.savez(str(g_inf), truth=gt_ok, post=gp_inf)
            with self.assertRaises(ValueError):
                amp.load_and_verify_grid(g_inf, tf_g, 1e-6)

            g_zv = tdp / "g_zv.npz"
            gt_zv = gt_ok.copy()
            gt_zv[1, 0, :] = 0.0
            np.savez(str(g_zv), truth=gt_zv, post=gp_ok)
            with self.assertRaises(ValueError):
                amp.load_and_verify_grid(g_zv, gt_zv[1:], 1e-6)

    def test_summary_csv_tampering_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for fname in ("cell_summary.csv", "lead_summary.csv", "band_summary.csv"):
                sdir = tdp / f"tamper_val_{fname}"
                shutil.copytree(self._fx["summaries"], sdir)
                fp = sdir / fname
                with fp.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                rows[1][-1] = repr(float(rows[1][-1]) + 1e-4)
                with fp.open("w", encoding="utf-8", newline="") as fh:
                    csv.writer(fh, lineterminator="\n").writerows(rows)
                with self.assertRaises(ValueError, msg=f"Should reject tampered {fname}"):
                    amp.verify_summaries(sdir, self._fx["ens_dec"], self._fx["ens_fc"],
                                         self._fx["truth_dec"], self._fx["truth_fc"], 1e-11)

            # Missing row in cell_summary.csv
            sdir_drop = tdp / "tamper_drop"
            shutil.copytree(self._fx["summaries"], sdir_drop)
            fp = sdir_drop / "cell_summary.csv"
            with fp.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            with fp.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows[:-1])
            with self.assertRaises(ValueError):
                amp.verify_summaries(sdir_drop, self._fx["ens_dec"], self._fx["ens_fc"],
                                     self._fx["truth_dec"], self._fx["truth_fc"], 1e-11)

            # Duplicate key row in cell_summary.csv
            sdir_dup = tdp / "tamper_dup"
            shutil.copytree(self._fx["summaries"], sdir_dup)
            fp = sdir_dup / "cell_summary.csv"
            with fp.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            rows.append(list(rows[1]))
            with fp.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)
            with self.assertRaises(ValueError):
                amp.verify_summaries(sdir_dup, self._fx["ens_dec"], self._fx["ens_fc"],
                                     self._fx["truth_dec"], self._fx["truth_fc"], 1e-11)

            # Extra unknown key row in band_summary.csv
            sdir_unk = tdp / "tamper_unk"
            shutil.copytree(self._fx["summaries"], sdir_unk)
            fp = sdir_unk / "band_summary.csv"
            with fp.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            bad_row = list(rows[1])
            bad_row[3] = "bogus_feature_set"
            rows.append(bad_row)
            with fp.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)
            with self.assertRaises(ValueError):
                amp.verify_summaries(sdir_unk, self._fx["ens_dec"], self._fx["ens_fc"],
                                     self._fx["truth_dec"], self._fx["truth_fc"], 1e-11)

            # Literal "nan" string in an undefined-r cell (only blank "" is allowed)
            def _mut_const_nan(td_m, tf_m, pd_m, pf_m, gt_m, gp_m):
                pd_m["soda_dev_pre"][0, 0, :, 0, 0, :] = 0.5
            fx_nan = _build_synthetic_fixture(tdp / "fx_nan_lit", rng_seed=307, mutate_fn=_mut_const_nan)
            fp = fx_nan["summaries"] / "cell_summary.csv"
            with fp.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            replaced = False
            for r in rows[1:]:
                if r[-2] == "":
                    r[-2] = "nan"
                    replaced = True
                    break
            self.assertTrue(replaced)
            with fp.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)
            with self.assertRaises(ValueError):
                amp.verify_summaries(fx_nan["summaries"], fx_nan["ens_dec"], fx_nan["ens_fc"],
                                     fx_nan["truth_dec"], fx_nan["truth_fc"], 1e-11)

            # Helper strictness: _pos_int rejects "0", _fmt rejects +/-inf and normalizes -0.0,
            # and _summarize_family rejects +/-inf in va/vb for r.
            with self.assertRaises(ValueError):
                amp._pos_int("0", "lead")
            self.assertEqual(amp._fmt(-0.0), "0.0")
            for bad_f in (float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    amp._fmt(bad_f)
                with self.assertRaises(ValueError):
                    amp._summarize_family("fam_r", "r", [([], bad_f, 0.0, np.zeros(5), [])])
                with self.assertRaises(ValueError):
                    amp._summarize_family("fam_r", "r", [([], bad_f, bad_f, np.zeros(5), [])])

    def test_constant_forecast_undefined_r_handling(self) -> None:
        # Case 1: Constant forecast on one cell -> point r is NaN in summary CSV & band 2-6.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            def _mut_const(td_m, tf_m, pd_m, pf_m, gt_m, gp_m):
                # soda_dev_pre, lead 2 (idx 0), month 1 (idx 0), all 3 seeds, spatial32 (idx 0), target T (idx 0)
                pd_m["soda_dev_pre"][0, 0, :, 0, 0, :] = 0.25
            fx = _build_synthetic_fixture(tdp / "fx_const", rng_seed=401, mutate_fn=_mut_const)
            out = tdp / "out_const"
            amp.run_audit(fx["root"], fx["summaries"], fx["grid"], out, draws=40, seed=55, chunk=15)

            _, dec_rows = _read_csv_dicts(out / "decode_pairs.csv")
            # Affected row: soda_dev pre 2-6 T temporal32 vs spatial32 r
            aff = next(r for r in dec_rows if r["period"] == "soda_dev" and r["stage"] == "pre"
                       and r["lead_band"] == "2-6" and r["target"] == "T" and r["b"] == "spatial32" and r["metric"] == "r")
            self.assertEqual(aff["value_b"], "")
            self.assertEqual(aff["delta"], "")
            self.assertEqual(aff["ci_low"], "")
            self.assertEqual(aff["ci_high"], "")
            self.assertEqual(aff["sim_half_width"], "")
            self.assertEqual(aff["sim_low"], "")
            self.assertEqual(aff["sim_high"], "")

            # Sibling row in same r family: pointwise finite, simultaneous blank.
            sib = next(r for r in dec_rows if r["period"] == "soda_dev" and r["stage"] == "pre"
                       and r["lead_band"] == "2-6" and r["target"] == "H" and r["b"] == "spatial32" and r["metric"] == "r")
            self.assertTrue(math.isfinite(float(sib["delta"])))
            self.assertTrue(math.isfinite(float(sib["ci_low"])))
            self.assertTrue(math.isfinite(float(sib["ci_high"])))
            self.assertEqual(sib["sim_half_width"], "")
            self.assertEqual(sib["sim_low"], "")
            self.assertEqual(sib["sim_high"], "")

            # RMSE family for same band stays completely finite.
            rmse_rows = [r for r in dec_rows if r["sim_family"] == "decode_soda_dev_pre_2-6_rmse"]
            self.assertEqual(len(rmse_rows), 8)
            for row in rmse_rows:
                for col in ("value_a", "value_b", "delta", "ci_low", "ci_high", "sim_half_width", "sim_low", "sim_high"):
                    self.assertTrue(math.isfinite(float(row[col])))

            # Unaffected band 7-12 r family stays completely finite.
            ok_rows = [r for r in dec_rows if r["sim_family"] == "decode_soda_dev_pre_7-12_r"]
            for row in ok_rows:
                self.assertTrue(math.isfinite(float(row["sim_half_width"])))

        # Case 2: Finite point r, but sparse spike causes NaN r in at least one bootstrap draw.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            def _mut_sparse(td_m, tf_m, pd_m, pf_m, gt_m, gp_m):
                pd_m["soda_dev_pre"][0, 0, :, 0, 0, :] = 0.0
                pd_m["soda_dev_pre"][0, 0, :, 0, 0, 0] = 1.0  # nonzero on year 0 only
            fx = _build_synthetic_fixture(tdp / "fx_sparse", rng_seed=402, mutate_fn=_mut_sparse)
            out = tdp / "out_sparse"
            amp.run_audit(fx["root"], fx["summaries"], fx["grid"], out, draws=80, seed=123, block_years=3, chunk=20)
            _, dec_rows = _read_csv_dicts(out / "decode_pairs.csv")
            aff = next(r for r in dec_rows if r["period"] == "soda_dev" and r["stage"] == "pre"
                       and r["lead_band"] == "2-6" and r["target"] == "T" and r["b"] == "spatial32" and r["metric"] == "r")
            # Point delta is finite, while bootstrap CIs and family simultaneous bounds are blank.
            self.assertTrue(math.isfinite(float(aff["delta"])))
            self.assertEqual(aff["ci_low"], "")
            self.assertEqual(aff["ci_high"], "")
            self.assertEqual(aff["sim_half_width"], "")
            self.assertEqual(aff["sim_low"], "")
            self.assertEqual(aff["sim_high"], "")


if __name__ == "__main__":
    unittest.main()
