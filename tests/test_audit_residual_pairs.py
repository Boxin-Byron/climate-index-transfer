"""Unit tests for validation/audit_residual_pairs.py."""

from __future__ import annotations

import contextlib
import csv
import io
import math
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Mapping, Sequence, Tuple
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if np is not None:
    from validation import audit_residual_pairs as arp
    from validation.audit_joint_contrasts import block_weights, weighted_rmse_r

_TEST_DRAWS = 400
_TEST_SEED = 20261225
_SMALL_YEARS = (2000, 2001)
_SMALL_OCEANS = (42, 43)
_SMALL_ADAPTERS = (101, 102)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            out: List[str] = []
            for v in row:
                if isinstance(v, float) and math.isnan(v):
                    out.append("")
                elif isinstance(v, float):
                    out.append(repr(v))
                else:
                    out.append(str(v))
            writer.writerow(out)


def _make_synthetic_data() -> Tuple[
    Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray], np.ndarray
]:
    t = np.arange(18, dtype=np.float64)[None, :]
    m = np.arange(12, dtype=np.float64)[:, None]
    truth = np.sin(0.6 * t + 0.35 * m) + 0.25 * np.cos(0.4 * t - 0.2 * m)
    e_rj = np.array([0.2] * 6 + [1.8] * 6 + [1.0] * 6, dtype=np.float64)[None, :]
    e_pj = np.array([0.2] * 6 + [1.0] * 6 + [2.2] * 6, dtype=np.float64)[None, :]
    res_ens = {
        "ocean": truth + 1.0,
        "joint": truth + e_rj,
        "both": truth + 0.85,
        "shift": truth + 1.30,
        "both_shift": truth + 1.05,
        "raw": truth + 1.15,
    }
    pool_ens = {
        "ocean": truth + 1.0,
        "joint": truth + e_pj,
        "both": truth + 0.90,
    }
    return res_ens, truth.copy(), pool_ens, truth.copy()


def _build_tables(
    res_ens: Mapping[str, np.ndarray],
    res_truth: np.ndarray,
    pool_ens: Mapping[str, np.ndarray],
    pool_truth: np.ndarray,
    draws: int = _TEST_DRAWS,
    seed: int = _TEST_SEED,
) -> Tuple[List[List[object]], List[List[object]]]:
    ny = res_truth.shape[1]
    w_full = np.full((1, ny), 1.0 / float(ny), dtype=np.float64)
    w_boot = block_weights(ny, arp.BLOCK_YEARS, draws, seed)
    res_pt = {k: weighted_rmse_r(v, res_truth, w_full) for k, v in res_ens.items()}
    res_bt = {k: weighted_rmse_r(v, res_truth, w_boot) for k, v in res_ens.items()}
    pool_pt = {k: weighted_rmse_r(v, pool_truth, w_full) for k, v in pool_ens.items()}
    pool_bt = {k: weighted_rmse_r(v, pool_truth, w_boot) for k, v in pool_ens.items()}

    p_rows: List[List[object]] = []
    for a, b in arp.PAIRED_PAIRS:
        for k, s in enumerate(arp.SEASON_LABELS):
            if k < 12:
                dm = float(res_pt[a][1][0, k] - res_pt[b][1][0, k])
                dr_pt = float(res_pt[a][0][0, k] - res_pt[b][0][0, k])
                md = res_bt[a][1][:, k] - res_bt[b][1][:, k]
                rd = res_bt[a][0][:, k] - res_bt[b][0][:, k]
            else:
                dm = float(res_pt[a][1][0].mean() - res_pt[b][1][0].mean())
                dr_pt = float(res_pt[a][0][0].mean() - res_pt[b][0][0].mean())
                md = (res_bt[a][1] - res_bt[b][1]).mean(axis=1)
                rd = (res_bt[a][0] - res_bt[b][0]).mean(axis=1)
            ml, mh = (float(x) for x in np.percentile(md, [2.5, 97.5]))
            if math.isnan(dr_pt) or np.isnan(rd).any():
                dr = rl = rh = math.nan
            else:
                rl, rh = (float(x) for x in np.percentile(rd, [2.5, 97.5]))
                dr = dr_pt
            p_rows.append([a, b, s, arp.BLOCK_YEARS, dm, ml, mh, dr, rl, rh])

    i_rows: List[List[object]] = []
    for a, b in arp.INTERACTION_PAIRS:
        for k, s in enumerate(arp.SEASON_LABELS):
            if k < 12:
                rd_pt = float(res_pt[a][1][0, k] - res_pt[b][1][0, k])
                pd_pt = float(pool_pt[a][1][0, k] - pool_pt[b][1][0, k])
                r_dr = res_bt[a][1][:, k] - res_bt[b][1][:, k]
                p_dr = pool_bt[a][1][:, k] - pool_bt[b][1][:, k]
            else:
                rd_pt = float(res_pt[a][1][0].mean() - res_pt[b][1][0].mean())
                pd_pt = float(pool_pt[a][1][0].mean() - pool_pt[b][1][0].mean())
                r_dr = (res_bt[a][1] - res_bt[b][1]).mean(axis=1)
                p_dr = (pool_bt[a][1] - pool_bt[b][1]).mean(axis=1)
            il, ih = (float(x) for x in np.percentile(r_dr - p_dr, [2.5, 97.5]))
            i_rows.append([a, b, s, arp.BLOCK_YEARS, rd_pt, pd_pt, rd_pt - pd_pt, il, ih])
    return p_rows, i_rows


def _write_scores(
    scores: Path, p_rows: Sequence[Sequence[object]], i_rows: Sequence[Sequence[object]]
) -> None:
    _write_csv(scores / "paired.csv", arp.PAIRED_HEADER, p_rows)
    _write_csv(scores / "interaction.csv", arp.INTERACTION_HEADER, i_rows)


def _snapshot(root: Path) -> Tuple[frozenset, Dict[str, bytes]]:
    dirs = frozenset(str(p.relative_to(root)) for p in root.rglob("*") if p.is_dir())
    files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    return dirs, files


def _write_small_batch(
    root: Path, variants: Sequence[str], include_raw: bool, extra_variants: Sequence[str] = ()
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    expected_truth = np.zeros((12, len(_SMALL_YEARS)), dtype=np.float64)
    expected_raw = np.zeros(
        (12, len(_SMALL_YEARS), len(_SMALL_OCEANS), len(_SMALL_ADAPTERS)), dtype=np.float64
    )
    expected_vars = {
        v: np.zeros(
            (12, len(_SMALL_YEARS), len(_SMALL_OCEANS), len(_SMALL_ADAPTERS)), dtype=np.float64
        )
        for v in variants
    }
    for yi, year in enumerate(_SMALL_YEARS):
        for si, oseed in enumerate(_SMALL_OCEANS):
            for ai, aseed in enumerate(_SMALL_ADAPTERS):
                rows: List[List[object]] = []
                for month in range(1, 13):
                    mi = month - 1
                    tval = 0.1 * month + 0.5 * yi
                    expected_truth[mi, yi] = tval
                    if include_raw:
                        rval = tval + 0.2 * si + 5e-7 * ai
                        expected_raw[mi, yi, si, ai] = rval
                        rows.append([year, month, oseed, aseed, "raw", 0, tval, rval])
                    elif extra_variants:
                        rows.append([year, month, oseed, aseed, "raw", 0, tval, 999.0])
                    for vi, var in enumerate(variants):
                        pval = tval + 0.1 * (vi + 1) + 0.05 * si + 0.02 * ai
                        expected_vars[var][mi, yi, si, ai] = pval
                        rows.append([year, month, oseed, aseed, var, arp.PRIMARY_STEP, tval, pval])
                        rows.append([year, month, oseed, aseed, var, 20, tval, 888.0])
                        rows.append([year, month, oseed, aseed, var, 120, tval, -777.0])
                    for ev in extra_variants:
                        rows.append([year, month, oseed, aseed, ev, arp.PRIMARY_STEP, tval, 666.0])
                _write_csv(
                    root / f"Y{year}-S{oseed}-A{aseed}" / "predictions.csv", arp.PRED_HEADER, rows
                )
    ens = {v: arr.mean(axis=(2, 3)) for v, arr in expected_vars.items()}
    if include_raw:
        ens["raw"] = expected_raw.mean(axis=3).mean(axis=2)
    return ens, expected_truth


@unittest.skipIf(np is None, "numpy is required")
class TestAuditResidualPairs(unittest.TestCase):
    def setUp(self) -> None:
        self.res_ens, self.res_truth, self.pool_ens, self.pool_truth = _make_synthetic_data()
        self.p_rows, self.i_rows = _build_tables(
            self.res_ens, self.res_truth, self.pool_ens, self.pool_truth
        )

    def test_exact_pass_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            scores = Path(td) / "scores"
            _write_scores(scores, self.p_rows, self.i_rows)
            before = _snapshot(Path(td))
            res = arp.verify_tables(
                self.res_ens,
                self.res_truth,
                self.pool_ens,
                self.pool_truth,
                scores,
                draws=_TEST_DRAWS,
                seed=_TEST_SEED,
            )
            after = _snapshot(Path(td))
            self.assertEqual(res["paired_rows"], 104)
            self.assertEqual(res["interaction_rows"], 39)
            self.assertLessEqual(res["max_err"], 1e-12)
            self.assertEqual(before, after)

    def test_optional_empty_delta_r_for_constant_forecast(self) -> None:
        res_const = dict(self.res_ens)
        res_const["raw"] = np.zeros_like(self.res_truth)
        p_rows, i_rows = _build_tables(res_const, self.res_truth, self.pool_ens, self.pool_truth)
        with tempfile.TemporaryDirectory() as td:
            scores = Path(td) / "scores"
            _write_scores(scores, p_rows, i_rows)
            res = arp.verify_tables(
                res_const,
                self.res_truth,
                self.pool_ens,
                self.pool_truth,
                scores,
                draws=_TEST_DRAWS,
                seed=_TEST_SEED,
            )
            self.assertEqual(res["paired_rows"], 104)
            raw_idx = next(i for i, r in enumerate(p_rows) if r[1] == "raw")
            bad = [list(r) for r in p_rows]
            bad[raw_idx][7] = 0.0
            _write_scores(scores, bad, i_rows)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    res_const,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )

    def test_synchronous_ci_rejects_endpoint_subtraction(self) -> None:
        p_map = {(r[0], r[1], r[2]): r for r in self.p_rows}
        i_idx = next(i for i, r in enumerate(self.i_rows) if r[:3] == ["joint", "ocean", "ALL"])
        _, r_lo, r_hi = p_map[("joint", "ocean", "ALL")][4:7]
        w_boot = block_weights(18, arp.BLOCK_YEARS, _TEST_DRAWS, _TEST_SEED)
        p_jo = weighted_rmse_r(self.pool_ens["joint"], self.pool_truth, w_boot)[1]
        p_oo = weighted_rmse_r(self.pool_ens["ocean"], self.pool_truth, w_boot)[1]
        p_lo, p_hi = (float(x) for x in np.percentile((p_jo - p_oo).mean(axis=1), [2.5, 97.5]))
        sync_lo, sync_hi = float(self.i_rows[i_idx][7]), float(self.i_rows[i_idx][8])
        same_lo, same_hi = float(r_lo) - p_lo, float(r_hi) - p_hi
        anti_lo, anti_hi = float(r_lo) - p_hi, float(r_hi) - p_lo
        self.assertGreater(max(abs(same_lo - sync_lo), abs(same_hi - sync_hi)), 1e-2)
        self.assertGreater(max(abs(anti_lo - sync_lo), abs(anti_hi - sync_hi)), 1e-2)
        with tempfile.TemporaryDirectory() as td:
            scores = Path(td) / "scores"
            _write_scores(scores, self.p_rows, self.i_rows)
            arp.verify_tables(
                self.res_ens,
                self.res_truth,
                self.pool_ens,
                self.pool_truth,
                scores,
                draws=_TEST_DRAWS,
                seed=_TEST_SEED,
            )
            for lo, hi in ((same_lo, same_hi), (anti_lo, anti_hi)):
                bad_i = [list(r) for r in self.i_rows]
                bad_i[i_idx][7], bad_i[i_idx][8] = lo, hi
                _write_scores(scores, self.p_rows, bad_i)
                with self.assertRaises(ValueError):
                    arp.verify_tables(
                        self.res_ens,
                        self.res_truth,
                        self.pool_ens,
                        self.pool_truth,
                        scores,
                        draws=_TEST_DRAWS,
                        seed=_TEST_SEED,
                    )

    def test_pair_direction_and_key_order_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            scores = Path(td) / "scores"
            # Swapped sign b - a in paired.csv
            bad_p = [list(r) for r in self.p_rows]
            bad_p[0][4], bad_p[0][5], bad_p[0][6] = -bad_p[0][4], -bad_p[0][6], -bad_p[0][5]
            bad_p[0][7], bad_p[0][8], bad_p[0][9] = -bad_p[0][7], -bad_p[0][9], -bad_p[0][8]
            _write_scores(scores, bad_p, self.i_rows)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    self.res_ens,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )
            # Swapped pooled - residual in interaction.csv
            bad_i = [list(r) for r in self.i_rows]
            i_idx = next(i for i, r in enumerate(bad_i) if r[:3] == ["joint", "ocean", "ALL"])
            bad_i[i_idx][4], bad_i[i_idx][5] = bad_i[i_idx][5], bad_i[i_idx][4]
            bad_i[i_idx][6] = -bad_i[i_idx][6]
            bad_i[i_idx][7], bad_i[i_idx][8] = -bad_i[i_idx][8], -bad_i[i_idx][7]
            _write_scores(scores, self.p_rows, bad_i)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    self.res_ens,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )
            # Swapped (a, b) key order in both tables
            sw_p = [list(r) for r in self.p_rows]
            sw_p[0][0], sw_p[0][1] = sw_p[0][1], sw_p[0][0]
            _write_scores(scores, sw_p, self.i_rows)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    self.res_ens,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )
            sw_i = [list(r) for r in self.i_rows]
            sw_i[0][0], sw_i[0][1] = sw_i[0][1], sw_i[0][0]
            _write_scores(scores, self.p_rows, sw_i)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    self.res_ens,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )

    def test_tamper_tolerance_and_schema_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            scores = Path(td) / "scores"
            # <= 1e-7 passes in both CSVs
            ok_p = [list(r) for r in self.p_rows]
            ok_i = [list(r) for r in self.i_rows]
            ok_p[0][4] = float(ok_p[0][4]) + 5e-8
            ok_i[0][6] = float(ok_i[0][6]) + 5e-8
            _write_scores(scores, ok_p, ok_i)
            res = arp.verify_tables(
                self.res_ens,
                self.res_truth,
                self.pool_ens,
                self.pool_truth,
                scores,
                draws=_TEST_DRAWS,
                seed=_TEST_SEED,
            )
            self.assertGreater(res["max_err"], 4e-8)

            # > 1e-7 rejected in both CSVs
            bad_p = [list(r) for r in self.p_rows]
            bad_p[0][4] = float(bad_p[0][4]) + 2e-7
            _write_scores(scores, bad_p, self.i_rows)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    self.res_ens,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )
            bad_i = [list(r) for r in self.i_rows]
            bad_i[0][6] = float(bad_i[0][6]) + 2e-7
            _write_scores(scores, self.p_rows, bad_i)
            with self.assertRaises(ValueError):
                arp.verify_tables(
                    self.res_ens,
                    self.res_truth,
                    self.pool_ens,
                    self.pool_truth,
                    scores,
                    draws=_TEST_DRAWS,
                    seed=_TEST_SEED,
                )

            # Missing, duplicate, wrong block_years, non-finite, empty mandatory col
            for p_mut, i_mut in (
                (self.p_rows[:-1], self.i_rows),
                (self.p_rows + [self.p_rows[0]], self.i_rows),
                (self.p_rows, self.i_rows[:-1]),
                (self.p_rows, self.i_rows + [self.i_rows[0]]),
                (
                    [
                        [r[0], r[1], r[2], 2] + r[4:] if idx == 0 else r
                        for idx, r in enumerate(self.p_rows)
                    ],
                    self.i_rows,
                ),
                (
                    self.p_rows,
                    [
                        [r[0], r[1], r[2], 2] + r[4:] if idx == 0 else r
                        for idx, r in enumerate(self.i_rows)
                    ],
                ),
                (
                    [
                        r[:4] + ["nan"] + r[5:] if idx == 0 else r
                        for idx, r in enumerate(self.p_rows)
                    ],
                    self.i_rows,
                ),
                (
                    self.p_rows,
                    [
                        r[:6] + ["inf"] + r[7:] if idx == 0 else r
                        for idx, r in enumerate(self.i_rows)
                    ],
                ),
                (
                    [r[:4] + [""] + r[5:] if idx == 0 else r for idx, r in enumerate(self.p_rows)],
                    self.i_rows,
                ),
                (
                    self.p_rows,
                    [r[:6] + [""] + r[7:] if idx == 0 else r for idx, r in enumerate(self.i_rows)],
                ),
            ):
                _write_scores(scores, p_mut, i_mut)
                with self.assertRaises(ValueError):
                    arp.verify_tables(
                        self.res_ens,
                        self.res_truth,
                        self.pool_ens,
                        self.pool_truth,
                        scores,
                        draws=_TEST_DRAWS,
                        seed=_TEST_SEED,
                    )

    def test_load_batch_selection_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_root = Path(td) / "res"
            exp_res, exp_rt = _write_small_batch(
                res_root, arp.RESIDUAL_VARIANTS, include_raw=True, extra_variants=("no_slp",)
            )
            ens, truth = arp.load_batch(
                res_root,
                arp.RESIDUAL_VARIANTS,
                include_raw=True,
                years=_SMALL_YEARS,
                ocean_seeds=_SMALL_OCEANS,
                adapter_seeds=_SMALL_ADAPTERS,
            )
            self.assertEqual(set(ens.keys()), set(arp.RESIDUAL_VARIANTS) | {"raw"})
            np.testing.assert_allclose(truth, exp_rt, atol=1e-12, rtol=0.0)
            for k, v in exp_res.items():
                np.testing.assert_allclose(ens[k], v, atol=1e-12, rtol=0.0)

            pool_root = Path(td) / "pool"
            exp_pool, exp_pt = _write_small_batch(
                pool_root,
                arp.POOLED_VARIANTS,
                include_raw=False,
                extra_variants=("shift", "both_shift", "no_slp"),
            )
            p_ens, p_truth = arp.load_batch(
                pool_root,
                arp.POOLED_VARIANTS,
                include_raw=False,
                years=_SMALL_YEARS,
                ocean_seeds=_SMALL_OCEANS,
                adapter_seeds=_SMALL_ADAPTERS,
            )
            self.assertEqual(set(p_ens.keys()), set(arp.POOLED_VARIANTS))
            np.testing.assert_allclose(p_truth, exp_pt, atol=1e-12, rtol=0.0)
            for k, v in exp_pool.items():
                np.testing.assert_allclose(p_ens[k], v, atol=1e-12, rtol=0.0)

            # Raw adapter-seed divergence > 1e-6
            bad_raw = Path(td) / "bad_raw"
            _write_small_batch(bad_raw, arp.RESIDUAL_VARIANTS, include_raw=True)
            f_raw = bad_raw / "Y2000-S42-A102" / "predictions.csv"
            with f_raw.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            hdr, body = rows[0], rows[1:]
            raw_i = next(i for i, r in enumerate(body) if r[4] == "raw" and r[5] == "0")
            body[raw_i][7] = repr(float(body[raw_i][7]) + 2e-6)
            _write_csv(f_raw, hdr, body)
            with self.assertRaises(ValueError):
                arp.load_batch(
                    bad_raw,
                    arp.RESIDUAL_VARIANTS,
                    include_raw=True,
                    years=_SMALL_YEARS,
                    ocean_seeds=_SMALL_OCEANS,
                    adapter_seeds=_SMALL_ADAPTERS,
                )

            # Truth divergence, missing/dup key, non-finite, bad header, metadata mismatch
            for mode in ("truth", "missing", "dup", "nonfinite", "header", "bad_month", "bad_year"):
                bdir = Path(td) / f"bad_{mode}"
                _write_small_batch(bdir, arp.POOLED_VARIANTS, include_raw=False)
                fpath = bdir / "Y2000-S42-A101" / "predictions.csv"
                with fpath.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                hdr, body = rows[0], rows[1:]
                sel_i = next(i for i, r in enumerate(body) if r[4] == "ocean" and r[5] == "60")
                if mode == "truth":
                    body[sel_i][6] = repr(float(body[sel_i][6]) + 2e-6)
                elif mode == "missing":
                    body.pop(sel_i)
                elif mode == "dup":
                    body.append(list(body[sel_i]))
                elif mode == "header":
                    hdr = hdr[:-1] + ["wrong"]
                elif mode == "bad_month":
                    body[sel_i][1] = "13"
                elif mode == "bad_year":
                    body[sel_i][0] = "1999"
                else:
                    body[sel_i][7] = "nan"
                _write_csv(fpath, hdr, body)
                with self.assertRaises(ValueError):
                    arp.load_batch(
                        bdir,
                        arp.POOLED_VARIANTS,
                        include_raw=False,
                        years=_SMALL_YEARS,
                        ocean_seeds=_SMALL_OCEANS,
                        adapter_seeds=_SMALL_ADAPTERS,
                    )

    def test_cli_main(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(
            arp,
            "audit_pairs",
            return_value={"paired_rows": 104, "interaction_rows": 39, "max_err": 1.25e-12},
        ):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = arp.main(["--runs-root", "r", "--pooled-runs", "p", "--scores", "s"])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", out.getvalue())
        self.assertIn("paired=104", out.getvalue())
        self.assertIn("interaction=39", out.getvalue())
        self.assertIn("max_err=", out.getvalue())
        self.assertEqual(err.getvalue(), "")

        for exc in (ValueError("bad table"), FileNotFoundError("missing file")):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(arp, "audit_pairs", side_effect=exc):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = arp.main(["--runs-root", "r", "--pooled-runs", "p", "--scores", "s"])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL", err.getvalue())
            self.assertIn(str(exc), err.getvalue())


if __name__ == "__main__":
    unittest.main()
