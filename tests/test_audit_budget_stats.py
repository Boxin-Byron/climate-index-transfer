"""Synthetic unit tests for validation/audit_budget_stats.py.

Uses only the Python 3.9 standard library, NumPy, and synthetic data.
Skips cleanly via unittest.SkipTest when NumPy is not installed.
"""
from __future__ import annotations

import ast
import contextlib
import csv
import importlib.util
import io
import itertools
import math
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDITOR_PATH = REPO_ROOT / "validation" / "audit_budget_stats.py"
AUD: Any = None


def setUpModule() -> None:
    global AUD
    if np is None:
        raise unittest.SkipTest("numpy is not installed")
    spec = importlib.util.spec_from_file_location("audit_budget_stats", str(AUDITOR_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {AUDITOR_PATH.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["audit_budget_stats"] = mod
    spec.loader.exec_module(mod)
    AUD = mod


# --------------------------------------------------------------------------- local helpers
def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(float(v)) else repr(float(v))
    return str(v)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(header))
        for r in rows:
            w.writerow([_fmt(v) for v in r])


def _copy_and_mutate_scores(
    src_scores: Path,
    dst_scores: Path,
    filename: str,
    mutator: Callable[[List[str], List[List[str]]], None],
) -> Path:
    if dst_scores.exists():
        shutil.rmtree(str(dst_scores))
    shutil.copytree(str(src_scores), str(dst_scores))
    target = dst_scores / filename
    with target.open("r", encoding="utf-8", newline="") as fh:
        all_rows = list(csv.reader(fh))
    header, body = all_rows[0], all_rows[1:]
    mutator(header, body)
    with target.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(body)
    return dst_scores


def _moment_boot_ref(pred: np.ndarray, truth: np.ndarray, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Independent local moment-matrix reference implementation for cross-validation."""
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    draws, n = int(idx.shape[0]), int(p.shape[1])
    flat = ((np.arange(draws, dtype=np.intp) * n)[:, None] + idx).ravel()
    W = np.bincount(flat, minlength=draws * n).reshape(draws, n).astype(np.float64) / float(n)
    rmse = np.sqrt(np.maximum(W @ ((p - t) ** 2).T, 0.0))
    pc, tc = p - p.mean(-1, keepdims=True), t - t.mean(-1, keepdims=True)
    mp, mt = W @ pc.T, W @ tc.T
    mpp, mtt, mpt = W @ (pc * pc).T, W @ (tc * tc).T, W @ (pc * tc).T
    vp, vt, cov = mpp - mp * mp, mtt - mt * mt, mpt - mp * mt
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(np.maximum(vp, 0.0) * np.maximum(vt, 0.0))
    tiny = 1e-12
    bad = (~(vt > np.maximum(tiny * tiny, 1e-12 * mtt))) | (~(vp > np.maximum(tiny * tiny, 1e-12 * mpp)))
    if bad.any():
        bd, bc = np.nonzero(bad)
        ps, ts = p[bc[:, None], idx[bd]], t[bc[:, None], idx[bd]]
        pd, td = ps - ps.mean(-1, keepdims=True), ts - ts.mean(-1, keepdims=True)
        sp, st = np.sqrt((pd * pd).mean(-1)), np.sqrt((td * td).mean(-1))
        if (st <= tiny).any():
            raise ValueError("zero-variance truth in resample")
        with np.errstate(invalid="ignore", divide="ignore"):
            r[bd, bc] = np.where(sp > tiny, (pd * td).mean(-1) / (sp * st), np.nan)
    return r, rmse


def _run_cli(argv: Sequence[str]) -> Tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = AUD.main(list(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _make_grid_file(grid_path: Path, rng: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray]:
    truth = rng.normal(0.0, 1.0, size=(23, 12, 34)).astype(np.float64)
    ham = 0.6 * truth + rng.normal(0.0, 0.5, size=(23, 12, 34)).astype(np.float64)
    np.savez(str(grid_path), truth=truth, ham=ham)
    return truth, ham


def _write_controls_scores(
    scores_dir: Path,
    truth: np.ndarray,
    ham: np.ndarray,
    pre_seeds: np.ndarray,
    post_seeds: np.ndarray,
    soda_truth: np.ndarray,
    s24_seeds: np.ndarray,
    s08_seeds: np.ndarray,
    leads: Sequence[int],
    months: Sequence[int],
    draws: int,
    block: int = 3,
    seed: int = 20261225,
    wrong_seed_order: bool = False,
) -> None:
    scores_dir.mkdir(parents=True, exist_ok=True)
    n_l, n_m = len(leads), len(months)
    n_cells = n_l * n_m
    methods: Dict[str, np.ndarray] = {"ham": ham}
    for vi, v in enumerate(AUD.CONTROL_VARIANTS):
        methods[f"{v}_pre"] = pre_seeds[vi].mean(axis=2)
        methods[f"{v}_post"] = post_seeds[vi].mean(axis=2)
    scopes: List[Tuple[str, List[int]]] = [(f"L{L:02d}", [i]) for i, L in enumerate(leads)]
    long_idx = [i for i, L in enumerate(leads) if L in AUD.LONG_LEADS]
    if long_idx:
        scopes.append(("LONG", long_idx))
    scopes.append(("ALL", list(range(n_l))))
    scope_cells = [(sn, li, [i * n_m + j for i in li for j in range(n_m)]) for sn, li in scopes]

    used = sorted({m for pair in AUD.CONTROL_PAIRS for m in pair})
    pt_g = {m: AUD.cell_metrics(methods[m], truth) for m in used}
    if wrong_seed_order:
        tb = np.broadcast_to(truth[:, :, None, :], pre_seeds.shape[1:])
        for vi, v in enumerate(AUD.CONTROL_VARIANTS):
            r_pre, m_pre = AUD.cell_metrics(pre_seeds[vi], tb)
            r_post, m_post = AUD.cell_metrics(post_seeds[vi], tb)
            pt_g[f"{v}_pre"] = (r_pre.mean(axis=2), m_pre.mean(axis=2))
            pt_g[f"{v}_post"] = (r_post.mean(axis=2), m_post.mean(axis=2))

    g_idx = AUD.circular_block_indices(34, block, draws, seed)
    t2d = truth.reshape(n_cells, 34)
    boot_g = {m: AUD.direct_boot_metrics(methods[m].reshape(n_cells, 34), t2d, g_idx, chunk=100) for m in used}
    paired_rows: List[List[Any]] = []
    for sn, li, ci in scope_cells:
        for a, b in AUD.CONTROL_PAIRS:
            dm = float(pt_g[a][1][li, :].mean() - pt_g[b][1][li, :].mean())
            ml, mh = np.percentile((boot_g[a][1][:, ci] - boot_g[b][1][:, ci]).mean(axis=1), [2.5, 97.5])
            dr, rl, rh = AUD.r_interval(
                float(pt_g[a][0][li, :].mean() - pt_g[b][0][li, :].mean()),
                (boot_g[a][0][:, ci] - boot_g[b][0][:, ci]).mean(axis=1),
                blank_point_on_nan_draw=False,
            )
            paired_rows.append([sn, a, b, len(ci), 34, block, draws, dm, float(ml), float(mh), dr, rl, rh])
    _write_csv(scores_dir / "paired.csv", AUD.CONTROL_PAIRED_HEADER, paired_rows)

    s_idx = AUD.circular_block_indices(100, block, draws, seed)
    st2d = soda_truth.reshape(n_cells, 100)
    drift_rows: List[List[Any]] = []
    for vi, v in enumerate(AUD.CONTROL_VARIANTS):
        p24, p08 = s24_seeds[vi].mean(axis=2), s08_seeds[vi].mean(axis=2)
        (r24, m24), (r08, m08) = AUD.cell_metrics(p24, soda_truth), AUD.cell_metrics(p08, soda_truth)
        ba = AUD.direct_boot_metrics(p24.reshape(n_cells, 100), st2d, s_idx, chunk=100)
        bb = AUD.direct_boot_metrics(p08.reshape(n_cells, 100), st2d, s_idx, chunk=100)
        for sn, li, ci in scope_cells:
            dm = float(m24[li, :].mean() - m08[li, :].mean())
            ml, mh = np.percentile((ba[1][:, ci] - bb[1][:, ci]).mean(axis=1), [2.5, 97.5])
            dr, rl, rh = AUD.r_interval(
                float(r24[li, :].mean() - r08[li, :].mean()),
                (ba[0][:, ci] - bb[0][:, ci]).mean(axis=1),
                blank_point_on_nan_draw=False,
            )
            drift_rows.append([sn, v, 24, 8, len(ci), 100, block, draws, dm, float(ml), float(mh), dr, rl, rh])
    _write_csv(scores_dir / "soda_drift.csv", AUD.SODA_DRIFT_HEADER, drift_rows)


def _build_controls_fixture(
    base: Path,
    leads: Sequence[int],
    months: Sequence[int],
    draws: int,
    rng_seed: int,
    *,
    custom_post: Optional[Dict[Tuple[str, int, int], np.ndarray]] = None,
    wrong_seed_order: bool = False,
) -> Dict[str, Any]:
    rng = np.random.RandomState(rng_seed)
    runs_root, scores_dir, grid_path = base / "runs", base / "scores", base / "grid.npz"
    runs_root.mkdir(parents=True, exist_ok=True)
    g_truth, g_ham = _make_grid_file(grid_path, rng)
    idx_lm = np.ix_([L - 1 for L in leads], [M - 1 for M in months])
    truth, ham = g_truth[idx_lm], g_ham[idx_lm]
    n_v, n_l, n_m, n_s = len(AUD.CONTROL_VARIANTS), len(leads), len(months), len(AUD.CONTROL_SEEDS)

    pre_seeds = np.empty((n_v, n_l, n_m, n_s, 34), dtype=np.float64)
    post_seeds = np.empty((n_v, n_l, n_m, n_s, 34), dtype=np.float64)
    month_soda_truth = {M: rng.normal(0.0, 1.0, size=(100,)).astype(np.float32) for M in months}
    soda_truth = np.empty((n_l, n_m, 100), dtype=np.float64)
    s24_seeds = np.empty((n_v, n_l, n_m, n_s, 100), dtype=np.float64)
    s08_seeds = np.empty((n_v, n_l, n_m, n_s, 100), dtype=np.float64)

    # Cache serialized pretrain_curves.npz per (variant, month, seed) for fast 1,260-task setup.
    curves_cache: Dict[Tuple[int, int, int], Tuple[bytes, np.ndarray, np.ndarray]] = {}
    ep_arr = np.array([4, 8, 12, 16, 20, 24], dtype=np.int32)
    sr_arr = np.arange(100, dtype=np.int32)
    for vi in range(n_v):
        for mi, M in enumerate(months):
            st32 = month_soda_truth[M]
            for si in range(n_s):
                sp32 = (0.5 * st32[None, :] + rng.normal(0.0, 0.4, size=(6, 100))).astype(np.float32)
                buf = io.BytesIO()
                np.savez(buf, epochs=ep_arr, soda_rows=sr_arr, soda_truth=st32, soda_pred=sp32)
                curves_cache[(vi, mi, si)] = (buf.getvalue(), sp32[5].astype(np.float64), sp32[1].astype(np.float64))

    for vi, v in enumerate(AUD.CONTROL_VARIANTS):
        vdir = runs_root / v
        vdir.mkdir(parents=True, exist_ok=True)
        for li, L in enumerate(leads):
            for mi, M in enumerate(months):
                t_vec = truth[li, mi]
                soda_truth[li, mi] = month_soda_truth[M].astype(np.float64)
                for si, S in enumerate(AUD.CONTROL_SEEDS):
                    tdir = vdir / f"L{L:02d}-M{M:02d}-S{S:02d}"
                    tdir.mkdir(parents=True, exist_ok=True)
                    p_pre = 0.5 * t_vec + rng.normal(0.0, 0.6, size=34)
                    if custom_post is not None and (v, L, M) in custom_post:
                        p_post = np.array(custom_post[(v, L, M)], dtype=np.float64, copy=True)
                    else:
                        p_post = 0.7 * t_vec + rng.normal(0.0, 0.45, size=34)
                    pre_seeds[vi, li, mi, si] = p_pre
                    post_seeds[vi, li, mi, si] = p_post
                    lines = ["year,truth,pre,post"] + [
                        f"{y},{repr(float(tv))},{repr(float(pr))},{repr(float(po))}"
                        for y, tv, pr, po in zip(AUD.YEARS, t_vec, p_pre, p_post)
                    ]
                    (tdir / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    raw_npz, sp24, sp08 = curves_cache[(vi, mi, si)]
                    (tdir / "pretrain_curves.npz").write_bytes(raw_npz)
                    s24_seeds[vi, li, mi, si] = sp24
                    s08_seeds[vi, li, mi, si] = sp08

    _write_controls_scores(
        scores_dir, truth, ham, pre_seeds, post_seeds, soda_truth, s24_seeds, s08_seeds,
        leads, months, draws, wrong_seed_order=wrong_seed_order,
    )
    return {
        "runs_root": runs_root, "grid_path": grid_path, "scores_dir": scores_dir,
        "truth": truth, "ham": ham, "pre_seeds": pre_seeds, "post_seeds": post_seeds,
        "soda_truth": soda_truth, "s24_seeds": s24_seeds, "s08_seeds": s08_seeds,
    }


def _write_size_scores(
    scores_dir: Path,
    truth4: np.ndarray,
    ham4: np.ndarray,
    ft08: np.ndarray,
    ft24: np.ndarray,
    draws: int,
    block: int = 3,
    seed: int = 20261225,
) -> None:
    scores_dir.mkdir(parents=True, exist_ok=True)
    ens = {
        "ft08_n3": ft08[:, :3, :].mean(axis=1), "ft08_n40": ft08.mean(axis=1),
        "ft24_n3": ft24[:, :3, :].mean(axis=1), "ft24_n40": ft24.mean(axis=1),
        "ham": ham4,
    }
    pt = {k: AUD.cell_metrics(v, truth4) for k, v in ens.items()}
    idx = AUD.circular_block_indices(34, block, draws, seed)
    boot = {k: AUD.direct_boot_metrics(ens[k], truth4, idx, chunk=200) for k in ens}
    paired_rows: List[List[Any]] = []
    for comp, a, b in AUD.SIZE_COMPARISONS:
        (ra, ma), (rb, mb), (pt_ra, pt_ma), (pt_rb, pt_mb) = boot[a], boot[b], pt[a], pt[b]
        for ci, (L, M) in enumerate(AUD.SIZE_CELLS):
            dr, rl, rh = AUD.r_interval(float(pt_ra[ci] - pt_rb[ci]), ra[:, ci] - rb[:, ci], blank_point_on_nan_draw=True)
            ml, mh = np.percentile(ma[:, ci] - mb[:, ci], [2.5, 97.5])
            paired_rows.append(["cell", L, M, AUD.SEASONS[M - 1], comp, a, b, block, draws, seed,
                                dr, rl, rh, float(pt_ma[ci] - pt_mb[ci]), float(ml), float(mh)])
        dr4, rl4, rh4 = AUD.r_interval(float(pt_ra.mean() - pt_rb.mean()), (ra - rb).mean(axis=1), blank_point_on_nan_draw=True)
        ml4, mh4 = np.percentile((ma - mb).mean(axis=1), [2.5, 97.5])
        paired_rows.append(["mean4", "", "", "MEAN4", comp, a, b, block, draws, seed,
                            dr4, rl4, rh4, float(pt_ma.mean() - pt_mb.mean()), float(ml4), float(mh4)])
    _write_csv(scores_dir / "paired.csv", AUD.SIZE_PAIRED_HEADER, paired_rows)

    def _dstats(vec: np.ndarray) -> Tuple[int, List[float]]:
        v = np.asarray(vec, dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 0, [float("nan")] * 11
        return int(v.size), [float(v.mean()), float(v.std(ddof=0))] + [float(q) for q in np.percentile(v, AUD.TRIPLET_PCTS)]

    combos = np.array(list(itertools.combinations(range(len(AUD.SIZE_SEEDS)), 3)), dtype=np.intp)
    n_trip = int(combos.shape[0])
    triplet_rows: List[List[Any]] = []
    for st, stage_arr in (("ft08", ft08), ("ft24", ft24)):
        r_all = np.empty((len(AUD.SIZE_CELLS), n_trip), dtype=np.float64)
        m_all = np.empty((len(AUD.SIZE_CELLS), n_trip), dtype=np.float64)
        for ci, (L, M) in enumerate(AUD.SIZE_CELLS):
            arr = stage_arr[ci]
            r_all[ci], m_all[ci] = AUD.cell_metrics((arr[combos[:, 0]] + arr[combos[:, 1]] + arr[combos[:, 2]]) / 3.0, truth4[ci])
            n_vr, r_st = _dstats(r_all[ci])
            _, m_st = _dstats(m_all[ci])
            triplet_rows.append(["cell", L, M, AUD.SEASONS[M - 1], st, AUD.TRIPLET_DIST_KIND, n_trip, n_vr, float(r_all[ci, 0])]
                                + r_st + [float(m_all[ci, 0])] + m_st)
        r4, m4 = r_all.mean(axis=0), m_all.mean(axis=0)
        n_vr4, r_st4 = _dstats(r4)
        _, m_st4 = _dstats(m4)
        triplet_rows.append(["mean4", "", "", "MEAN4", st, AUD.TRIPLET_DIST_KIND, n_trip, n_vr4, float(r4[0])]
                            + r_st4 + [float(m4[0])] + m_st4)
    _write_csv(scores_dir / "triplets.csv", AUD.SIZE_TRIPLETS_HEADER, triplet_rows)


def _build_size_fixture(
    base: Path,
    draws: int,
    rng_seed: int,
    *,
    custom_ft08: Optional[Dict[int, np.ndarray]] = None,
    custom_ft24: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    rng = np.random.RandomState(rng_seed)
    runs_root, scores_dir, grid_path = base / "runs", base / "scores", base / "grid.npz"
    runs_root.mkdir(parents=True, exist_ok=True)
    g_truth, g_ham = _make_grid_file(grid_path, rng)
    n_c, n_s = len(AUD.SIZE_CELLS), len(AUD.SIZE_SEEDS)
    truth4 = np.empty((n_c, 34), dtype=np.float64)
    ham4 = np.empty((n_c, 34), dtype=np.float64)
    ft08 = np.empty((n_c, n_s, 34), dtype=np.float64)
    ft24 = np.empty((n_c, n_s, 34), dtype=np.float64)
    years32 = np.arange(1984, 2018, dtype=np.int32)

    for ci, (L, M) in enumerate(AUD.SIZE_CELLS):
        truth4[ci] = g_truth[L - 1, M - 1]
        ham4[ci] = g_ham[L - 1, M - 1]
        for si, S in enumerate(AUD.SIZE_SEEDS):
            p08 = np.array(custom_ft08[ci], dtype=np.float64, copy=True) if (custom_ft08 and ci in custom_ft08) else (0.55 * truth4[ci] + rng.normal(0.0, 0.65, size=34))
            p24 = np.array(custom_ft24[ci], dtype=np.float64, copy=True) if (custom_ft24 and ci in custom_ft24) else (0.72 * truth4[ci] + rng.normal(0.0, 0.50, size=34))
            ft08[ci, si], ft24[ci, si] = p08, p24
            tdir = runs_root / f"L{L:02d}-M{M:02d}-S{S}"
            tdir.mkdir(parents=True, exist_ok=True)
            np.savez(str(tdir / "predictions.npz"), years=years32, truth=truth4[ci], ft08=p08, ft24=p24)

    _write_size_scores(scores_dir, truth4, ham4, ft08, ft24, draws=draws)
    return {"runs_root": runs_root, "grid_path": grid_path, "scores_dir": scores_dir,
            "truth4": truth4, "ham4": ham4, "ft08": ft08, "ft24": ft24}


# --------------------------------------------------------------------------- test suite
@unittest.skipIf(np is None, "numpy is not installed")
class TestAuditBudgetStats(unittest.TestCase):
    def test_01_circular_block_rng(self) -> None:
        """Exact circular block RNG sequence for n=34 and n=100, draws=10000, seed=20261225."""
        for n in (34, 100):
            idx = AUD.circular_block_indices(n, 3, 10000, 20261225)
            idx2 = AUD.circular_block_indices(n, 3, 10000, 20261225)
            self.assertEqual(idx.shape, (10000, n))
            self.assertEqual(idx.dtype, np.intp)
            self.assertTrue(np.array_equal(idx, idx2))
            self.assertGreaterEqual(int(idx.min()), 0)
            self.assertLess(int(idx.max()), n)

            rng = np.random.RandomState([20261225, 3])
            n_blocks = -(-n // 3)
            starts = rng.randint(0, n, size=(10000, n_blocks))
            ref = ((starts[:, :, None] + np.arange(3)[None, None, :]) % n).reshape(10000, n_blocks * 3)[:, :n].astype(np.intp)
            self.assertTrue(np.array_equal(idx, ref))

            # Verify contiguous circular wrap-around within every full 3-year block.
            full_blocks = n // 3
            for b in range(full_blocks):
                c0 = idx[:, 3 * b]
                self.assertTrue(np.array_equal(idx[:, 3 * b + 1], (c0 + 1) % n))
                self.assertTrue(np.array_equal(idx[:, 3 * b + 2], (c0 + 2) % n))
            self.assertTrue(bool(((idx[:, 0] == n - 1) & (idx[:, 1] == 0)).any()))

        # Synchronized across cells: 2-cell direct bootstrap equals 2 separate 1-cell calls.
        rng = np.random.RandomState(11)
        idx34 = AUD.circular_block_indices(34, 3, 100, 20261225)
        p = rng.normal(size=(2, 34))
        t = rng.normal(size=(2, 34))
        r_both, m_both = AUD.direct_boot_metrics(p, t, idx34, chunk=37)
        for c in range(2):
            r_one, m_one = AUD.direct_boot_metrics(p[c:c + 1], t[c:c + 1], idx34, chunk=37)
            # Allow tiny floating-point reduction differences across array memory layouts.
            np.testing.assert_allclose(r_both[:, c], r_one[:, 0], atol=2e-14, rtol=0)
            np.testing.assert_allclose(m_both[:, c], m_one[:, 0], atol=2e-14, rtol=0)

        for bad in ((34, 0, 10, 1), (34, 35, 10, 1), (34, 3, 0, 1), (34, 3, 10, -1), (34, True, 10, 1)):
            with self.assertRaises(ValueError):
                AUD.circular_block_indices(*bad)

    def test_02_direct_boot_vs_moments(self) -> None:
        """Direct chunked bootstrap matches independent moment-matrix reference & edge cases."""
        rng = np.random.RandomState(22)
        idx = AUD.circular_block_indices(34, 3, 600, 20261225)
        truth = rng.normal(0.0, 1.0, size=(6, 34))
        pred = 0.65 * truth + rng.normal(0.0, 0.5, size=(6, 34))

        r_dir, m_dir = AUD.direct_boot_metrics(pred, truth, idx, chunk=73)
        r_one, m_one = AUD.direct_boot_metrics(pred, truth, idx, chunk=600)
        r_ref, m_ref = _moment_boot_ref(pred, truth, idx)
        self.assertTrue(np.array_equal(r_dir, r_one))
        self.assertTrue(np.array_equal(m_dir, m_one))
        self.assertLess(float(np.max(np.abs(r_dir - r_ref))), 1e-12)
        self.assertLess(float(np.max(np.abs(m_dir - m_ref))), 1e-12)

        # Subset-constant prediction: finite full-series r, NaN on all-constant draws, finite RMSE everywhere.
        p_sub = np.zeros((1, 34), dtype=np.float64)
        p_sub[0, -1] = 3.0
        t_sub = truth[0:1]
        r_pt, _ = AUD.cell_metrics(p_sub, t_sub)
        self.assertTrue(math.isfinite(float(r_pt[0])))
        rs_dir, ms_dir = AUD.direct_boot_metrics(p_sub, t_sub, idx, chunk=73)
        rs_ref, ms_ref = _moment_boot_ref(p_sub, t_sub, idx)
        self.assertTrue(bool(np.isnan(rs_dir).any()))
        self.assertTrue(np.array_equal(np.isnan(rs_dir), np.isnan(rs_ref)))
        fin = ~np.isnan(rs_dir)
        self.assertTrue(bool(fin.any()))
        self.assertLess(float(np.max(np.abs(rs_dir[fin] - rs_ref[fin]))), 1e-12)
        self.assertTrue(bool(np.isfinite(ms_dir).all()))
        self.assertLess(float(np.max(np.abs(ms_dir - ms_ref))), 1e-12)

        # Zero-variance truth must raise in both cell_metrics and direct_boot_metrics.
        with self.assertRaises(ValueError):
            AUD.cell_metrics(pred[0], np.full(34, 1.25))
        t_bad = np.zeros((1, 34), dtype=np.float64)
        t_bad[0, -1] = 3.0
        with self.assertRaises(ValueError):
            AUD.direct_boot_metrics(pred[0:1], t_bad, idx, chunk=73)

    def test_03_seed_averaging_order(self) -> None:
        """Auditor requires mean(seeds) -> cell metric -> mean(cells) and rejects per-seed metric mean."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            leads, months, draws = (3, 15), (1,), 80
            rng = np.random.RandomState(33)
            runs_root, grid_path = base / "runs", base / "grid.npz"
            runs_root.mkdir()
            g_truth, g_ham = _make_grid_file(grid_path, rng)
            idx_lm = np.ix_([L - 1 for L in leads], [M - 1 for M in months])
            truth, ham = g_truth[idx_lm], g_ham[idx_lm]

            n_v, n_l, n_m, n_s = len(AUD.CONTROL_VARIANTS), len(leads), len(months), len(AUD.CONTROL_SEEDS)
            pre_s = np.empty((n_v, n_l, n_m, n_s, 34), dtype=np.float64)
            post_s = np.empty((n_v, n_l, n_m, n_s, 34), dtype=np.float64)
            s_truth = np.empty((n_l, n_m, 100), dtype=np.float64)
            s24_s = np.empty((n_v, n_l, n_m, n_s, 100), dtype=np.float64)
            s08_s = np.empty((n_v, n_l, n_m, n_s, 100), dtype=np.float64)
            st32 = rng.normal(0.0, 1.0, size=100).astype(np.float32)
            ep_arr, sr_arr = np.array([4, 8, 12, 16, 20, 24], dtype=np.int32), np.arange(100, dtype=np.int32)

            for vi, v in enumerate(AUD.CONTROL_VARIANTS):
                for li, L in enumerate(leads):
                    for mi, M in enumerate(months):
                        t_vec = truth[li, mi]
                        s_truth[li, mi] = st32.astype(np.float64)
                        noise = rng.normal(0.0, 1.5, size=34)
                        # Cancelling +/- noise across seeds makes mean(seeds) far better than mean(metrics).
                        seed_offsets = (noise, -noise, 0.1 * rng.normal(0.0, 1.0, size=34))
                        for si, S in enumerate(AUD.CONTROL_SEEDS):
                            tdir = runs_root / v / f"L{L:02d}-M{M:02d}-S{S:02d}"
                            tdir.mkdir(parents=True)
                            p_pre = 0.5 * t_vec + rng.normal(0.0, 0.4, size=34)
                            p_post = 0.8 * t_vec + seed_offsets[si]
                            pre_s[vi, li, mi, si], post_s[vi, li, mi, si] = p_pre, p_post
                            lines = ["year,truth,pre,post"] + [
                                f"{y},{repr(float(tv))},{repr(float(pr))},{repr(float(po))}"
                                for y, tv, pr, po in zip(AUD.YEARS, t_vec, p_pre, p_post)
                            ]
                            (tdir / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
                            sp32 = (0.5 * st32[None, :] + rng.normal(0.0, 0.4, size=(6, 100))).astype(np.float32)
                            np.savez(str(tdir / "pretrain_curves.npz"), epochs=ep_arr, soda_rows=sr_arr, soda_truth=st32, soda_pred=sp32)
                            s24_s[vi, li, mi, si], s08_s[vi, li, mi, si] = sp32[5].astype(np.float64), sp32[1].astype(np.float64)

            # Confirm the two averaging orders genuinely differ by >> 1e-3.
            _, m_mean_first = AUD.cell_metrics(post_s[0].mean(axis=2), truth)
            _, m_per_seed = AUD.cell_metrics(post_s[0], np.broadcast_to(truth[:, :, None, :], post_s[0].shape))
            self.assertGreater(float(abs(m_mean_first.mean() - m_per_seed.mean())), 0.1)

            good_dir, bad_dir = base / "scores_good", base / "scores_bad"
            _write_controls_scores(good_dir, truth, ham, pre_s, post_s, s_truth, s24_s, s08_s, leads, months, draws, wrong_seed_order=False)
            _write_controls_scores(bad_dir, truth, ham, pre_s, post_s, s_truth, s24_s, s08_s, leads, months, draws, wrong_seed_order=True)
            res = AUD.audit_controls(runs_root, grid_path, good_dir, leads=leads, months=months, draws=draws)
            self.assertEqual(res["tasks"], 30)
            with self.assertRaises(ValueError):
                AUD.audit_controls(runs_root, grid_path, bad_dir, leads=leads, months=months, draws=draws)

    def test_04_controls_end_to_end_and_faults(self) -> None:
        """Full 1,260-task controls CLI PASS + geometry checks + all-9-scopes fault injections."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Part A: Full 1,260-task geometry + CLI PASS (ignoring smoke/ and logs/ directories).
            full = _build_controls_fixture(base / "full", AUD.CONTROL_LEADS, AUD.CONTROL_MONTHS, draws=50, rng_seed=44)
            (full["runs_root"] / "smoke").mkdir()
            (full["runs_root"] / "logs").mkdir()
            before_scores = sorted(p.name for p in full["scores_dir"].iterdir())
            rc, out, err = _run_cli([
                "--kind", "controls", "--runs-root", str(full["runs_root"]),
                "--grid", str(full["grid_path"]), "--scores", str(full["scores_dir"]), "--draws", "50",
            ])
            self.assertEqual(rc, 0, msg=f"CLI failed: {err}")
            self.assertTrue(out.startswith("PASS controls"), msg=out)
            self.assertIn("tasks=1260", out)
            self.assertIn("paired_rows=99", out)
            self.assertIn("soda_drift_rows=45", out)
            self.assertEqual(err, "")
            self.assertEqual(sorted(p.name for p in full["scores_dir"].iterdir()), before_scores)

            # Geometry faults on full 1,260-task layout (fast: fails in directory listing).
            victim = full["runs_root"] / "fno_tf" / "L23-M12-S44"
            parked = base / "parked_task"
            victim.rename(parked)
            rc_miss, _, err_miss = _run_cli([
                "--kind", "controls", "--runs-root", str(full["runs_root"]),
                "--grid", str(full["grid_path"]), "--scores", str(full["scores_dir"]), "--draws", "50",
            ])
            self.assertEqual(rc_miss, 1)
            self.assertTrue(err_miss.startswith("FAIL:"))
            parked.rename(victim)

            extra_dir = full["runs_root"] / "ham30" / "L02-M01-S42"
            extra_dir.mkdir()
            rc_extra, _, err_extra = _run_cli([
                "--kind", "controls", "--runs-root", str(full["runs_root"]),
                "--grid", str(full["grid_path"]), "--scores", str(full["scores_dir"]), "--draws", "50",
            ])
            self.assertEqual(rc_extra, 1)
            self.assertTrue(err_extra.startswith("FAIL:"))
            extra_dir.rmdir()

            # A regular file named "smoke" (not a directory) must NOT be ignored.
            (full["runs_root"] / "smoke").rmdir()
            (full["runs_root"] / "smoke").write_text("not a dir", encoding="utf-8")
            rc_file, _, err_file = _run_cli([
                "--kind", "controls", "--runs-root", str(full["runs_root"]),
                "--grid", str(full["grid_path"]), "--scores", str(full["scores_dir"]), "--draws", "50",
            ])
            self.assertEqual(rc_file, 1)
            self.assertTrue(err_file.startswith("FAIL:"))

            # Part B: Compact all-9-scopes fixture (7 leads x 1 month = 105 tasks, 99 paired, 45 drift).
            sub_leads, sub_months, draws = AUD.CONTROL_LEADS, (1,), 100
            fx = _build_controls_fixture(base / "sub", sub_leads, sub_months, draws=draws, rng_seed=45)
            res = AUD.audit_controls(fx["runs_root"], fx["grid_path"], fx["scores_dir"], leads=sub_leads, months=sub_months, draws=draws)
            self.assertEqual((res["tasks"], res["paired_rows"], res["soda_drift_rows"]), (105, 99, 45))

            def _check_fault(fname: str, mut: Callable[[List[str], List[List[str]]], None], should_pass: bool = False) -> None:
                mut_dir = _copy_and_mutate_scores(fx["scores_dir"], base / "mut_scores", fname, mut)
                if should_pass:
                    AUD.audit_controls(fx["runs_root"], fx["grid_path"], mut_dir, leads=sub_leads, months=sub_months, draws=draws)
                else:
                    with self.assertRaises(ValueError):
                        AUD.audit_controls(fx["runs_root"], fx["grid_path"], mut_dir, leads=sub_leads, months=sub_months, draws=draws)

            # Sign/direction flip (a-b vs b-a) on paired.csv and soda_drift.csv.
            def _flip_sign(hdr: List[str], body: List[List[str]]) -> None:
                jd, jl, jh = hdr.index("delta_rmse"), hdr.index("rmse_low"), hdr.index("rmse_high")
                d0, lo0, hi0 = float(body[0][jd]), float(body[0][jl]), float(body[0][jh])
                body[0][jd], body[0][jl], body[0][jh] = repr(-d0), repr(-hi0), repr(-lo0)

            _check_fault("paired.csv", _flip_sign)
            _check_fault("soda_drift.csv", _flip_sign)

            # Column swap (delta_rmse <-> delta_r).
            def _swap_cols(hdr: List[str], body: List[List[str]]) -> None:
                j1, j2 = hdr.index("delta_rmse"), hdr.index("delta_r")
                body[0][j1], body[0][j2] = body[0][j2], body[0][j1]

            _check_fault("paired.csv", _swap_cols)

            # Tolerance boundary checks: point tol 1e-8, CI tol 1e-7.
            def _bump(col: str, delta: float) -> Callable[[List[str], List[List[str]]], None]:
                def _fn(hdr: List[str], body: List[List[str]]) -> None:
                    j = hdr.index(col)
                    body[0][j] = repr(float(body[0][j]) + delta)
                return _fn

            _check_fault("paired.csv", _bump("delta_rmse", 5e-9), should_pass=True)
            _check_fault("paired.csv", _bump("delta_rmse", 2e-8), should_pass=False)
            _check_fault("paired.csv", _bump("rmse_low", 5e-8), should_pass=True)
            _check_fault("paired.csv", _bump("rmse_low", 2e-7), should_pass=False)

            # Missing, duplicate, and extra rows.
            _check_fault("paired.csv", lambda h, b: b.pop())
            _check_fault("soda_drift.csv", lambda h, b: b.pop())
            _check_fault("paired.csv", lambda h, b: b.append(list(b[0])))
            _check_fault("paired.csv", lambda h, b: b.append(["EXTRA_SCOPE"] + b[0][1:]))

            # Truth mismatch vs grid.npz (> 1e-6).
            pcsv = fx["runs_root"] / "ham30" / "L03-M01-S42" / "predictions.csv"
            orig_csv = pcsv.read_text(encoding="utf-8")
            rows_p = list(csv.reader(io.StringIO(orig_csv)))
            rows_p[1][1] = repr(float(rows_p[1][1]) + 5e-6)
            _write_csv(pcsv, rows_p[0], rows_p[1:])
            with self.assertRaises(ValueError):
                AUD.audit_controls(fx["runs_root"], fx["grid_path"], fx["scores_dir"], leads=sub_leads, months=sub_months, draws=draws)
            pcsv.write_text(orig_csv, encoding="utf-8")

            # soda_truth mismatch across tasks with same month (> 1e-6).
            cnpz = fx["runs_root"] / "ham30" / "L03-M01-S42" / "pretrain_curves.npz"
            orig_npz = cnpz.read_bytes()
            with np.load(io.BytesIO(orig_npz), allow_pickle=False) as z:
                bad_st = z["soda_truth"].copy()
                bad_st[0] += np.float32(1e-4)
                np.savez(str(cnpz), epochs=z["epochs"], soda_rows=z["soda_rows"], soda_truth=bad_st, soda_pred=z["soda_pred"])
            with self.assertRaises(ValueError):
                AUD.audit_controls(fx["runs_root"], fx["grid_path"], fx["scores_dir"], leads=sub_leads, months=sub_months, draws=draws)
            cnpz.write_bytes(orig_npz)

    def test_05_size_end_to_end_and_faults(self) -> None:
        """Full 160-task size CLI PASS (draws=10000, 9,880 triplets) + fault injections."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fx = _build_size_fixture(base / "full", draws=10000, rng_seed=55)
            (fx["runs_root"] / "logs").mkdir()
            (fx["runs_root"] / "smoke").mkdir()
            before_scores = sorted(p.name for p in fx["scores_dir"].iterdir())

            # Default CLI invocation (draws=10000, block=3, seed=20261225).
            rc, out, err = _run_cli([
                "--kind", "size", "--runs-root", str(fx["runs_root"]),
                "--grid", str(fx["grid_path"]), "--scores", str(fx["scores_dir"]),
            ])
            self.assertEqual(rc, 0, msg=f"CLI failed: {err}")
            self.assertTrue(out.startswith("PASS size"), msg=out)
            self.assertIn("tasks=160", out)
            self.assertIn("paired_rows=20", out)
            self.assertIn("triplets_rows=10", out)
            self.assertEqual(err, "")
            self.assertEqual(sorted(p.name for p in fx["scores_dir"].iterdir()), before_scores)

            # Reuse same 160 runs with draws=200 for rapid fault injection checks.
            draws_fast = 200
            scores_fast = base / "scores_fast"
            _write_size_scores(scores_fast, fx["truth4"], fx["ham4"], fx["ft08"], fx["ft24"], draws=draws_fast)
            AUD.audit_size(fx["runs_root"], fx["grid_path"], scores_fast, draws=draws_fast)

            def _check_fault(fname: str, mut: Callable[[List[str], List[List[str]]], None]) -> None:
                mut_dir = _copy_and_mutate_scores(scores_fast, base / "mut_size", fname, mut)
                with self.assertRaises(ValueError):
                    AUD.audit_size(fx["runs_root"], fx["grid_path"], mut_dir, draws=draws_fast)

            # 1. Wrong distribution_kind.
            def _bad_dkind(h: List[str], b: List[List[str]]) -> None:
                b[0][h.index("distribution_kind")] = "time_bootstrap_ci"

            _check_fault("triplets.csv", _bad_dkind)

            # 2. Substituting time-resampling bootstrap CI of fixed3 into triplets.csv.
            idx_t = AUD.circular_block_indices(34, 3, draws_fast, 20261225)
            fixed3_ft08 = fx["ft08"][:, :3, :].mean(axis=1)
            r_boot_f3, _ = AUD.direct_boot_metrics(fixed3_ft08, fx["truth4"], idx_t, chunk=100)
            tb_lo, tb_hi = np.percentile(r_boot_f3[:, 0], [2.5, 97.5])

            def _sub_time_ci(h: List[str], b: List[List[str]]) -> None:
                j_lo, j_hi = h.index("r_q025"), h.index("r_q975")
                # Explicitly confirm member-combination quantiles != time-resampling CI.
                self.assertGreater(max(abs(float(b[0][j_lo]) - tb_lo), abs(float(b[0][j_hi]) - tb_hi)), 1e-4)
                b[0][j_lo], b[0][j_hi] = repr(float(tb_lo)), repr(float(tb_hi))

            _check_fault("triplets.csv", _sub_time_ci)

            # 3. Direction/column perturbation in paired.csv and tolerance breach in triplets.csv.
            def _flip_paired(h: List[str], b: List[List[str]]) -> None:
                jd, jl, jh = h.index("delta_r"), h.index("r_low"), h.index("r_high")
                d0, lo0, hi0 = float(b[0][jd]), float(b[0][jl]), float(b[0][jh])
                b[0][jd], b[0][jl], b[0][jh] = repr(-d0), repr(-hi0), repr(-lo0)

            _check_fault("paired.csv", _flip_paired)
            _check_fault("triplets.csv", lambda h, b: b[0].__setitem__(h.index("r_mean"), repr(float(b[0][h.index("r_mean")]) + 2e-8)))
            _check_fault("triplets.csv", lambda h, b: b[0].__setitem__(h.index("rmse_q95"), repr(float(b[0][h.index("rmse_q95")]) + 2e-7)))

            # 4. Missing & duplicate rows in paired.csv and triplets.csv.
            _check_fault("paired.csv", lambda h, b: b.pop())
            _check_fault("paired.csv", lambda h, b: b.append(list(b[0])))
            _check_fault("triplets.csv", lambda h, b: b.pop())
            _check_fault("triplets.csv", lambda h, b: b.append(list(b[0])))

            # 5. Missing task dir.
            victim = fx["runs_root"] / "L21-M12-S81"
            parked = base / "parked_size_task"
            victim.rename(parked)
            with self.assertRaises(ValueError):
                AUD.audit_size(fx["runs_root"], fx["grid_path"], scores_fast, draws=draws_fast)
            parked.rename(victim)

    def test_06_blank_and_undefined_r_semantics(self) -> None:
        """Verify controls vs size blank/NaN semantics on constant and subset-constant predictions."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            const_vec = np.full(34, 0.25, dtype=np.float64)
            sub_const = np.zeros(34, dtype=np.float64)
            sub_const[-1] = 3.0

            # Part A: Controls (blank_point_on_nan_draw=False).
            leads, months, draws = (3, 15), (1,), 120
            fx_c = _build_controls_fixture(
                base / "ctrl", leads, months, draws=draws, rng_seed=66,
                custom_post={("ham30", 3, 1): const_vec, ("cnn_tf", 3, 1): sub_const},
            )
            AUD.audit_controls(fx_c["runs_root"], fx_c["grid_path"], fx_c["scores_dir"], leads=leads, months=months, draws=draws)
            c_rows = AUD.read_csv_keyed(fx_c["scores_dir"] / "paired.csv", AUD.CONTROL_PAIRED_HEADER, ("scope", "a", "b"))
            # Constant pred -> all 3 blank; RMSE finite.
            r_const = c_rows[("L03", "ham30_post", "fno_tf_post")]
            self.assertEqual((r_const["delta_r"], r_const["r_low"], r_const["r_high"]), ("", "", ""))
            self.assertTrue(math.isfinite(float(r_const["delta_rmse"])))
            # Subset-constant pred -> finite delta_r, blank r_low/r_high!
            r_sub = c_rows[("L03", "cnn_tf_post", "fno_tf_post")]
            self.assertTrue(r_sub["delta_r"] != "" and math.isfinite(float(r_sub["delta_r"])))
            self.assertEqual((r_sub["r_low"], r_sub["r_high"]), ("", ""))

            def _ctrl_fault(mut: Callable[[List[str], List[List[str]]], None]) -> None:
                m_dir = _copy_and_mutate_scores(fx_c["scores_dir"], base / "mut_c", "paired.csv", mut)
                with self.assertRaises(ValueError):
                    AUD.audit_controls(fx_c["runs_root"], fx_c["grid_path"], m_dir, leads=leads, months=months, draws=draws)

            def _set_cell(scope: str, a: str, col: str, val: str) -> Callable[[List[str], List[List[str]]], None]:
                def _fn(h: List[str], b: List[List[str]]) -> None:
                    js, ja, jc = h.index("scope"), h.index("a"), h.index(col)
                    for row in b:
                        if row[js] == scope and row[ja] == a:
                            row[jc] = val
                            return
                    raise AssertionError("target row not found")
                return _fn

            _ctrl_fault(_set_cell("L03", "cnn_tf_post", "delta_r", ""))      # unexpected blank on finite point
            _ctrl_fault(_set_cell("L03", "cnn_tf_post", "r_low", "0.0"))     # unexpected number where blank required
            _ctrl_fault(_set_cell("L03", "ham30_post", "delta_r", "nan"))    # literal "nan" forbidden
            _ctrl_fault(_set_cell("L03", "ham30_post", "r_low", "inf"))      # literal "inf" forbidden
            _ctrl_fault(_set_cell("L03", "ham30_post", "r_high", "-inf"))    # literal "-inf" forbidden
            _ctrl_fault(_set_cell("L03", "ham30_post", "delta_rmse", ""))    # RMSE never blank

            # Part B: Size (blank_point_on_nan_draw=True + n_valid_r == 0 in triplets.csv).
            fx_s = _build_size_fixture(
                base / "size", draws=draws, rng_seed=67,
                custom_ft08={0: const_vec},
                custom_ft24={1: sub_const},
            )
            AUD.audit_size(fx_s["runs_root"], fx_s["grid_path"], fx_s["scores_dir"], draws=draws)
            sp_rows = AUD.read_csv_keyed(fx_s["scores_dir"] / "paired.csv", AUD.SIZE_PAIRED_HEADER, ("scope", "lead", "month", "comparison"))
            # Constant pred (cell 0 = L15, M4, ft08) -> all 3 blank.
            s_const = sp_rows[("cell", "15", "4", "ft08_n40_minus_ft24_n40")]
            self.assertEqual((s_const["delta_r"], s_const["r_low"], s_const["r_high"]), ("", "", ""))
            # Subset-constant pred (cell 1 = L15, M12, ft24) -> ALL 3 blank in size semantics!
            s_sub = sp_rows[("cell", "15", "12", "ft24_n40_minus_ham")]
            self.assertEqual((s_sub["delta_r"], s_sub["r_low"], s_sub["r_high"]), ("", "", ""))
            self.assertTrue(math.isfinite(float(s_sub["delta_rmse"])))

            # Triplets n_valid_r == 0 on cell 0 (L15, M4, ft08): all r_* blank, all rmse_* finite.
            tr_rows = AUD.read_csv_keyed(fx_s["scores_dir"] / "triplets.csv", AUD.SIZE_TRIPLETS_HEADER, ("scope", "lead", "month", "stage"))
            tr0 = tr_rows[("cell", "15", "4", "ft08")]
            self.assertEqual(tr0["n_valid_r"], "0")
            for col in ("fixed3_r", "r_mean", "r_sd") + tuple(f"r_{s}" for s in AUD.TRIPLET_Q_SUFFIXES):
                self.assertEqual(tr0[col], "")
            for col in ("fixed3_rmse", "rmse_mean", "rmse_sd") + tuple(f"rmse_{s}" for s in AUD.TRIPLET_Q_SUFFIXES):
                self.assertTrue(tr0[col] != "" and math.isfinite(float(tr0[col])))

            def _size_fault(fname: str, mut: Callable[[List[str], List[List[str]]], None]) -> None:
                m_dir = _copy_and_mutate_scores(fx_s["scores_dir"], base / "mut_s", fname, mut)
                with self.assertRaises(ValueError):
                    AUD.audit_size(fx_s["runs_root"], fx_s["grid_path"], m_dir, draws=draws)

            # Putting finite delta_r on subset-constant row in size/paired.csv must FAIL.
            def _unblank_size_sub(h: List[str], b: List[List[str]]) -> None:
                for row in b:
                    if row[0] == "cell" and row[1] == "15" and row[2] == "12" and row[4] == "ft24_n40_minus_ham":
                        row[h.index("delta_r")] = "0.123"
                        return
                raise AssertionError("target row not found")

            _size_fault("paired.csv", _unblank_size_sub)
            _size_fault("triplets.csv", lambda h, b: b[0].__setitem__(h.index("r_mean"), "0.0"))
            _size_fault("triplets.csv", lambda h, b: b[0].__setitem__(h.index("r_q50"), "nan"))
            _size_fault("triplets.csv", lambda h, b: b[0].__setitem__(h.index("rmse_mean"), ""))
            _size_fault("triplets.csv", lambda h, b: b[0].__setitem__(h.index("n_valid_r"), "1"))

    def test_07_independence_and_hygiene(self) -> None:
        """AST check confirming zero project imports and no personal/local paths."""
        forbidden = {"scripts", "models", "replication", "indices", "validation"}
        allowed_auditor_stdlib = {
            "__future__", "argparse", "csv", "itertools", "math", "pathlib", "sys", "typing", "zipfile",
        }
        test_path = Path(__file__).resolve()
        for path in (AUDITOR_PATH, test_path):
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            imported: List[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.append(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, msg=f"relative imports are not allowed in {path.name}")
                    if node.module:
                        imported.append(node.module.split(".")[0])
            self.assertTrue(imported, msg=f"no imports parsed from {path.name}")
            self.assertFalse(set(imported) & forbidden, msg=f"forbidden imports in {path.name}: {set(imported) & forbidden}")
            if path == AUDITOR_PATH:
                self.assertTrue(set(imported) <= (allowed_auditor_stdlib | {"numpy"}), msg=f"unexpected imports: {set(imported)}")

        drive_pat = re.compile(r"[A-Za-z]:[\\/]")
        for path in (AUDITOR_PATH, test_path):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(drive_pat.search(text), msg=f"drive path found in {path.name}")
            self.assertNotIn("/Users" + "/", text, msg=f"user path found in {path.name}")
            self.assertNotIn("/home" + "/", text, msg=f"home path found in {path.name}")


if __name__ == "__main__":
    unittest.main()
