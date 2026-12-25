"""Unit tests for scripts/season_bands.py (stdlib-only at import time)."""

import contextlib
import csv
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

np = None
sb = None
sg = None


def setUpModule():
    global np, sb, sg
    from scripts import season_bands as _sb

    try:
        import numpy as _np

        _sg = _sb._score_grid()
        _sb._grid_aux()
    except ImportError as exc:
        missing = getattr(exc, "name", None) or ""
        top = missing.split(".")[0]
        if top in ("numpy", "scipy"):
            raise unittest.SkipTest("Optional dependency unavailable: %s" % exc)
        raise
    np = _np
    sb = _sb
    sg = _sg


def _make_exact_grid():
    """Deterministic grid with exact closed-form metrics on every cell."""
    pattern = np.tile(np.array([-1.0, 1.0], dtype=np.float64), sb.N_YEARS // 2)
    truth = np.broadcast_to(pattern[None, None, :], sb.GRID_SHAPE).copy()
    li = np.arange(sb.N_LEADS, dtype=np.float64)[:, None, None]
    k = np.arange(sb.N_MONTHS, dtype=np.float64)[None, :, None]
    shift = 0.1 + 0.01 * li + 0.001 * k
    return {
        "truth": truth,
        "post": truth + shift,          # r=1, rmse=mae=bias=shift, sd_ratio=1
        "ham": 0.5 * truth + 0.2,       # r=1, rmse=sqrt(0.29), mae=0.5, bias=0.2, sd_ratio=0.5
        "pre": -truth,                  # r=-1, rmse=2, mae=2, bias=0, sd_ratio=1
        "scratch": 2.0 * truth,         # r=1, rmse=1, mae=1, bias=0, sd_ratio=2
        "persistence": truth + 0.5,     # r=1, rmse=0.5, mae=0.5, bias=0.5, sd_ratio=1
    }


def _make_exact_atm(grid, offsets=None):
    """Atmosphere dict aligned with grid['truth'] and grid['post'] on 2000..2017."""
    truth_eval = grid["truth"][:, :, sb.EVAL_OFFSET:].copy()
    post_eval = grid["post"][:, :, sb.EVAL_OFFSET:].copy()
    if offsets is None:
        offsets = [0.0, 0.05, 0.02, -0.04, 0.03, 0.06, -0.01, 0.10, 0.04]
    pred = np.empty(sb.PRED_SHAPE, dtype=np.float64)
    for e, off in enumerate(offsets):
        pred[:, :, e, :] = post_eval + off
    avail = np.ones(sb.AVAIL_SHAPE, dtype=bool)
    return {
        "truth": truth_eval,
        "pred": pred,
        "avail": avail,
        "eval_years": np.asarray(sb.EVAL_YEARS, dtype=np.int64),
        "experiments": np.asarray(sb.EXP_NAMES),
    }


def _write_npz(path, payload):
    with Path(path).open("wb") as fh:
        np.savez(fh, **payload)


def _read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _as_dict_rows(header, body):
    return [dict(zip(header, row)) for row in body]


def _make_varying_grid(seed=20250101):
    rng = np.random.RandomState(seed)
    truth = rng.normal(0.0, 1.0, size=sb.GRID_SHAPE)
    return {
        "truth": truth,
        "post": truth + rng.normal(0.0, 0.45, size=sb.GRID_SHAPE),
        "ham": truth + rng.normal(0.05, 0.65, size=sb.GRID_SHAPE),
        "pre": truth + rng.normal(-0.05, 0.70, size=sb.GRID_SHAPE),
        "scratch": truth + rng.normal(0.0, 0.80, size=sb.GRID_SHAPE),
        "persistence": np.roll(truth, 1, axis=2),
    }


def _brute_r_rmse(p_1d, t_1d):
    pd = p_1d - p_1d.mean()
    td = t_1d - t_1d.mean()
    sp = math.sqrt(float((pd * pd).mean()))
    st = math.sqrt(float((td * td).mean()))
    r = float((pd * td).mean() / (sp * st)) if sp > sg.TINY else float("nan")
    rmse = float(math.sqrt(float(((p_1d - t_1d) ** 2).mean())))
    return r, rmse


class TestSeasonBands(unittest.TestCase):
    def test_hand_computed_ground_truth(self):
        grid = _make_exact_grid()
        offsets = [0.0, 0.05, 0.02, -0.04, 0.03, 0.06, -0.01, 0.10, 0.04]
        atm = _make_exact_atm(grid, offsets=offsets)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid_path = root / "grid.npz"
            atm_path = root / "yearly_arrays.npz"
            out_dir = root / "out"
            _write_npz(grid_path, grid)
            _write_npz(atm_path, atm)

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                sb.run(grid_path, atm_path, out_dir, draws=30, seed=7, block_years=3, chunk=11)
            self.assertEqual(stderr.getvalue(), "")

            # seasons.csv checks
            s_hdr, s_body = _read_csv(out_dir / "seasons.csv")
            self.assertEqual(tuple(s_hdr), sb.SEASONS_HEADER)
            self.assertEqual(len(s_body), 325)
            s_map = {(r["band"], r["season"], r["method"]): r for r in _as_dict_rows(s_hdr, s_body)}

            # Band 2-6: indices 1..5 -> mean li = 3.0; season JFM -> k = 0.
            exp_shift_2_6_jfm = 0.1 + 0.01 * 3.0
            row = s_map[("2-6", "JFM", "post")]
            self.assertEqual(row["cells"], "5")
            self.assertEqual(row["n_years"], "34")
            self.assertAlmostEqual(float(row["r"]), 1.0, places=12)
            self.assertAlmostEqual(float(row["rmse"]), exp_shift_2_6_jfm, places=12)
            self.assertAlmostEqual(float(row["mae"]), exp_shift_2_6_jfm, places=12)
            self.assertAlmostEqual(float(row["bias"]), exp_shift_2_6_jfm, places=12)
            self.assertAlmostEqual(float(row["sd_ratio"]), 1.0, places=12)

            ham_rmse = math.sqrt(0.29)
            row_ham = s_map[("7-12", "ALL", "ham")]
            self.assertEqual(row_ham["cells"], "72")
            self.assertAlmostEqual(float(row_ham["r"]), 1.0, places=12)
            self.assertAlmostEqual(float(row_ham["rmse"]), ham_rmse, places=12)
            self.assertAlmostEqual(float(row_ham["mae"]), 0.5, places=12)
            self.assertAlmostEqual(float(row_ham["bias"]), 0.2, places=12)
            self.assertAlmostEqual(float(row_ham["sd_ratio"]), 0.5, places=12)

            row_pre = s_map[("2-23", "ALL", "pre")]
            self.assertEqual(row_pre["cells"], "264")
            self.assertAlmostEqual(float(row_pre["r"]), -1.0, places=12)
            self.assertAlmostEqual(float(row_pre["rmse"]), 2.0, places=12)
            self.assertAlmostEqual(float(row_pre["mae"]), 2.0, places=12)
            self.assertAlmostEqual(float(row_pre["bias"]), 0.0, places=12)
            self.assertAlmostEqual(float(row_pre["sd_ratio"]), 1.0, places=12)

            row_scr = s_map[("13-18", "DJF", "scratch")]
            self.assertEqual(row_scr["cells"], "6")
            self.assertAlmostEqual(float(row_scr["rmse"]), 1.0, places=12)
            self.assertAlmostEqual(float(row_scr["sd_ratio"]), 2.0, places=12)

            row_per = s_map[("19-23", "MAM", "persistence")]
            self.assertEqual(row_per["cells"], "5")
            self.assertAlmostEqual(float(row_per["rmse"]), 0.5, places=12)
            self.assertAlmostEqual(float(row_per["bias"]), 0.5, places=12)

            # season_pairs.csv checks (post vs ham and post vs pre)
            p_hdr, p_body = _read_csv(out_dir / "season_pairs.csv")
            self.assertEqual(tuple(p_hdr), sb.SEASON_PAIRS_HEADER)
            self.assertEqual(len(p_body), 130)
            p_map = {
                (r["band"], r["season"], r["a"], r["b"]): r for r in _as_dict_rows(p_hdr, p_body)
            }
            pr = p_map[("2-6", "JFM", "post", "ham")]
            self.assertEqual(pr["block_years"], "3")
            self.assertEqual(pr["draws"], "30")
            self.assertAlmostEqual(float(pr["delta_r"]), 0.0, places=12)
            expected_delta_rmse = exp_shift_2_6_jfm - ham_rmse
            self.assertLess(expected_delta_rmse, 0.0)
            self.assertAlmostEqual(float(pr["delta_rmse"]), expected_delta_rmse, places=12)

            # post vs pre over 2-23 ALL: mean li = 11.5, mean k = 5.5
            exp_shift_all = 0.1 + 0.01 * 11.5 + 0.001 * 5.5
            pr_all = p_map[("2-23", "ALL", "post", "pre")]
            self.assertEqual(pr_all["cells"], "264")
            self.assertAlmostEqual(float(pr_all["delta_r"]), 2.0, places=12)
            self.assertAlmostEqual(float(pr_all["delta_rmse"]), exp_shift_all - 2.0, places=12)
            for col in (
                "r_sim_half_width", "r_sim_low", "r_sim_high",
                "rmse_sim_half_width", "rmse_sim_low", "rmse_sim_high",
            ):
                self.assertEqual(pr_all[col], "")

            # season_atmosphere.csv checks
            a_hdr, a_body = _read_csv(out_dir / "season_atmosphere.csv")
            self.assertEqual(tuple(a_hdr), sb.SEASON_ATM_HEADER)
            self.assertEqual(len(a_body), 585)
            a_map = {
                (r["band"], r["season"], r["experiment"]): r for r in _as_dict_rows(a_hdr, a_body)
            }
            # Because post - truth = shift > 0 and all (shift + off) > 0, cell RMSE = shift + off.
            raw_rmse_2_6_jfm = exp_shift_2_6_jfm + offsets[0]
            cal_rmse_2_6_jfm = exp_shift_2_6_jfm + offsets[1]
            for e, name in enumerate(sb.EXP_NAMES):
                ar = a_map[("2-6", "JFM", name)]
                self.assertEqual(ar["cells"], "5")
                self.assertEqual(ar["valid_cell_years"], "90")
                self.assertEqual(ar["total_cell_years"], "90")
                self.assertAlmostEqual(float(ar["n_years_mean"]), 18.0, places=12)
                expected_e = exp_shift_2_6_jfm + offsets[e]
                self.assertAlmostEqual(float(ar["rmse"]), expected_e, places=12)
                expected_d_raw = 0.0 if name == "B0_raw" else expected_e - raw_rmse_2_6_jfm
                expected_d_cal = 0.0 if name == "B0_cal" else expected_e - cal_rmse_2_6_jfm
                self.assertAlmostEqual(float(ar["delta_raw"]), expected_d_raw, places=12)
                self.assertAlmostEqual(float(ar["delta_cal"]), expected_d_cal, places=12)

    def test_lead_1_strictly_excluded(self):
        grid_a = _make_varying_grid(seed=101)
        atm_a = _make_exact_atm(grid_a)

        grid_b = {k: v.copy() for k, v in grid_a.items()}
        atm_b = {k: v.copy() for k, v in atm_a.items()}
        # Poison lead 1 (index 0) everywhere while keeping truth/B0_raw aligned.
        grid_b["truth"][0] = 42.0  # constant on lead 1 only
        atm_b["truth"][0] = 42.0
        grid_b["post"][0] += 1234.0
        atm_b["pred"][0, :, 0, :] += 1234.0
        atm_b["pred"][0, :, 1:, :] = -9999.0
        grid_b["pre"][0] = 9999.0
        grid_b["ham"][0] = -8888.0
        grid_b["scratch"][0] = 7777.0
        grid_b["persistence"][0] = -6666.0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_npz(root / "ga.npz", grid_a)
            _write_npz(root / "aa.npz", atm_a)
            _write_npz(root / "gb.npz", grid_b)
            _write_npz(root / "ab.npz", atm_b)
            sb.run(root / "ga.npz", root / "aa.npz", root / "out_a", draws=25, seed=99)
            sb.run(root / "gb.npz", root / "ab.npz", root / "out_b", draws=25, seed=99)
            for fname in sb.OUTPUT_FILES:
                self.assertEqual(
                    (root / "out_a" / fname).read_bytes(),
                    (root / "out_b" / fname).read_bytes(),
                    msg="Lead-1 poison altered %s" % fname,
                )

    def test_bootstrap_and_simultaneous_against_bruteforce(self):
        grid = _make_varying_grid(seed=2026)
        draws, seed, block, chunk = 40, 12345, 3, 17
        rows = sb.compute_season_pairs(
            grid, draws=draws, seed=seed, block_years=block, chunk=chunk
        )
        self.assertEqual(len(rows), 130)
        got = {(r[0], r[1], r[2], r[3]): r for r in rows}

        idx = sg.block_indices(sb.N_YEARS, block, draws, seed)
        for band_name, sl in sb.ALL_BANDS:
            lead_indices = list(range(sl.start, sl.stop))
            for a_name, b_name in sb.OCEAN_PAIRS:
                pt_r_12 = np.zeros(12, dtype=np.float64)
                pt_m_12 = np.zeros(12, dtype=np.float64)
                bt_r_12 = np.zeros((draws, 12), dtype=np.float64)
                bt_m_12 = np.zeros((draws, 12), dtype=np.float64)
                for li in lead_indices:
                    for k in range(12):
                        t = grid["truth"][li, k]
                        pa = grid[a_name][li, k]
                        pb = grid[b_name][li, k]
                        ra, ma = _brute_r_rmse(pa, t)
                        rb, mb = _brute_r_rmse(pb, t)
                        pt_r_12[k] += ra - rb
                        pt_m_12[k] += ma - mb
                        for d in range(draws):
                            sel = idx[d]
                            dra, dma = _brute_r_rmse(pa[sel], t[sel])
                            drb, dmb = _brute_r_rmse(pb[sel], t[sel])
                            bt_r_12[d, k] += dra - drb
                            bt_m_12[d, k] += dma - dmb
                pt_r_12 /= len(lead_indices)
                pt_m_12 /= len(lead_indices)
                bt_r_12 /= len(lead_indices)
                bt_m_12 /= len(lead_indices)

                r_hw = float(np.percentile(np.max(np.abs(bt_r_12 - pt_r_12[None, :]), axis=1), 95.0))
                m_hw = float(np.percentile(np.max(np.abs(bt_m_12 - pt_m_12[None, :]), axis=1), 95.0))

                seen_r_hw = set()
                seen_m_hw = set()
                for k, season in enumerate(sb.SEASONS_3):
                    row = got[(band_name, season, a_name, b_name)]
                    r_lo, r_hi = np.percentile(bt_r_12[:, k], [2.5, 97.5])
                    m_lo, m_hi = np.percentile(bt_m_12[:, k], [2.5, 97.5])
                    self.assertAlmostEqual(row[8], float(pt_r_12[k]), places=12)
                    self.assertAlmostEqual(row[9], float(r_lo), places=12)
                    self.assertAlmostEqual(row[10], float(r_hi), places=12)
                    self.assertAlmostEqual(row[11], r_hw, places=12)
                    self.assertAlmostEqual(row[12], float(pt_r_12[k] - r_hw), places=12)
                    self.assertAlmostEqual(row[13], float(pt_r_12[k] + r_hw), places=12)
                    self.assertAlmostEqual(row[14], float(pt_m_12[k]), places=12)
                    self.assertAlmostEqual(row[15], float(m_lo), places=12)
                    self.assertAlmostEqual(row[16], float(m_hi), places=12)
                    self.assertAlmostEqual(row[17], m_hw, places=12)
                    self.assertAlmostEqual(row[18], float(pt_m_12[k] - m_hw), places=12)
                    self.assertAlmostEqual(row[19], float(pt_m_12[k] + m_hw), places=12)
                    seen_r_hw.add(row[11])
                    seen_m_hw.add(row[17])
                self.assertEqual(len(seen_r_hw), 1)
                self.assertEqual(len(seen_m_hw), 1)

                # ALL row
                row_all = got[(band_name, "ALL", a_name, b_name)]
                ra_lo, ra_hi = np.percentile(bt_r_12.mean(axis=1), [2.5, 97.5])
                ma_lo, ma_hi = np.percentile(bt_m_12.mean(axis=1), [2.5, 97.5])
                self.assertAlmostEqual(row_all[8], float(pt_r_12.mean()), places=12)
                self.assertAlmostEqual(row_all[9], float(ra_lo), places=12)
                self.assertAlmostEqual(row_all[10], float(ra_hi), places=12)
                self.assertAlmostEqual(row_all[14], float(pt_m_12.mean()), places=12)
                self.assertAlmostEqual(row_all[15], float(ma_lo), places=12)
                self.assertAlmostEqual(row_all[16], float(ma_hi), places=12)
                for col_idx in (11, 12, 13, 17, 18, 19):
                    self.assertTrue(math.isnan(row_all[col_idx]))

    def test_undefined_r_point_and_bootstrap_draw(self):
        # Case A: constant forecast in one cell (lead 3 -> li=2, AMJ -> k=3).
        grid_a = _make_varying_grid(seed=303)
        grid_a["ham"][2, 3, :] = 0.0
        atm_a = _make_exact_atm(grid_a)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_npz(root / "ga.npz", grid_a)
            _write_npz(root / "aa.npz", atm_a)
            stderr_a = io.StringIO()
            with contextlib.redirect_stderr(stderr_a):
                sb.run(root / "ga.npz", root / "aa.npz", root / "out_a", draws=30, seed=55)
            msg_a = stderr_a.getvalue()
            self.assertIn("2-6", msg_a)
            self.assertIn("2-23", msg_a)
            self.assertIn("AMJ", msg_a)
            self.assertIn("ham", msg_a)

            s_hdr, s_body = _read_csv(root / "out_a" / "seasons.csv")
            s_map = {(r["band"], r["season"], r["method"]): r for r in _as_dict_rows(s_hdr, s_body)}
            for band in ("2-6", "2-23"):
                for season in ("AMJ", "ALL"):
                    self.assertEqual(s_map[(band, season, "ham")]["r"], "")
                    self.assertTrue(math.isfinite(float(s_map[(band, season, "ham")]["rmse"])))
            self.assertNotEqual(s_map[("7-12", "AMJ", "ham")]["r"], "")
            self.assertNotEqual(s_map[("2-6", "JFM", "ham")]["r"], "")

            p_hdr, p_body = _read_csv(root / "out_a" / "season_pairs.csv")
            p_map = {
                (r["band"], r["season"], r["a"], r["b"]): r for r in _as_dict_rows(p_hdr, p_body)
            }
            for band in ("2-6", "2-23"):
                self.assertEqual(p_map[(band, "AMJ", "post", "ham")]["delta_r"], "")
                self.assertEqual(p_map[(band, "ALL", "post", "ham")]["delta_r"], "")
                self.assertNotEqual(p_map[(band, "JFM", "post", "ham")]["delta_r"], "")
                for season in sb.SEASONS_3:
                    row = p_map[(band, season, "post", "ham")]
                    self.assertEqual(row["r_sim_half_width"], "")
                    self.assertEqual(row["r_sim_low"], "")
                    self.assertEqual(row["r_sim_high"], "")
                    self.assertNotEqual(row["rmse_sim_half_width"], "")
            # Unaffected band and unaffected pair stay finite.
            self.assertNotEqual(p_map[("7-12", "AMJ", "post", "ham")]["r_sim_half_width"], "")
            self.assertNotEqual(p_map[("2-6", "AMJ", "post", "pre")]["r_sim_half_width"], "")

        # Case B: finite point r, zero-variance forecast in at least one bootstrap draw.
        grid_b = _make_varying_grid(seed=404)
        grid_b["ham"][1, 0, :] = 0.5
        grid_b["ham"][1, 0, 0] = 1.5  # single spike -> missing index 0 causes NaN draw
        atm_b = _make_exact_atm(grid_b)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_npz(root / "gb.npz", grid_b)
            _write_npz(root / "ab.npz", atm_b)
            stderr_b = io.StringIO()
            with contextlib.redirect_stderr(stderr_b):
                sb.run(root / "gb.npz", root / "ab.npz", root / "out_b", draws=40, seed=11)
            msg_b = stderr_b.getvalue()
            self.assertIn("2-6", msg_b)
            self.assertIn("JFM", msg_b)
            self.assertIn("season=ALL", msg_b)
            self.assertIn("/40", msg_b)

            p_hdr, p_body = _read_csv(root / "out_b" / "season_pairs.csv")
            p_map = {
                (r["band"], r["season"], r["a"], r["b"]): r for r in _as_dict_rows(p_hdr, p_body)
            }
            for band in ("2-6", "2-23"):
                row_jfm = p_map[(band, "JFM", "post", "ham")]
                self.assertTrue(math.isfinite(float(row_jfm["delta_r"])))
                self.assertEqual(row_jfm["r_low"], "")
                self.assertEqual(row_jfm["r_high"], "")
                row_all = p_map[(band, "ALL", "post", "ham")]
                self.assertTrue(math.isfinite(float(row_all["delta_r"])))
                self.assertEqual(row_all["r_low"], "")
                self.assertEqual(row_all["r_high"], "")
                for season in sb.SEASONS_3:
                    row = p_map[(band, season, "post", "ham")]
                    self.assertEqual(row["r_sim_half_width"], "")
                    self.assertEqual(row["r_sim_low"], "")
                    self.assertEqual(row["r_sim_high"], "")
            self.assertNotEqual(p_map[("7-12", "JFM", "post", "ham")]["r_sim_half_width"], "")

    def test_atmosphere_missing_years_excluded_safely(self):
        grid = _make_exact_grid()
        atm = _make_exact_atm(grid)
        # Invalidate three positions with NaN, huge finite sentinel, and inf.
        atm["avail"][1, 0, 0] = False
        atm["truth"][1, 0, 0] = np.nan
        atm["pred"][1, 0, :, 0] = np.nan

        atm["avail"][1, 0, 1] = False
        atm["truth"][1, 0, 1] = -9999.0
        atm["pred"][1, 0, :, 1] = 9999.0

        atm["avail"][2, 5, 17] = False
        atm["truth"][2, 5, 17] = np.nan
        atm["pred"][2, 5, :, 17] = np.inf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gp = root / "grid.npz"
            ap = root / "atm.npz"
            out = root / "out"
            _write_npz(gp, grid)
            _write_npz(ap, atm)

            stderr = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                with contextlib.redirect_stderr(stderr):
                    sb.run(gp, ap, out, draws=10, seed=1)
            self.assertEqual(caught, [])
            self.assertEqual(stderr.getvalue(), "")

            a_hdr, a_body = _read_csv(out / "season_atmosphere.csv")
            a_map = {
                (r["band"], r["season"], r["experiment"]): r
                for r in _as_dict_rows(a_hdr, a_body)
            }

        # Band 2-6, JFM: 5 cells, 2 missing years in li=1 -> 88/90 valid cell-years.
        row_jfm = a_map[("2-6", "JFM", "B0_raw")]
        self.assertEqual(row_jfm["cells"], "5")
        self.assertEqual(row_jfm["valid_cell_years"], "88")
        self.assertEqual(row_jfm["total_cell_years"], "90")
        self.assertAlmostEqual(float(row_jfm["n_years_mean"]), 88.0 / 5.0, places=12)
        self.assertAlmostEqual(float(row_jfm["rmse"]), 0.1 + 0.01 * 3.0, places=12)
        self.assertAlmostEqual(float(row_jfm["delta_raw"]), 0.0, places=12)

        # Band 2-6, ALL: 60 cells, 3 missing total -> 1077/1080 valid cell-years.
        row_all = a_map[("2-6", "ALL", "B0_cal")]
        self.assertEqual(row_all["cells"], "60")
        self.assertEqual(row_all["valid_cell_years"], "1077")
        self.assertEqual(row_all["total_cell_years"], "1080")
        self.assertAlmostEqual(float(row_all["n_years_mean"]), 1077.0 / 60.0, places=12)
        self.assertAlmostEqual(float(row_all["delta_cal"]), 0.0, places=12)

    def test_validation_and_output_guards(self):
        base_grid = _make_varying_grid(seed=505)
        base_atm = _make_exact_atm(base_grid)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_grid_path = root / "good_grid.npz"
            good_atm_path = root / "good_atm.npz"
            _write_npz(good_grid_path, base_grid)
            _write_npz(good_atm_path, base_atm)

            # Optional years / n_train valid, bytes dtype experiments valid.
            opt_grid = dict(base_grid, years=np.asarray(sb.YEARS, dtype=np.int64))
            opt_atm = dict(
                base_atm,
                n_train=np.full(sb.AVAIL_SHAPE, 10, dtype=np.int64),
                experiments=np.asarray(sb.EXP_NAMES, dtype="S"),
            )
            _write_npz(root / "opt_grid.npz", opt_grid)
            _write_npz(root / "opt_atm.npz", opt_atm)
            loaded_g = sb.load_grid_npz(root / "opt_grid.npz")
            loaded_a = sb.load_atmosphere_npz(root / "opt_atm.npz", loaded_g)
            self.assertEqual(loaded_a["experiments"], sb.EXP_NAMES)

            # grid.npz rejections
            bad_grids = []
            d = dict(base_grid)
            d.pop("ham")
            bad_grids.append(("missing_key", d))
            bad_grids.append(("bad_shape", dict(base_grid, pre=base_grid["pre"][1:])))
            bad_grids.append(("bad_dtype", dict(base_grid, post=base_grid["post"].astype(np.float32))))
            nan_pre = base_grid["pre"].copy()
            nan_pre[3, 4, 5] = np.nan
            bad_grids.append(("nan_value", dict(base_grid, pre=nan_pre)))
            inf_pre = base_grid["pre"].copy()
            inf_pre[3, 4, 5] = np.inf
            bad_grids.append(("inf_value", dict(base_grid, pre=inf_pre)))
            const_truth = base_grid["truth"].copy()
            const_truth[5, 2, :] = 0.0
            bad_grids.append(("const_truth", dict(base_grid, truth=const_truth)))
            bad_grids.append(("bad_years_vals", dict(base_grid, years=np.arange(1985, 2019, dtype=np.int64))))
            bad_grids.append(("bad_years_bool", dict(base_grid, years=np.ones(34, dtype=bool))))
            bad_grids.append(("bad_years_shape", dict(base_grid, years=np.arange(1984, 2017, dtype=np.int64))))
            for label, payload in bad_grids:
                p = root / ("bad_grid_%s.npz" % label)
                _write_npz(p, payload)
                with self.assertRaises(ValueError, msg="grid %s should fail" % label):
                    sb.load_grid_npz(p)

            # yearly_arrays.npz rejections
            bad_atms = []
            a = dict(base_atm)
            a.pop("avail")
            bad_atms.append(("missing_avail", a))
            bad_atms.append(("bad_eval_years", dict(base_atm, eval_years=np.arange(2001, 2019, dtype=np.int64))))
            bad_atms.append(("bool_eval_years", dict(base_atm, eval_years=np.ones(18, dtype=bool))))
            wrong_exps = list(sb.EXP_NAMES)
            wrong_exps[2], wrong_exps[3] = wrong_exps[3], wrong_exps[2]
            bad_atms.append(("wrong_exp_order", dict(base_atm, experiments=np.asarray(wrong_exps))))
            bad_atms.append(("obj_exp_dtype", dict(base_atm, experiments=np.asarray(sb.EXP_NAMES, dtype=object))))
            bad_atms.append(("non_bool_avail", dict(base_atm, avail=base_atm["avail"].astype(np.int8))))
            empty_cell_avail = base_atm["avail"].copy()
            empty_cell_avail[1, 0, :] = False
            bad_atms.append(("empty_cell", dict(base_atm, avail=empty_cell_avail)))
            truth_mismatch = base_atm["truth"].copy()
            truth_mismatch[2, 2, 2] += 1e-4
            bad_atms.append(("truth_mismatch", dict(base_atm, truth=truth_mismatch)))
            truth_nan = base_atm["truth"].copy()
            truth_nan[2, 2, 2] = np.nan
            bad_atms.append(("truth_nan_valid", dict(base_atm, truth=truth_nan)))
            raw_mismatch = base_atm["pred"].copy()
            raw_mismatch[3, 3, 0, 3] += 1e-4
            bad_atms.append(("b0_raw_mismatch", dict(base_atm, pred=raw_mismatch)))
            pred_nan = base_atm["pred"].copy()
            pred_nan[3, 3, 5, 3] = np.nan
            bad_atms.append(("pred_nan_valid", dict(base_atm, pred=pred_nan)))
            pred_inf = base_atm["pred"].copy()
            pred_inf[3, 3, 5, 3] = np.inf
            bad_atms.append(("pred_inf_valid", dict(base_atm, pred=pred_inf)))
            bad_ntrain = np.zeros(sb.AVAIL_SHAPE, dtype=np.int64)
            bad_ntrain[1, 1, 1] = -1
            bad_atms.append(("neg_n_train", dict(base_atm, n_train=bad_ntrain)))
            bad_atms.append(("bool_n_train", dict(base_atm, n_train=np.ones(sb.AVAIL_SHAPE, dtype=bool))))
            bad_atms.append(("float_n_train", dict(base_atm, n_train=np.ones(sb.AVAIL_SHAPE, dtype=np.float64))))
            bad_atms.append(("shape_n_train", dict(base_atm, n_train=np.ones((22, 12, 18), dtype=np.int64))))
            for label, payload in bad_atms:
                p = root / ("bad_atm_%s.npz" % label)
                _write_npz(p, payload)
                with self.assertRaises(ValueError, msg="atm %s should fail" % label):
                    sb.load_atmosphere_npz(p, loaded_g)

            # Invalid bootstrap parameter rejections.
            for kw in (
                {"draws": 0},
                {"draws": True},
                {"block_years": 0},
                {"block_years": sb.N_YEARS + 1},
                {"seed": -1},
                {"chunk": 0},
            ):
                with self.assertRaises(ValueError, msg="bootstrap %r should fail" % kw):
                    sb.compute_season_pairs(loaded_g, **kw)

            # _serialize_csv rejects path-like strings (POSIX and Windows).
            for bad_val in ("a/b", r"C:\secret\file"):
                with self.assertRaises(ValueError):
                    sb._serialize_csv(("col",), [(bad_val,)])

            # Non-empty directory and existing file rejected as --out.
            non_empty = root / "non_empty"
            non_empty.mkdir()
            (non_empty / "keep.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                sb.run(good_grid_path, good_atm_path, non_empty, draws=10, seed=1)

            existing_file = root / "a_file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                sb.run(good_grid_path, good_atm_path, existing_file, draws=10, seed=1)

            # Existing EMPTY directory is allowed.
            empty_dir = root / "empty_out"
            empty_dir.mkdir()
            sb.run(good_grid_path, good_atm_path, empty_dir, draws=10, seed=1)
            self.assertEqual(
                {p.name for p in empty_dir.iterdir()},
                set(sb.OUTPUT_FILES),
            )

    def test_end_to_end_format_and_cli_wiring(self):
        grid = _make_varying_grid(seed=777)
        atm = _make_exact_atm(grid)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gp = root / "grid.npz"
            ap = root / "yearly_arrays.npz"
            out = root / "bands"
            _write_npz(gp, grid)
            _write_npz(ap, atm)

            res = sb.run(gp, ap, out, draws=20, seed=42)
            self.assertEqual(res["n_seasons_rows"], 325)
            self.assertEqual(res["n_season_pairs_rows"], 130)
            self.assertEqual(res["n_season_atmosphere_rows"], 585)
            self.assertEqual({p.name for p in out.iterdir()}, set(sb.OUTPUT_FILES))

            expected_bands = ["2-6", "7-12", "13-18", "19-23", "2-23"]
            expected_seasons = list(sb.SEASONS_3) + ["ALL"]
            for fname, exp_hdr, exp_len in (
                ("seasons.csv", sb.SEASONS_HEADER, 325),
                ("season_pairs.csv", sb.SEASON_PAIRS_HEADER, 130),
                ("season_atmosphere.csv", sb.SEASON_ATM_HEADER, 585),
            ):
                raw = (out / fname).read_bytes()
                self.assertNotIn(b"\r", raw)
                text = raw.decode("utf-8")
                self.assertNotIn("-0.0,", text)
                self.assertIsNone(sb._PATHLIKE.search(text))
                hdr, body = _read_csv(out / fname)
                self.assertEqual(tuple(hdr), exp_hdr)
                self.assertEqual(len(body), exp_len)
                bands_seen = []
                for r in body:
                    if not bands_seen or bands_seen[-1] != r[0]:
                        bands_seen.append(r[0])
                self.assertEqual(bands_seen, expected_bands)
                for band in expected_bands:
                    seasons_seen = []
                    for r in body:
                        if r[0] == band and (not seasons_seen or seasons_seen[-1] != r[1]):
                            seasons_seen.append(r[1])
                    self.assertEqual(seasons_seen, expected_seasons)

            # Verify CLI passes protocol defaults to run().
            fake_res = {
                "n_seasons_rows": 325,
                "n_season_pairs_rows": 130,
                "n_season_atmosphere_rows": 585,
            }
            stdout = io.StringIO()
            with mock.patch.object(sb, "run", return_value=fake_res) as mocked_run:
                with contextlib.redirect_stdout(stdout):
                    rc = sb.main(
                        ["--grid", str(gp), "--atmosphere", str(ap), "--out", str(out)]
                    )
            self.assertEqual(rc, 0)
            mocked_run.assert_called_once_with(gp, ap, out)
            self.assertIn("SEASON_BANDS_OK", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
