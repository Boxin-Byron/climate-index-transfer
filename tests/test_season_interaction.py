"""Unit tests for scripts/season_interaction.py (strictly synthetic, Python 3.9)."""

import contextlib
import csv
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import season_interaction as si  # noqa: E402


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError:
        raise unittest.SkipTest("numpy not available")
    return np


def _write_npz(path: Path, payload: Dict[str, Any]) -> None:
    np = _require_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("wb") as fh:
        np.savez(fh, **payload)


def _read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    return hdr, [dict(zip(hdr, r)) for r in rows[1:]]


def _make_varying_grid(seed: int = 202601) -> Dict[str, Any]:
    np = _require_numpy()
    rng = np.random.RandomState(seed)
    shape = (si.N_GRID_LEADS, si.N_SEASONS, si.N_YEARS)
    truth = rng.normal(0.0, 1.0, size=shape).astype(np.float64)
    return {
        "truth": truth,
        "post": (truth + rng.normal(0.0, 0.45, size=shape)).astype(np.float64),
        "ham": (truth + rng.normal(0.05, 0.65, size=shape)).astype(np.float64),
    }


def _make_horizon_dir(
    root: Path,
    grid_truth_22: Any,
    cancel_errors: bool = False,
    seed: int = 909,
) -> Path:
    np = _require_numpy()
    rng = np.random.RandomState(seed)
    hdir = root / "horizon"
    t32 = grid_truth_22.astype(np.float32)
    e1 = rng.normal(0.0, 0.7, size=t32.shape).astype(np.float32)
    e2 = rng.normal(0.0, 0.7, size=t32.shape).astype(np.float32)
    for idx_s, s in enumerate(si.XRO_SEEDS):
        if cancel_errors:
            err = (e1, e2, -(e1 + e2))[idx_s]
            post = (t32 + err).astype(np.float32)
        else:
            post = (t32 + rng.normal(0.0, 0.35, size=t32.shape)).astype(np.float32)
        pre = (t32 + rng.normal(0.0, 0.50, size=t32.shape)).astype(np.float32)
        _write_npz(hdir / "xro" / f"S{s}" / "godas.npz", {"truth": t32, "post": post, "pre": pre})
    return hdir


def _brute_cell_metrics(p: Any, t: Any) -> Tuple[float, float, float]:
    pm, tm = float(p.mean()), float(t.mean())
    pd, td = p - pm, t - tm
    sp = math.sqrt(float((pd * pd).mean()))
    st = math.sqrt(float((td * td).mean()))
    rmse = math.sqrt(float(((p - t) ** 2).mean()))
    r = float((pd * td).mean() / (sp * st)) if sp > si.TINY else float("nan")
    return r, rmse, rmse / st


def _brute_profile_stats(u: Any, v: Any) -> Tuple[float, float, float, float]:
    np = _require_numpy()
    u_bad = bool(np.isnan(u).any())
    v_bad = bool(np.isnan(v).any())
    sd_u = float("nan") if u_bad else float(np.std(u, ddof=0))
    sd_v = float("nan") if v_bad else float(np.std(v, ddof=0))
    if u_bad or v_bad:
        return float("nan"), sd_u, sd_v, float("nan")
    sd_d = float(np.std(u - v, ddof=0))
    if sd_u <= si.TINY or sd_v <= si.TINY:
        return float("nan"), sd_u, sd_v, sd_d
    uc, vc = u - float(u.mean()), v - float(v.mean())
    return float((uc * vc).mean() / (sd_u * sd_v)), sd_u, sd_v, sd_d


class TestStdlibSurface(unittest.TestCase):
    def test_headers_scopes_and_cli_defaults(self) -> None:
        self.assertEqual(len(si.SCOPES), 25)
        self.assertEqual(si.SCOPES[0][:3], ("lead", "2", 1))
        self.assertEqual(si.SCOPES[21][:3], ("lead", "23", 1))
        self.assertEqual([s[:3] for s in si.SCOPES[22:]], [("band", "13-18", 6), ("band", "19-23", 5), ("band", "13-23", 11)])
        self.assertEqual(len(si.PROFILES_HEADER), 18)
        self.assertEqual(len(si.CONTRASTS_HEADER), 28)
        self.assertEqual(len(si.SIMILARITY_HEADER), 26)
        args = si.build_arg_parser().parse_args(["--grid", "g.npz", "--out", "o"])
        self.assertEqual(args.grid, Path("g.npz"))
        self.assertEqual(args.out, Path("o"))
        self.assertIsNone(args.horizon)
        self.assertEqual((args.draws, args.seed, args.block_years, args.chunk), (10000, 20261225, 3, 500))

    def test_csv_serialization_and_param_guards(self) -> None:
        text = si._serialize_csv(("a", "b"), [["ok", -0.0], ["x", float("nan")]], nan_cols=("b",))
        self.assertEqual(text, "a,b\nok,0.0\nx,\n")
        self.assertNotIn("\r", text)
        self.assertNotIn("-0.0", text)
        with self.assertRaises(ValueError):
            si._serialize_csv(("a",), [[float("nan")]], nan_cols=())
        with self.assertRaises(ValueError):
            si._serialize_csv(("a",), [[float("inf")]], nan_cols=("a",))
        for bad in ("a/b", r"C:\dir\file", r"foo\bar"):
            with self.assertRaises(ValueError):
                si._serialize_csv(("a",), [[bad]])
        for kw in (
            (0, 1, 3, 10), (True, 1, 3, 10), (10, -1, 3, 10), (10, 2 ** 32, 3, 10),
            (10, False, 3, 10), (10, 1, 0, 10), (10, 1, 35, 10), (10, 1, True, 10),
            (10, 1, 3, 0), (10, 1, 3, True),
        ):
            with self.assertRaises(ValueError):
                si._validate_params(*kw)


class TestGroundTruthAndBruteForce(unittest.TestCase):
    def test_closed_form_ground_truth_and_fixed_half_pairs(self) -> None:
        np = _require_numpy()
        # Orthogonal unit-mean-0 basis on each 17-year half: var = 16/17, sd = 4/sqrt(17).
        z1 = np.array(([1.0, 1.0, -1.0, -1.0] * 4) + [0.0], dtype=np.float64)
        w1 = np.array(([1.0, -1.0, 1.0, -1.0] * 4) + [0.0], dtype=np.float64)
        base_sd = 4.0 / math.sqrt(17.0)

        # Distinct half-1 vs half-2 profiles at L=2 so full-sample max/min (DJF/AMJ)
        # differs from half-1 max/min (JFM/SON), verifying halves do NOT re-select.
        r1_base = np.array([0.85, 0.55, 0.62, 0.50, 0.52, 0.48, 0.54, 0.58, 0.25, 0.60, 0.64, 0.70])
        r2_base = np.array([0.40, 0.55, 0.58, 0.10, 0.50, 0.46, 0.52, 0.56, 0.60, 0.58, 0.62, 0.96])

        shape = (si.N_GRID_LEADS, si.N_SEASONS, si.N_YEARS)
        truth = np.empty(shape, dtype=np.float64)
        post = np.empty(shape, dtype=np.float64)
        ham = np.empty(shape, dtype=np.float64)
        truth[0] = np.tile(z1, 2)
        post[0] = truth[0]
        ham[0] = truth[0]

        p_r1 = np.empty((si.N_LEADS, si.N_SEASONS), dtype=np.float64)
        p_r2 = np.empty((si.N_LEADS, si.N_SEASONS), dtype=np.float64)
        h_r1 = np.empty((si.N_LEADS, si.N_SEASONS), dtype=np.float64)
        h_r2 = np.empty((si.N_LEADS, si.N_SEASONS), dtype=np.float64)
        scales = np.empty(si.N_LEADS, dtype=np.float64)

        for li in range(si.N_LEADS):
            s = 1.0 + 0.05 * li
            scales[li] = s
            shift = -0.005 * li
            p_r1[li] = r1_base + shift
            p_r2[li] = r2_base + shift
            if li == 1:
                # Lead 3: exact negative linear transform -> profile_r = -1.0.
                h_r1[li] = 0.9 - 0.5 * p_r1[li]
                h_r2[li] = 0.9 - 0.5 * p_r2[li]
            else:
                # Exact positive linear transform -> profile_r = +1.0.
                h_r1[li] = 0.1 + 0.5 * p_r1[li]
                h_r2[li] = 0.1 + 0.5 * p_r2[li]
            for k in range(si.N_SEASONS):
                truth[li + 1, k, :17] = s * z1
                truth[li + 1, k, 17:] = s * z1
                for arr, r1_a, r2_a in ((post, p_r1, p_r2), (ham, h_r1, h_r2)):
                    c1, c2 = r1_a[li, k], r2_a[li, k]
                    arr[li + 1, k, :17] = s * (c1 * z1 + math.sqrt(1.0 - c1 * c1) * w1)
                    arr[li + 1, k, 17:] = s * (c2 * z1 + math.sqrt(1.0 - c2 * c2) * w1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gp = root / "grid.npz"
            out = root / "out"
            _write_npz(gp, {"truth": truth, "post": post, "ham": ham})
            si.run(gp, out, draws=25, seed=7, block_years=3, chunk=10, repo_root=root)

            p_hdr, p_rows = _read_csv(out / "season_profiles.csv")
            c_hdr, c_rows = _read_csv(out / "season_contrasts.csv")
            s_hdr, s_rows = _read_csv(out / "profile_similarity.csv")
            self.assertEqual(tuple(p_hdr), si.PROFILES_HEADER)
            self.assertEqual(tuple(c_hdr), si.CONTRASTS_HEADER)
            self.assertEqual(tuple(s_hdr), si.SIMILARITY_HEADER)
            self.assertEqual((len(p_rows), len(c_rows), len(s_rows)), (2700, 900, 25))

            pmap = {(r["scope"], r["quantity"], r["metric"], r["season"]): r for r in p_rows}
            cmap = {(r["scope"], r["quantity"], r["metric"], r["contrast"]): r for r in c_rows}
            smap = {(r["scope"], r["a"], r["b"]): r for r in s_rows}

            # Lead 2 (li=0), DJF (k=11), post: r1=0.70, r2=0.96, full r=0.83, s=1.0.
            row = pmap[("2", "post", "r", "DJF")]
            self.assertEqual((row["scope_type"], row["cells"], row["month"], row["n_years"], row["n_years_half"]), ("lead", "1", "12", "34", "17"))
            self.assertAlmostEqual(float(row["value"]), 0.83, places=12)
            self.assertAlmostEqual(float(row["first_half_1984_2000"]), 0.70, places=12)
            self.assertAlmostEqual(float(row["second_half_2001_2017"]), 0.96, places=12)
            self.assertAlmostEqual(float(pmap[("2", "post", "nrmse", "DJF")]["value"]), math.sqrt(2.0 * (1.0 - 0.83)), places=12)
            self.assertAlmostEqual(float(pmap[("2", "post", "rmse", "DJF")]["value"]), base_sd * math.sqrt(2.0 * (1.0 - 0.83)), places=12)

            # Band 13-18 (li=11..16, cells=6), JFM (k=0), post: equal-weight cell average.
            r_full_all = 0.5 * (p_r1 + p_r2)
            exp_band_r = float(r_full_all[11:17, 0].mean())
            exp_band_rmse = float(np.mean([scales[li] * base_sd * math.sqrt(2.0 * (1.0 - r_full_all[li, 0])) for li in range(11, 17)]))
            exp_band_nrmse = float(np.mean([math.sqrt(2.0 * (1.0 - r_full_all[li, 0])) for li in range(11, 17)]))
            self.assertEqual(pmap[("13-18", "post", "r", "JFM")]["cells"], "6")
            self.assertAlmostEqual(float(pmap[("13-18", "post", "r", "JFM")]["value"]), exp_band_r, places=12)
            self.assertAlmostEqual(float(pmap[("13-18", "post", "rmse", "JFM")]["value"]), exp_band_rmse, places=12)
            self.assertAlmostEqual(float(pmap[("13-18", "post", "nrmse", "JFM")]["value"]), exp_band_nrmse, places=12)

            # Contrasts at Lead 2, post, r: range_max_min MUST select DJF/AMJ and evaluate DJF-AMJ in both halves.
            rm = cmap[("2", "post", "r", "range_max_min")]
            self.assertEqual((rm["season_a"], rm["season_b"]), ("DJF", "AMJ"))
            self.assertEqual(rm["contrast_note"], "exploratory_posthoc_max_minus_min")
            self.assertAlmostEqual(float(rm["diff"]), 0.83 - 0.30, places=12)
            self.assertAlmostEqual(float(rm["first_half_1984_2000_diff"]), 0.70 - 0.50, places=12)
            self.assertAlmostEqual(float(rm["second_half_2001_2017_diff"]), 0.96 - 0.10, places=12)
            # Fixed contrasts & exact contrast notes.
            for cname, sa, sb, ia, ib, note in (
                ("DJF_minus_AMJ", "DJF", "AMJ", 11, 3, "exploratory_seen_in_L7_hindcast"),
                ("DJF_minus_JJA", "DJF", "JJA", 11, 5, "hindcast_contrast_nonindependent"),
                ("MAM_minus_JJA", "MAM", "JJA", 2, 5, "hindcast_contrast_nonindependent"),
            ):
                cr = cmap[("2", "post", "r", cname)]
                self.assertEqual((cr["season_a"], cr["season_b"], cr["contrast_note"]), (sa, sb, note))
                self.assertAlmostEqual(float(cr["diff"]), float(r_full_all[0, ia] - r_full_all[0, ib]), places=12)
                self.assertAlmostEqual(float(cr["first_half_1984_2000_diff"]), float(p_r1[0, ia] - p_r1[0, ib]), places=12)
                self.assertAlmostEqual(float(cr["second_half_2001_2017_diff"]), float(p_r2[0, ia] - p_r2[0, ib]), places=12)

            # Profile similarity: Lead 2 -> +1.0, Lead 3 -> -1.0, exact ddof=0 SDs.
            sd_p0 = float(np.std(r_full_all[0], ddof=0))
            s2 = smap[("2", "post", "ham")]
            self.assertEqual((s2["n_seasons"], s2["n_years"], s2["sd_ddof"]), ("12", "34", "0"))
            self.assertAlmostEqual(float(s2["profile_r"]), 1.0, places=12)
            self.assertAlmostEqual(float(s2["profile_r_first_half_1984_2000"]), 1.0, places=12)
            self.assertAlmostEqual(float(s2["profile_r_second_half_2001_2017"]), 1.0, places=12)
            self.assertAlmostEqual(float(s2["a_season_sd"]), sd_p0, places=12)
            self.assertAlmostEqual(float(s2["b_season_sd"]), 0.5 * sd_p0, places=12)
            self.assertAlmostEqual(float(s2["diff_season_sd"]), 0.5 * sd_p0, places=12)

            sd_p1 = float(np.std(r_full_all[1], ddof=0))
            s3 = smap[("3", "post", "ham")]
            self.assertAlmostEqual(float(s3["profile_r"]), -1.0, places=12)
            self.assertAlmostEqual(float(s3["b_season_sd"]), 0.5 * sd_p1, places=12)
            self.assertAlmostEqual(float(s3["diff_season_sd"]), 1.5 * sd_p1, places=12)

    def test_bootstrap_sim66_sim22x66_and_similarity_against_bruteforce(self) -> None:
        np = _require_numpy()
        grid = _make_varying_grid(seed=2026)
        truth, post, ham = grid["truth"][1:], grid["post"][1:], grid["ham"][1:]
        draws, seed, block, chunk = 45, 12345, 3, 13
        prof_rows, cont_rows, sim_rows = si.compute_tables(
            truth, {"post": post, "ham": ham}, draws=draws, seed=seed, block_years=block, chunk=chunk,
        )
        pmap = {(r[1], r[3], r[4], r[5]): r for r in prof_rows}
        cmap = {(r[1], r[3], r[4], r[5]): r for r in cont_rows}
        smap = {(r[1], r[3], r[4]): r for r in sim_rows}

        idx = si.block_indices(si.N_YEARS, block, draws, seed)
        pairs_66 = [(i, j) for i in range(12) for j in range(i + 1, 12)]
        self.assertEqual(len(pairs_66), 66)

        # Brute-force cell metrics on full, halves, and every draw.
        models = {"post": post, "ham": ham}
        pt_bf = {m: {k: np.empty((22, 12)) for k in si.METRICS} for m in models}
        h1_bf = {m: {k: np.empty((22, 12)) for k in si.METRICS} for m in models}
        h2_bf = {m: {k: np.empty((22, 12)) for k in si.METRICS} for m in models}
        bt_bf = {m: {k: np.empty((draws, 22, 12)) for k in si.METRICS} for m in models}
        for m, arr in models.items():
            for li in range(22):
                for k in range(12):
                    r0, rm0, nr0 = _brute_cell_metrics(arr[li, k], truth[li, k])
                    r1, rm1, nr1 = _brute_cell_metrics(arr[li, k, :17], truth[li, k, :17])
                    r2, rm2, nr2 = _brute_cell_metrics(arr[li, k, 17:], truth[li, k, 17:])
                    pt_bf[m]["r"][li, k], pt_bf[m]["rmse"][li, k], pt_bf[m]["nrmse"][li, k] = r0, rm0, nr0
                    h1_bf[m]["r"][li, k], h1_bf[m]["rmse"][li, k], h1_bf[m]["nrmse"][li, k] = r1, rm1, nr1
                    h2_bf[m]["r"][li, k], h2_bf[m]["rmse"][li, k], h2_bf[m]["nrmse"][li, k] = r2, rm2, nr2
                    for d in range(draws):
                        sel = idx[d]
                        rd, rmd, nrd = _brute_cell_metrics(arr[li, k, sel], truth[li, k, sel])
                        bt_bf[m]["r"][d, li, k], bt_bf[m]["rmse"][d, li, k], bt_bf[m]["nrmse"][d, li, k] = rd, rmd, nrd

        def _get_q(src: Dict[str, Any], qa: str, qb: Any, met: str, sl: slice, is_bt: bool) -> Any:
            a = src[qa][met]
            va = a[:, sl, :].mean(axis=1) if is_bt else a[sl].mean(axis=0)
            if qb is None:
                return va
            b = src[qb][met]
            vb = b[:, sl, :].mean(axis=1) if is_bt else b[sl].mean(axis=0)
            return va - vb

        for metric in si.METRICS:
            for qname, qa, qb in si.BASE_QUANTITIES:
                # Explicit 22 x 66 = 1452 contrast enumeration across leads 2..23 ONLY.
                all_1452 = np.empty((draws, 22 * 66), dtype=np.float64)
                col_i = 0
                for li in range(22):
                    sl = slice(li, li + 1)
                    pt12 = _get_q(pt_bf, qa, qb, metric, sl, False)
                    bt12 = _get_q(bt_bf, qa, qb, metric, sl, True)
                    for i, j in pairs_66:
                        all_1452[:, col_i] = np.abs((bt12[:, i] - bt12[:, j]) - (pt12[i] - pt12[j]))
                        col_i += 1
                exp_hw22 = float(np.percentile(all_1452.max(axis=1), 95.0))

                for stype, sname, _, sl in si.SCOPES:
                    pt12 = _get_q(pt_bf, qa, qb, metric, sl, False)
                    h1_12 = _get_q(h1_bf, qa, qb, metric, sl, False)
                    h2_12 = _get_q(h2_bf, qa, qb, metric, sl, False)
                    bt12 = _get_q(bt_bf, qa, qb, metric, sl, True)
                    for k, season in enumerate(si.SEASONS_3):
                        row = pmap[(sname, qname, metric, season)]
                        lo, hi = np.percentile(bt12[:, k], [2.5, 97.5])
                        self.assertAlmostEqual(row[8], float(pt12[k]), places=11)
                        self.assertAlmostEqual(row[9], float(lo), places=11)
                        self.assertAlmostEqual(row[10], float(hi), places=11)
                        self.assertAlmostEqual(row[11], float(h1_12[k]), places=11)
                        self.assertAlmostEqual(row[12], float(h2_12[k]), places=11)

                    # Explicit 66-pair enumeration for this scope.
                    dev66 = np.column_stack([np.abs((bt12[:, i] - bt12[:, j]) - (pt12[i] - pt12[j])) for i, j in pairs_66])
                    exp_hw66 = float(np.percentile(dev66.max(axis=1), 95.0))
                    ia_r, ib_r = int(np.argmax(pt12)), int(np.argmin(pt12))
                    for cname, ia, ib in (("range_max_min", ia_r, ib_r), ("DJF_minus_AMJ", 11, 3), ("DJF_minus_JJA", 11, 5), ("MAM_minus_JJA", 2, 5)):
                        cr = cmap[(sname, qname, metric, cname)]
                        diff = float(pt12[ia] - pt12[ib])
                        lo, hi = np.percentile(bt12[:, ia] - bt12[:, ib], [2.5, 97.5])
                        self.assertAlmostEqual(cr[10], diff, places=11)
                        self.assertAlmostEqual(cr[11], float(lo), places=11)
                        self.assertAlmostEqual(cr[12], float(hi), places=11)
                        self.assertAlmostEqual(cr[13], exp_hw66, places=11)
                        self.assertAlmostEqual(cr[14], diff - exp_hw66, places=11)
                        self.assertAlmostEqual(cr[15], diff + exp_hw66, places=11)
                        self.assertEqual(cr[16], si.SIM66_FAMILY)
                        if stype == "lead":
                            self.assertAlmostEqual(cr[17], exp_hw22, places=11)
                            self.assertAlmostEqual(cr[18], diff - exp_hw22, places=11)
                            self.assertAlmostEqual(cr[19], diff + exp_hw22, places=11)
                            self.assertEqual(cr[20], si.SIM22X66_LEAD_FAMILY)
                        else:
                            self.assertTrue(math.isnan(cr[17]) and math.isnan(cr[18]) and math.isnan(cr[19]))
                            self.assertEqual(cr[20], si.SIM22X66_BAND_FAMILY)

        # Profile similarity brute-force check across all 25 scopes.
        for _, sname, _, sl in si.SCOPES:
            sr = smap[(sname, "post", "ham")]
            u0, v0 = pt_bf["post"]["r"][sl].mean(axis=0), pt_bf["ham"]["r"][sl].mean(axis=0)
            u1, v1 = h1_bf["post"]["r"][sl].mean(axis=0), h1_bf["ham"]["r"][sl].mean(axis=0)
            u2, v2 = h2_bf["post"]["r"][sl].mean(axis=0), h2_bf["ham"]["r"][sl].mean(axis=0)
            pr0, sa0, sb0, sd0 = _brute_profile_stats(u0, v0)
            pr1, _, _, _ = _brute_profile_stats(u1, v1)
            pr2, _, _, _ = _brute_profile_stats(u2, v2)
            ub, vb = bt_bf["post"]["r"][:, sl, :].mean(axis=1), bt_bf["ham"]["r"][:, sl, :].mean(axis=1)
            b_stats = np.array([_brute_profile_stats(ub[d], vb[d]) for d in range(draws)], dtype=np.float64)
            self.assertAlmostEqual(sr[8], pr0, places=11)
            self.assertAlmostEqual(sr[11], pr1, places=11)
            self.assertAlmostEqual(sr[12], pr2, places=11)
            for idx_col, stat_col, pt_v in ((8, 0, pr0), (13, 1, sa0), (16, 2, sb0), (19, 3, sd0)):
                lo, hi = np.percentile(b_stats[:, stat_col], [2.5, 97.5])
                self.assertAlmostEqual(sr[idx_col], pt_v, places=11)
                self.assertAlmostEqual(sr[idx_col + 1], float(lo), places=11)
                self.assertAlmostEqual(sr[idx_col + 2], float(hi), places=11)


class TestHorizonLead1NaNAndGuards(unittest.TestCase):
    def test_horizon_mode_ensemble_first_and_base_bit_identity(self) -> None:
        _require_numpy()
        grid = _make_varying_grid(seed=404)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gp = root / "grid.npz"
            _write_npz(gp, grid)
            hdir = _make_horizon_dir(root, grid["truth"][1:], cancel_errors=True)
            out_base, out_hor = root / "out_base", root / "out_hor"
            si.run(gp, out_base, draws=30, seed=77, block_years=3, chunk=11, repo_root=root)
            si.run(gp, out_hor, horizon=hdir, draws=30, seed=77, block_years=3, chunk=11, repo_root=root)

            # Bit-for-bit identity of all base rows with vs without --horizon.
            for fn, exp_base, exp_hor, keep_fn in (
                ("season_profiles.csv", 2700, 5400, lambda r: r["quantity"] in ("post", "ham", "post-ham")),
                ("season_contrasts.csv", 900, 1800, lambda r: r["quantity"] in ("post", "ham", "post-ham")),
                ("profile_similarity.csv", 25, 50, lambda r: (r["a"], r["b"]) == ("post", "ham")),
            ):
                hb, rb = _read_csv(out_base / fn)
                hh, rh = _read_csv(out_hor / fn)
                self.assertEqual(hb, hh)
                self.assertEqual((len(rb), len(rh)), (exp_base, exp_hor))
                self.assertEqual([r for r in rh if keep_fn(r)], rb, msg=f"Base rows changed in {fn}")

            # Cancelling seed errors -> 3-seed pointwise mean BEFORE metrics gives xro RMSE ~ 0, r ~ 1.
            _, p_hor = _read_csv(out_hor / "season_profiles.csv")
            pm_h = {(r["scope"], r["quantity"], r["metric"], r["season"]): float(r["value"]) for r in p_hor}
            xro_rmse = [v for (_, q, m, _), v in pm_h.items() if q == "xro" and m == "rmse"]
            xro_r = [v for (_, q, m, _), v in pm_h.items() if q == "xro" and m == "r"]
            self.assertEqual(len(xro_rmse), 25 * 12)
            self.assertLess(max(xro_rmse), 1e-5)
            self.assertGreater(min(xro_r), 0.99999)
            self.assertEqual({r["quantity"] for r in p_hor}, {"post", "ham", "post-ham", "xro", "xro-ham", "xro-post"})
            # Directly verify xro-ham and xro-post exact values and sign directions (xro better -> +r, -rmse, -nrmse).
            for sc in ("2", "15", "13-23"):
                for other in ("ham", "post"):
                    qdiff = f"xro-{other}"
                    for met in si.METRICS:
                        got_d = pm_h[(sc, qdiff, met, "DJF")]
                        exp_d = pm_h[(sc, "xro", met, "DJF")] - pm_h[(sc, other, met, "DJF")]
                        self.assertAlmostEqual(got_d, exp_d, places=12)
                    self.assertGreater(pm_h[(sc, qdiff, "r", "DJF")], 0.0)
                    self.assertLess(pm_h[(sc, qdiff, "rmse", "DJF")], 0.0)
                    self.assertLess(pm_h[(sc, qdiff, "nrmse", "DJF")], 0.0)

            _, s_hor = _read_csv(out_hor / "profile_similarity.csv")
            self.assertEqual({(r["a"], r["b"]) for r in s_hor}, {("post", "ham"), ("xro", "ham")})

    def test_lead_1_strictly_excluded(self) -> None:
        _require_numpy()
        ga = _make_varying_grid(seed=515)
        gb = {k: v.copy() for k, v in ga.items()}
        gb["truth"][0] = 42.0  # constant truth on lead 1 only
        gb["post"][0] = 9999.0
        gb["ham"][0] = -8888.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_npz(root / "ga.npz", ga)
            _write_npz(root / "gb.npz", gb)
            si.run(root / "ga.npz", root / "oa", draws=25, seed=19, repo_root=root)
            si.run(root / "gb.npz", root / "ob", draws=25, seed=19, repo_root=root)
            for fn in si.OUTPUT_FILES:
                self.assertEqual((root / "oa" / fn).read_bytes(), (root / "ob" / fn).read_bytes(), fn)

    def test_nan_constant_forecast_constant_profile_and_zero_warnings(self) -> None:
        np = _require_numpy()
        # Case 1: constant ham forecast at lead 15 (grid index 14 -> li=13, in bands 13-18 & 13-23), AMJ (k=3).
        grid = _make_varying_grid(seed=606)
        grid["ham"][14, 3, :] = 0.25
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gp, out = root / "grid.npz", root / "out"
            _write_npz(gp, grid)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                si.run(gp, out, draws=30, seed=31, block_years=3, chunk=10, repo_root=root)
            self.assertEqual(caught, [])

            _, p_rows = _read_csv(out / "season_profiles.csv")
            _, c_rows = _read_csv(out / "season_contrasts.csv")
            _, s_rows = _read_csv(out / "profile_similarity.csv")
            pmap = {(r["scope"], r["quantity"], r["metric"], r["season"]): r for r in p_rows}
            cmap = {(r["scope"], r["quantity"], r["metric"], r["contrast"]): r for r in c_rows}
            smap = {(r["scope"], r["a"], r["b"]): r for r in s_rows}

            for sc in ("15", "13-18", "13-23"):
                for q in ("ham", "post-ham"):
                    self.assertEqual(pmap[(sc, q, "r", "AMJ")]["value"], "")
                    self.assertEqual(pmap[(sc, q, "r", "AMJ")]["ci_low"], "")
                    self.assertNotEqual(pmap[(sc, q, "rmse", "AMJ")]["value"], "")
                    self.assertNotEqual(pmap[(sc, q, "nrmse", "AMJ")]["value"], "")
            self.assertNotEqual(pmap[("19-23", "ham", "r", "AMJ")]["value"], "")
            self.assertNotEqual(pmap[("15", "post", "r", "AMJ")]["value"], "")

            # Lead 15 contrasts: range_max_min fully blanked; DJF_minus_JJA diff finite but sim66/sim22x66 blank.
            rm15 = cmap[("15", "ham", "r", "range_max_min")]
            self.assertEqual((rm15["season_a"], rm15["season_b"], rm15["diff"], rm15["sim66_half_width"], rm15["sim22x66_half_width"]), ("", "", "", "", ""))
            dj15 = cmap[("15", "ham", "r", "DJF_minus_JJA")]
            self.assertTrue(math.isfinite(float(dj15["diff"])))
            self.assertTrue(math.isfinite(float(dj15["ci_low"])))
            self.assertEqual((dj15["sim66_half_width"], dj15["sim22x66_half_width"]), ("", ""))
            # Lead 2 (unaffected lead): sim66 finite, sim22x66 blanked for ham/post-ham, finite for post.
            dj2_h = cmap[("2", "ham", "r", "DJF_minus_JJA")]
            self.assertTrue(math.isfinite(float(dj2_h["sim66_half_width"])))
            self.assertEqual((dj2_h["sim22x66_half_width"], dj2_h["sim22x66_low"], dj2_h["sim22x66_high"]), ("", "", ""))
            self.assertTrue(math.isfinite(float(cmap[("2", "post", "r", "DJF_minus_JJA")]["sim22x66_half_width"])))
            # Profile similarity: lead 15 has blank profile_r & b_season_sd & diff_season_sd, finite a_season_sd.
            s15 = smap[("15", "post", "ham")]
            self.assertEqual((s15["profile_r"], s15["b_season_sd"], s15["diff_season_sd"]), ("", "", ""))
            self.assertTrue(math.isfinite(float(s15["a_season_sd"])))

        # Case 2: single spike in ham at year 0 (finite point r, NaN in bootstrap draws).
        grid2 = _make_varying_grid(seed=707)
        grid2["ham"][1, 0, :] = 0.5
        grid2["ham"][1, 0, 0] = 1.5
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gp, out = root / "g2.npz", root / "o2"
            _write_npz(gp, grid2)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                si.run(gp, out, draws=40, seed=11, block_years=3, chunk=15, repo_root=root)
            self.assertEqual(caught, [])
            _, p2 = _read_csv(out / "season_profiles.csv")
            _, c2 = _read_csv(out / "season_contrasts.csv")
            pm2 = {(r["scope"], r["quantity"], r["metric"], r["season"]): r for r in p2}
            cm2 = {(r["scope"], r["quantity"], r["metric"], r["contrast"]): r for r in c2}
            self.assertTrue(math.isfinite(float(pm2[("2", "ham", "r", "JFM")]["value"])))
            self.assertEqual((pm2[("2", "ham", "r", "JFM")]["ci_low"], pm2[("2", "ham", "r", "JFM")]["ci_high"]), ("", ""))
            self.assertEqual(cm2[("2", "ham", "r", "DJF_minus_JJA")]["sim66_half_width"], "")
            self.assertEqual(cm2[("3", "ham", "r", "DJF_minus_JJA")]["sim22x66_half_width"], "")
            self.assertTrue(math.isfinite(float(cm2[("3", "ham", "r", "DJF_minus_JJA")]["sim66_half_width"])))

        # Case 3: constant 12-season r profile on lead 2 (identical post & truth across 12 seasons; ham varies).
        grid3 = _make_varying_grid(seed=808)
        grid3["truth"][1, :, :] = grid3["truth"][1, 0:1, :].copy()
        grid3["post"][1, :, :] = grid3["post"][1, 0:1, :].copy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gp, out = root / "g3.npz", root / "o3"
            _write_npz(gp, grid3)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                si.run(gp, out, draws=25, seed=5, block_years=3, chunk=10, repo_root=root)
            self.assertEqual(caught, [])
            _, s3 = _read_csv(out / "profile_similarity.csv")
            s3_l2 = next(r for r in s3 if r["scope"] == "2")
            for col in ("profile_r", "profile_r_low", "profile_r_high", "profile_r_first_half_1984_2000", "profile_r_second_half_2001_2017"):
                self.assertEqual(s3_l2[col], "", col)
            self.assertEqual(float(s3_l2["a_season_sd"]), 0.0)
            self.assertEqual(float(s3_l2["a_season_sd_low"]), 0.0)
            self.assertEqual(float(s3_l2["a_season_sd_high"]), 0.0)
            self.assertGreater(float(s3_l2["b_season_sd"]), 0.0)
            self.assertGreater(float(s3_l2["diff_season_sd"]), 0.0)

    def test_validation_truth_guards_output_safety_and_cli(self) -> None:
        np = _require_numpy()
        base = _make_varying_grid(seed=919)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gp = root / "grid.npz"
            _write_npz(gp, dict(base, years=np.asarray(si.YEARS, dtype=np.int64)))
            loaded = si.load_grid(gp)
            self.assertEqual(loaded["truth"].shape, (22, 12, 34))

            # Constant truth rejections (full, half1, half2) + grid schema rejections.
            bad_grids: List[Tuple[str, Dict[str, Any]]] = []
            d_miss = dict(base); d_miss.pop("ham")
            bad_grids.append(("missing_ham", d_miss))
            bad_grids.append(("bad_dtype", dict(base, post=base["post"].astype(np.float32))))
            bad_grids.append(("bad_shape", dict(base, post=base["post"][1:])))
            nan_p = base["post"].copy(); nan_p[2, 2, 2] = np.nan
            bad_grids.append(("nan_post", dict(base, post=nan_p)))
            inf_p = base["ham"].copy(); inf_p[2, 2, 2] = np.inf
            bad_grids.append(("inf_ham", dict(base, ham=inf_p)))
            bad_grids.append(("bad_years_val", dict(base, years=np.arange(1985, 2019, dtype=np.int64))))
            bad_grids.append(("bad_years_bool", dict(base, years=np.ones(34, dtype=bool))))
            bad_grids.append(("bad_years_shape", dict(base, years=np.arange(1984, 2017, dtype=np.int64))))
            t_full = base["truth"].copy(); t_full[3, 1, :] = 1.0
            bad_grids.append(("const_truth_full", dict(base, truth=t_full)))
            t_h1 = base["truth"].copy(); t_h1[3, 1, :17] = 1.0
            bad_grids.append(("const_truth_h1", dict(base, truth=t_h1)))
            t_h2 = base["truth"].copy(); t_h2[3, 1, 17:] = 1.0
            bad_grids.append(("const_truth_h2", dict(base, truth=t_h2)))
            for label, payload in bad_grids:
                p = root / f"bad_{label}.npz"
                _write_npz(p, payload)
                with self.assertRaises(ValueError, msg=label):
                    si.load_grid(p)

            # NaN truth raises ValueError in direct library calls (cell_metrics & _check_truth_variance).
            nan_t = loaded["truth"].copy(); nan_t[0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                si.cell_metrics(loaded["post"], nan_t)
            with self.assertRaises(ValueError):
                si._check_truth_variance(nan_t)

            # Roundoff-constant difference profile (v = u + 0.1) clamps diff_season_sd to exact 0.0 and profile_r == 1.0.
            u_prof = np.linspace(0.2, 0.9, 12, dtype=np.float64)
            v_prof = u_prof + 0.1
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                pr_c, sdu_c, sdv_c, sdd_c = si._profile_stats(u_prof, v_prof)
            self.assertEqual(caught, [])
            self.assertAlmostEqual(float(pr_c), 1.0, places=12)
            self.assertGreater(float(sdu_c), 0.0)
            self.assertAlmostEqual(float(sdv_c), float(sdu_c), places=12)
            self.assertEqual(float(sdd_c), 0.0)

            # Bootstrap draw zero-variance truth raises for all 3 metrics.
            bad_idx = np.zeros((3, si.N_YEARS), dtype=np.intp)
            for metric in si.METRICS:
                with self.assertRaises(ValueError, msg=metric):
                    si.boot_metric_cells({"post": loaded["post"]}, loaded["truth"], bad_idx, metric, chunk=3)

            # Horizon rejections: missing seed, missing key, bad dtype/shape/nan, truth mismatch vs grid & between seeds.
            h_miss = _make_horizon_dir(root / "hm", loaded["truth"])
            (h_miss / "xro" / "S44" / "godas.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                si.load_horizon_xro(h_miss, loaded["truth"])

            for h_lbl, h_payload in (
                ("missing_post", {"truth": loaded["truth"]}),
                ("int_post", {"truth": loaded["truth"], "post": np.zeros_like(loaded["post"], dtype=np.int64)}),
                ("bad_shape", {"truth": loaded["truth"], "post": loaded["post"][:, :, :33]}),
                ("nan_post", {"truth": loaded["truth"], "post": np.where(np.arange(34) == 0, np.nan, loaded["post"])}),
            ):
                hd = _make_horizon_dir(root / f"hb_{h_lbl}", loaded["truth"])
                _write_npz(hd / "xro" / "S42" / "godas.npz", h_payload)
                with self.assertRaises(ValueError, msg=h_lbl):
                    si.load_horizon_xro(hd, loaded["truth"])

            h_gmis = _make_horizon_dir(root / "hg", loaded["truth"])
            t_bad = loaded["truth"].copy(); t_bad[0, 0, 0] += 1e-4
            _write_npz(h_gmis / "xro" / "S42" / "godas.npz", {"truth": t_bad, "post": loaded["post"]})
            with self.assertRaises(ValueError):
                si.load_horizon_xro(h_gmis, loaded["truth"])

            h_smis = _make_horizon_dir(root / "hs", loaded["truth"])
            # Each within 1e-6 of grid, but 1.4e-6 apart from each other.
            _write_npz(h_smis / "xro" / "S42" / "godas.npz", {"truth": loaded["truth"] - 0.7e-6, "post": loaded["post"]})
            _write_npz(h_smis / "xro" / "S43" / "godas.npz", {"truth": loaded["truth"] + 0.7e-6, "post": loaded["post"]})
            with self.assertRaises(ValueError):
                si.load_horizon_xro(h_smis, loaded["truth"])

            # Output guards: results/ guard, existing out, stale .partial, cleanup on error.
            with self.assertRaises(ValueError):
                si.run(gp, root / "results" / "out", draws=10, repo_root=root)
            out_ok = root / "out_ok"
            si.run(gp, out_ok, draws=15, seed=9, block_years=3, chunk=7, repo_root=root)
            self.assertEqual({p.name for p in out_ok.iterdir()}, set(si.OUTPUT_FILES))
            for fn in si.OUTPUT_FILES:
                raw = (out_ok / fn).read_bytes()
                self.assertNotIn(b"\r", raw)
                txt = raw.decode("utf-8")
                self.assertNotIn("-0.0,", txt)
                self.assertNotIn("-0.0\n", txt)
                self.assertIsNone(si._PATHLIKE.search(txt))
                hdr, _ = _read_csv(out_ok / fn)
                self.assertNotIn("year", hdr)
                self.assertFalse(any(str(y) in hdr for y in si.YEARS))

            with self.assertRaises(FileExistsError):
                si.run(gp, out_ok, draws=10, repo_root=root)
            stale_out = root / "stale"
            root.joinpath("stale.partial").mkdir()
            with self.assertRaises(FileExistsError):
                si.run(gp, stale_out, draws=10, repo_root=root)
            fail_out = root / "fail_atomic"
            with mock.patch.object(si.os, "rename", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    si.run(gp, fail_out, draws=10, repo_root=root)
            self.assertFalse(fail_out.exists())
            self.assertFalse(fail_out.with_name(fail_out.name + ".partial").exists())

            # CLI main() end-to-end wiring (without and with --horizon).
            cli_out = root / "cli_out"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = si.main(["--grid", str(gp), "--out", str(cli_out), "--draws", "10", "--seed", "3", "--block-years", "2", "--chunk", "4"])
            self.assertEqual(rc, 0)
            self.assertIn("wrote 3 files to cli_out", stdout.getvalue())
            self.assertEqual({p.name for p in cli_out.iterdir()}, set(si.OUTPUT_FILES))

            h_cli = _make_horizon_dir(root / "h_cli", loaded["truth"])
            cli_hor_out = root / "cli_hor_out"
            stdout_h = io.StringIO()
            with contextlib.redirect_stdout(stdout_h):
                rc_h = si.main(["--grid", str(gp), "--horizon", str(h_cli), "--out", str(cli_hor_out), "--draws", "10", "--seed", "3", "--block-years", "2", "--chunk", "4"])
            self.assertEqual(rc_h, 0)
            self.assertIn("wrote 3 files to cli_hor_out", stdout_h.getvalue())
            self.assertEqual((len(_read_csv(cli_hor_out / "season_profiles.csv")[1]),
                              len(_read_csv(cli_hor_out / "season_contrasts.csv")[1]),
                              len(_read_csv(cli_hor_out / "profile_similarity.csv")[1])), (5400, 1800, 50))


if __name__ == "__main__":
    unittest.main()
