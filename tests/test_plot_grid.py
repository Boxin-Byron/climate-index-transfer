"""Unit tests for scripts/plot_grid.py using only small synthetic CSV files in a temp dir."""
import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import numpy as np
    import matplotlib
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "matplotlib"):
        raise
    raise unittest.SkipTest("Grid figures require NumPy and Matplotlib") from exc
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

import plot_grid as pg  # noqa: E402

SEASONS_2 = pg.SEASONS_2
SEASONS_3 = pg.SEASONS_3
OCEAN_METHODS = ("pre", "post", "scratch", "ham", "persistence", "zero")
ATM_EXPS = ("B0_raw", "B0_cal", "B1_soi", "B2_slp", "B3_olr_boxes", "B3_olr_index",
            "B4_joint", "B4_joint_negctrl", "B12_pressure")
WINTER_EXPS = ATM_EXPS[1:]
WINTER_HEADER = ["member", "experiment", "compare", "n_test", "rmse_diff", "rmse_ci95_low",
                 "rmse_ci95_high", "crosses_zero"]


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow(row)


def _r(method, lead, month):
    base = {"post": 0.80, "pre": 0.75, "ham": 0.78, "scratch": 0.70, "persistence": 0.5}[method]
    return base - 0.02 * lead + 0.01 * ((month * 7 + lead) % 5) - 0.1 * (lead > 18)


def _rmse(method, lead, month):
    return 0.4 + 0.02 * lead + 0.01 * month + (0.05 if method == "ham" else 0.0)


def make_ocean(d, blank_r_lead=None, dup_lead_row=False, blank_rmse=False, bad_delta=False,
               nan_cell=None, blank_trio=None, partial_blank=None, write_paired=True):
    """nan_cell / blank_trio / partial_blank are (lead, month) tuples."""
    d = Path(d)
    leads_rows, cell_rows, pc_rows = [], [], []
    for lead in range(1, 24):
        tm = 2 if lead == 1 else 3
        names = SEASONS_2 if lead == 1 else SEASONS_3
        for m in OCEAN_METHODS:
            if m == "zero":
                r = ""
            elif lead == blank_r_lead and m == "post":
                r = ""
            else:
                r = repr(float(np.mean([_r(m, lead, k) for k in range(1, 13)])))
            rmse = "" if (blank_rmse and lead == 5 and m == "ham") else \
                repr(float(np.mean([_rmse(m, lead, k) for k in range(1, 13)])))
            leads_rows.append([lead, m, tm, 12, r, rmse, 0.3, 0.0, 1.0])
            for month in range(1, 13):
                if m == "zero" or (m == "post" and nan_cell == (lead, month)):
                    cr = ""
                else:
                    cr = repr(float(_r(m, lead, month)))
                cell_rows.append([lead, month, names[month - 1], tm, m, 34, cr,
                                  repr(float(_rmse(m, lead, month))), 0.3, 0.0, 1.0])
        for month in range(1, 13):
            dr = _r("post", lead, month) - _r("ham", lead, month)
            if bad_delta and lead == 7 and month == 3:
                dr += 1e-3
            d_s = repr(dr)
            lo_s = repr(dr - 0.05)
            hi_s = repr(dr + 0.05 if month % 2 else dr + 0.2)
            if (lead, month) in (nan_cell, blank_trio):
                d_s = lo_s = hi_s = ""
            if (lead, month) == partial_blank:
                lo_s = ""
            pc_rows.append([lead, month, names[month - 1], tm, 3, d_s, lo_s, hi_s,
                            0.0, -0.1, 0.1])
            pc_rows.append([lead, month, names[month - 1], tm, 2, repr(dr),
                            repr(dr - 0.2), repr(dr + 0.2), 0.0, -0.1, 0.1])
    if dup_lead_row:
        leads_rows.append(list(leads_rows[0]))
    write_csv(d / "leads.csv", ["lead", "method", "target_months", "n_seasons", "r", "rmse",
                                "mae", "bias", "sd_ratio"], leads_rows)
    write_csv(d / "cells.csv", ["lead", "month", "season", "target_months", "method", "n", "r",
                                "rmse", "mae", "bias", "sd_ratio"], cell_rows)
    if write_paired:
        write_csv(d / "paired_cells.csv",
                  ["lead", "month", "season", "target_months", "block_years", "delta_r",
                   "r_low", "r_high", "delta_rmse", "rmse_low", "rmse_high"], pc_rows)


def make_atm(d, extra_label=None, bad_cells=False):
    d = Path(d)
    header = ["lead", "experiment", "cells", "n_mean", "rmse", "delta_raw", "raw_lo", "raw_hi",
              "delta_cal", "cal_lo", "cal_hi"]
    rows = []
    labels = [str(L) for L in range(1, 24)] + [pg.OVERALL_LABEL]
    if extra_label:
        labels.append(extra_label)
    for label in labels:
        cells = 264 if label == pg.OVERALL_LABEL else 12
        if bad_cells and label == "3":
            cells = 11
        for k, exp in enumerate(ATM_EXPS):
            dv = 0.0 if exp == "B0_raw" else -0.02 * (k % 4) + 0.003 * (
                int(label[0]) % 3 if label[0].isdigit() else 0)
            if label == pg.OVERALL_LABEL:
                dv = 99.0  # must never be plotted
            rows.append([label, exp, cells, "17.5", "0.5", repr(dv), -0.1, 0.1, 0.0, -0.1, 0.1])
    write_csv(d / "leads.csv", header, rows)


def make_winter(d, n_test=18, drop=None, point_outside_ci=True):
    d = Path(d)
    rows = []
    for member in ("ens3_mean", "seed_42"):
        for comp in ("B0_raw", "B0_cal"):
            for k, exp in enumerate(WINTER_EXPS + ("B0_raw",)):
                if exp == comp:
                    continue
                if comp == "B0_cal" and exp == "B0_raw":
                    continue
                if exp == drop and member == "ens3_mean" and comp == "B0_raw":
                    continue
                d0 = -0.01 * k
                lo, hi = d0 - 0.03, d0 + 0.04
                if point_outside_ci and exp == "B3_olr_index":
                    lo, hi = d0 + 0.01, d0 + 0.05  # point below its interval
                rows.append([member, exp, comp, n_test, repr(d0), repr(lo), repr(hi), "true"])
    rows.append(["ens3_mean", "B4_joint_negctrl", "B4_joint", 18, "0.01", "-0.02", "0.04", "true"])
    write_csv(d / "paired.csv", WINTER_HEADER, rows)
    write_csv(d / "metrics.csv", ["member", "experiment", "n_test", "rmse"],
              [["ens3_mean", "B0_raw", 18, 0.5]])


class PlotGridTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ocean = self.root / "ocean"
        self.atm = self.root / "atm"
        self.winter = self.root / "winter"
        self.out = self.root / "figures"
        for p in (self.ocean, self.atm, self.winter):
            p.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _args(self):
        return ["--ocean", str(self.ocean), "--atm", str(self.atm), "--winter", str(self.winter),
                "--out", str(self.out)]

    def _make_all(self, **kw):
        make_ocean(self.ocean, **kw.get("ocean", {}))
        make_atm(self.atm, **kw.get("atm", {}))
        make_winter(self.winter, **kw.get("winter", {}))

    def _run_main(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = pg.main(self._args())
        return rc, out.getvalue(), err.getvalue()

    # ---------------------------------------------------------------- happy path
    def test_end_to_end_writes_three_pngs(self):
        self._make_all()
        rc, out, err = self._run_main()
        self.assertEqual(rc, 0)
        self.assertEqual(out.split(), list(pg.FIGURE_FILES))
        self.assertNotIn(str(self.root), err)
        for name in pg.FIGURE_FILES:
            data = (self.out / name).read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG"))
            self.assertGreater(len(data), 5000)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), sorted(pg.FIGURE_FILES))

    def test_fig2_renders_with_overlay_and_footnote_text(self):
        # Regression: the footnote contains a literal "95%" and must not be %-formatted.
        self._make_all()
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        overlay = pg.load_paired_cells(self.ocean / "paired_cells.csv", cells)
        self.assertIsNotNone(overlay)
        notes = " ".join(pg.season_footnotes(cells, overlay))
        self.assertIn("95% 3-year block-bootstrap", notes)
        self.assertIn("not corrected for multiple comparisons", notes)
        self.assertIn("Lead 1 uses two-month targets and is omitted", notes)
        path = self.root / "fig2.png"
        pg.plot_season_skill(cells, overlay, path)
        self.assertGreater(path.stat().st_size, 5000)

    def test_blank_r_is_a_gap_not_an_error(self):
        self._make_all(ocean={"blank_r_lead": 9})
        leads = pg.load_ocean_leads(self.ocean / "leads.csv")
        self.assertTrue(np.isnan(leads["post"]["r"][8]))
        self.assertEqual(int(np.isnan(leads["post"]["r"]).sum()), 1)
        notes = " ".join(pg.lead_footnotes(leads))
        self.assertIn("r undefined for 1 lead(s)", notes)
        rc, _, _ = self._run_main()
        self.assertEqual(rc, 0)

    def test_ci_need_not_contain_point(self):
        self._make_all(winter={"point_outside_ci": True})
        rows = pg.load_winter_paired(self.winter / "paired.csv")
        olr = [r for r in rows if r[0] == "B3_olr_index"][0]
        self.assertFalse(olr[2] <= olr[1] <= olr[3])

    # ---------------------------------------------------------------- shapes/keys
    def test_cells_exclude_lead_one_and_check_seasons(self):
        self._make_all()
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        self.assertEqual(cells["post"].shape, (22, 12))
        self.assertEqual(cells["ham"].shape, (22, 12))
        self.assertAlmostEqual(cells["post"][0, 0], _r("post", 2, 1))  # row 0 = lead 2
        self.assertAlmostEqual(cells["post"][-1, -1], _r("post", 23, 12))  # last row = lead 23
        self.assertTrue(np.isfinite(pg.cell_delta_r(cells)).all())

    def test_delta_sign_and_symmetric_norm_limits(self):
        post = np.full((22, 12), 0.6)
        ham = post.copy()
        ham[0, 0] = 0.72  # post - ham = -0.12 (Ham higher)
        ham[1, 1] = 0.53  # post - ham = +0.07 (FNO higher)
        cells = {"post": post, "ham": ham}
        delta = pg.cell_delta_r(cells)
        self.assertLess(delta[0, 0], 0.0)
        self.assertGreater(delta[1, 1], 0.0)
        vmin, vmax, lim = pg.season_limits(cells)
        self.assertAlmostEqual(lim, 0.15)
        self.assertLessEqual(vmin, 0.0)
        self.assertLessEqual(vmax, 1.0)
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        self.assertAlmostEqual(float(norm(0.0)), 0.5)
        self.assertAlmostEqual(float(norm(-lim)), 0.0)
        self.assertAlmostEqual(float(norm(lim)), 1.0)

    def test_synthetic_delta_is_positive(self):
        self._make_all()
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        self.assertTrue((pg.cell_delta_r(cells) > 0.0).all())

    def test_nan_cell_is_hatched_listed_and_rendered(self):
        self._make_all(ocean={"nan_cell": (6, 2)})
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        self.assertTrue(np.isnan(cells["post"][4, 1]))  # lead 6 -> row 4, month 2 -> col 1
        self.assertTrue(np.isnan(pg.cell_delta_r(cells)[4, 1]))
        overlay = pg.load_paired_cells(self.ocean / "paired_cells.csv", cells)
        self.assertEqual(overlay[1], 1)  # blank interval trio where r is undefined
        notes = " ".join(pg.season_footnotes(cells, overlay))
        self.assertIn("Hatched grey = undefined correlation", notes)
        self.assertIn("L6 FMA", notes)
        rc, _, _ = self._run_main()
        self.assertEqual(rc, 0)

    def test_aggregate_row_is_dropped_and_b0_cal_loaded(self):
        self._make_all()
        atm = pg.load_atm_leads(self.atm / "leads.csv")
        self.assertIn("B0_cal", atm["delta"])
        for exp in pg.PANEL_B_EXPS + ("B0_cal",):
            self.assertEqual(atm["delta"][exp].shape, (23,))
            self.assertTrue((np.abs(atm["delta"][exp]) < 1.0).all())  # aggregate was 99.0
        self.assertAlmostEqual(atm["n_min"], 17.5)

    def test_unexpected_lead_label_raises(self):
        self._make_all(atm={"extra_label": "2-24"})
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.load_atm_leads(self.atm / "leads.csv")
        self.assertIn("leads.csv", str(cm.exception))

    def test_wrong_cell_count_raises(self):
        self._make_all(atm={"bad_cells": True})
        with self.assertRaises(pg.PlotDataError):
            pg.load_atm_leads(self.atm / "leads.csv")

    # ---------------------------------------------------------------- integrity
    def test_duplicate_key_raises(self):
        self._make_all(ocean={"dup_lead_row": True})
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.load_ocean_leads(self.ocean / "leads.csv")
        self.assertIn("duplicate", str(cm.exception))

    def test_blank_rmse_raises(self):
        self._make_all(ocean={"blank_rmse": True})
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.load_ocean_leads(self.ocean / "leads.csv")
        self.assertIn("rmse", str(cm.exception))

    def test_missing_file_and_column_raise(self):
        self._make_all()
        (self.ocean / "leads.csv").unlink()
        with self.assertRaises(pg.PlotDataError):
            pg.load_ocean_leads(self.ocean / "leads.csv")
        write_csv(self.ocean / "leads.csv", ["lead", "method"], [[1, "post"]])
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.load_ocean_leads(self.ocean / "leads.csv")
        self.assertIn("missing column", str(cm.exception))

    def test_winter_requires_experiments_and_n_test(self):
        self._make_all(winter={"drop": "B4_joint"})
        with self.assertRaises(pg.PlotDataError):
            pg.load_winter_paired(self.winter / "paired.csv")
        make_winter(self.winter, drop="B0_cal")
        with self.assertRaisesRegex(pg.PlotDataError, "B0_cal"):
            pg.load_winter_paired(self.winter / "paired.csv")
        make_winter(self.winter, n_test=17)
        with self.assertRaises(pg.PlotDataError):
            pg.load_winter_paired(self.winter / "paired.csv")

    def test_winter_excludes_negctrl_and_orders_reference_last(self):
        self._make_all()
        names = [r[0] for r in pg.load_winter_paired(self.winter / "paired.csv")]
        self.assertFalse(any("negctrl" in n for n in names))
        self.assertNotIn("B0_raw", names)
        self.assertEqual(names[-1], "B0_cal")

    def test_paired_cells_inconsistency_raises(self):
        self._make_all(ocean={"bad_delta": True})
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.load_paired_cells(self.ocean / "paired_cells.csv", cells)
        self.assertIn("delta_r", str(cm.exception))

    def test_paired_cells_overlay_mask(self):
        self._make_all()
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        excl, n_undef = pg.load_paired_cells(self.ocean / "paired_cells.csv", cells)
        self.assertEqual(excl.shape, (22, 12))
        self.assertEqual(n_undef, 0)
        self.assertTrue(excl.dtype == bool)

    def test_blank_interval_trio_allowed_partial_blank_raises(self):
        self._make_all(ocean={"blank_trio": (4, 5)})
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        excl, n_undef = pg.load_paired_cells(self.ocean / "paired_cells.csv", cells)
        self.assertEqual(n_undef, 1)
        self.assertFalse(excl[2, 4])  # lead 4 -> row 2, month 5 -> col 4: no dot
        notes = " ".join(pg.season_footnotes(cells, (excl, n_undef)))
        self.assertIn("Interval undefined (blank) in 1 cell(s)", notes)
        make_ocean(self.ocean, partial_blank=(4, 5))
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.load_paired_cells(self.ocean / "paired_cells.csv", cells)
        self.assertIn("all blank or all numeric", str(cm.exception))

    # ---------------------------------------------------------------- optional inputs
    def test_missing_paired_cells_is_noted(self):
        self._make_all(ocean={"write_paired": False})
        cells = pg.load_ocean_cells(self.ocean / "cells.csv")
        self.assertIsNone(pg.load_paired_cells(self.ocean / "paired_cells.csv", cells))
        notes = " ".join(pg.season_footnotes(cells, None))
        self.assertIn("Significance dots unavailable", notes)
        rc, _, err = self._run_main()
        self.assertEqual(rc, 0)
        self.assertIn("paired_cells.csv", err)
        self.assertNotIn(str(self.root), err)

    def test_missing_b1_soi_is_noted(self):
        self._make_all(winter={"drop": "B1_soi"})
        rows = pg.load_winter_paired(self.winter / "paired.csv")
        atm = pg.load_atm_leads(self.atm / "leads.csv")
        self.assertIn("B1_soi is not present", " ".join(pg.predictor_footnotes(atm, rows)))
        rc, _, err = self._run_main()
        self.assertEqual(rc, 0)
        self.assertIn("B1_soi", err)

    def test_predictor_footnote_content(self):
        self._make_all()
        rows = pg.load_winter_paired(self.winter / "paired.csv")
        atm = pg.load_atm_leads(self.atm / "leads.csv")
        notes = " ".join(pg.predictor_footnotes(atm, rows))
        self.assertIn("Mar\u2013May", notes)
        self.assertIn("B0_cal", notes)
        self.assertIn("B4_joint_negctrl", notes)
        self.assertIn("no intervals", notes)
        self.assertNotIn("B1_soi is not present", notes)

    # ---------------------------------------------------------------- hygiene
    def test_failure_leaves_existing_outputs_untouched(self):
        self._make_all()
        self.out.mkdir()
        (self.out / "lead_skill.png").write_bytes(b"old")
        (self.atm / "leads.csv").unlink()
        with self.assertRaises(pg.PlotDataError):
            pg.main(self._args())
        self.assertEqual((self.out / "lead_skill.png").read_bytes(), b"old")

    def test_render_failure_leaves_old_pngs_and_no_temp_dir(self):
        self._make_all()
        self.out.mkdir()
        for name in pg.FIGURE_FILES:
            (self.out / name).write_bytes(b"old")

        def boom(*args, **kwargs):
            raise RuntimeError("synthetic render failure")

        original = pg.plot_season_skill
        pg.plot_season_skill = boom
        try:
            with self.assertRaises(RuntimeError):
                self._run_main()
        finally:
            pg.plot_season_skill = original
        for name in pg.FIGURE_FILES:
            self.assertEqual((self.out / name).read_bytes(), b"old")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), sorted(pg.FIGURE_FILES))

    def test_error_messages_contain_no_directory(self):
        self._make_all()
        (self.atm / "leads.csv").unlink()
        with self.assertRaises(pg.PlotDataError) as cm:
            pg.main(self._args())
        self.assertNotIn(str(self.root), str(cm.exception))


if __name__ == "__main__":
    unittest.main()
