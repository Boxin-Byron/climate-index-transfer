"""Unit and synthetic end-to-end tests for validation/replay_auxiliary.py."""

import contextlib
import csv
import io
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_auxiliary as ra  # noqa: E402

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name == "numpy":
        np = None
    else:
        raise


def setUpModule() -> None:
    if np is None:
        raise unittest.SkipTest("numpy is required")


def _make_monthly(seed: int = 7, gap_olr_idx_2009: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    first = ra.ym_to_stamp(1981, 12)
    last = ra.ym_to_stamp(2017, 10)
    monthly = {}
    for key in ra.ATM_KEYS:
        monthly[key] = {st: float(rng.normal(0.0, 1.0)) for st in range(first, last + 1)}
    if gap_olr_idx_2009:
        for m in range(6, 12):
            monthly["olr_idx_mam"][ra.ym_to_stamp(2009, m)] = None
    return monthly


def _make_grid(seed: int = 11):
    rng = np.random.default_rng(seed)
    truth = rng.normal(0.0, 1.0, size=(ra.N_LEADS, ra.N_MONTHS, ra.N_YEARS))
    post = 0.8 * truth + rng.normal(0.0, 0.3, size=truth.shape)
    return truth.astype(np.float64), post.astype(np.float64)


def _write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(list(header))
        writer.writerows(rows)


def _write_grid_aux_outputs(
    grid_path: Path, scores_dir: Path, truth, post, monthly, n_boot: int = 200
) -> None:
    from scripts import grid_aux as ga

    scores_dir.mkdir(parents=True, exist_ok=True)
    np.savez(str(grid_path), truth=truth, post=post)
    series = {
        key: ga.monthly_to_array(monthly[key], ga.NEED_FIRST, ga.NEED_LAST) for key in ga.ATM_KEYS
    }
    feats = ga.build_windows(series, ga.NEED_FIRST)
    pred, avail, n_train = ga.run_grid_experiments(truth, post, feats, alpha=ra.DEFAULT_ALPHA)
    truth_eval = truth[:, :, ra.EVAL_OFFSET :]
    tab = ga.compute_cell_table(truth_eval, pred, avail)
    sq = ga.squared_errors(pred, truth_eval, avail)
    idx = ga.block_bootstrap_indices(n_boot=n_boot, seed=ra.DEFAULT_SEED)
    counts = ga.counts_from_indices(idx)
    ci = ga.bootstrap_group_cis(sq, avail, counts, chunk=ra.BOOT_CHUNK)
    _write_csv(scores_dir / "cells.csv", ga.CELLS_HEADER, ga.cells_rows(tab))
    _write_csv(scores_dir / "leads.csv", ga.LEADS_HEADER, ga.leads_rows(tab, ci))
    (scores_dir / "yearly_arrays.npz").write_bytes(
        ga.serialize_yearly_arrays(truth_eval, pred, avail, n_train)
    )


class TestCalendar(unittest.TestCase):
    def test_lead_windows_and_cross_year(self) -> None:
        o, w, rel = ra.build_cell_calendar(1, 1, 1984)
        self.assertEqual(o, (1983, 12))
        self.assertEqual(w, ((1983, 9), (1983, 10), (1983, 11)))
        self.assertEqual(rel, (1984, 3))

        o, w, rel = ra.build_cell_calendar(1, 12, 2017)
        self.assertEqual(o, (2017, 11))
        self.assertEqual(w, ((2017, 8), (2017, 9), (2017, 10)))
        self.assertEqual(rel, (2018, 2))

        o, w, rel = ra.build_cell_calendar(7, 12, 2000)
        self.assertEqual(o, (2000, 6))
        self.assertEqual(w, ((2000, 3), (2000, 4), (2000, 5)))
        self.assertEqual(rel, (2001, 3))
        self.assertEqual(max(ra.eligible_train_years(7, 12, 2000)), 1998)

        o, w, _ = ra.build_cell_calendar(23, 1, 1984)
        self.assertEqual(o, (1982, 3))
        self.assertEqual(w, ((1981, 12), (1982, 1), (1982, 2)))

    def test_cutoff_lead23_vs_lead22(self) -> None:
        self.assertEqual(max(ra.eligible_train_years(23, 1, 2000)), 1997)
        self.assertEqual(max(ra.eligible_train_years(22, 1, 2000)), 1998)

    def test_stamp_parity_and_validation(self) -> None:
        from scripts import nino_auxiliary as aux

        self.assertEqual(ra.ym_to_stamp(1984, 1), 1984 * 12)
        for y in (1981, 1984, 2000, 2017):
            for m in (1, 6, 12):
                self.assertEqual(ra.ym_to_stamp(y, m), aux.stamp(y, m))
        for bad_y, bad_m in ((2000, 0), (2000, 13), (2000, True), (False, 3), (2000, 1.0)):
            with self.assertRaises(ValueError):
                ra.ym_to_stamp(bad_y, bad_m)


class TestMissingMask(unittest.TestCase):
    def test_common_mask_and_gap_propagation(self) -> None:
        truth, post = _make_grid(seed=21)
        monthly = _make_monthly(seed=22, gap_olr_idx_2009=True)
        monthly["soi_mam"][ra.ym_to_stamp(1990, 4)] = None

        feats = ra.build_features(monthly)
        # L=1, M=12, Y=2009 uses 2009-08..2009-10 (inside olr_idx_mam gap).
        self.assertTrue(math.isnan(feats[ra.ATM_KEYS.index("olr_idx_mam"), 0, 11, 2009 - 1984]))
        # L=7, M=12, Y=2009 uses MAM 2009-03..2009-05 (outside gap).
        self.assertTrue(math.isfinite(feats[ra.ATM_KEYS.index("olr_idx_mam"), 6, 11, 2009 - 1984]))
        # L=7, M=12, Y=1990 uses MAM 1990-03..1990-05 (hits missing soi_mam 1990-04).
        self.assertTrue(math.isnan(feats[ra.ATM_KEYS.index("soi_mam"), 6, 11, 1990 - 1984]))

        pred, avail, n_train = ra.recompute_grid(truth, post, feats)
        self.assertFalse(bool(avail[0, 11, 2009 - 2000]))
        self.assertEqual(int(n_train[0, 11, 2009 - 2000]), 0)
        self.assertTrue(bool(np.all(np.isnan(pred[0, 11, :, 2009 - 2000]))))

        # Every unavailable test year keeps NaN across all 9 experiments and n_train == 0.
        self.assertGreater(int(avail.size - avail.sum()), 0)
        self.assertTrue(bool(np.all(n_train[~avail] == 0)))
        mask4 = np.broadcast_to(avail[:, :, None, :], pred.shape)
        self.assertTrue(bool(np.all(np.isnan(pred[~mask4]))))
        self.assertTrue(bool(np.all(np.isfinite(pred[mask4]))))

        # Missing training year 1990 reduces n_train by 1 for L=7, M=12, Y=2000.
        full_n = len(ra.eligible_train_years(7, 12, 2000))
        self.assertTrue(bool(avail[6, 11, 0]))
        self.assertEqual(int(n_train[6, 11, 0]), full_n - 1)

    def test_missing_calendar_key_rejected(self) -> None:
        monthly = _make_monthly(seed=23)
        del monthly["soi_mam"][ra.ym_to_stamp(1981, 12)]
        with self.assertRaises(ValueError):
            ra.build_features(monthly)


class TestRidge(unittest.TestCase):
    def test_matches_normal_equations_and_invariances(self) -> None:
        rng = np.random.default_rng(31)
        x_tr = rng.normal(2.0, 3.0, size=(20, 4))
        y_tr = rng.normal(1.0, 2.0, size=(20,))
        x_te = rng.normal(2.0, 3.0, size=(4,))
        for alpha in (0.05, 0.1, 1.5):
            mu = x_tr.mean(axis=0)
            sd = x_tr.std(axis=0, ddof=0)
            xs = (x_tr - mu) / sd
            xts = (x_te - mu) / sd
            y_bar = y_tr.mean()
            n, p = xs.shape
            w = np.linalg.solve((xs.T @ xs) / n + alpha * np.eye(p), (xs.T @ (y_tr - y_bar)) / n)
            expected = float(y_bar + xts @ w)
            got = ra.solve_ridge_lstsq(x_tr, y_tr, x_te, alpha=alpha)
            self.assertAlmostEqual(got, expected, delta=1e-12)

        base = ra.solve_ridge_lstsq(x_tr, y_tr, x_te, alpha=0.1)
        shifted = ra.solve_ridge_lstsq(x_tr, y_tr + 7.5, x_te, alpha=0.1)
        self.assertAlmostEqual(shifted, base + 7.5, delta=1e-12)

        x_tr_scaled = x_tr.copy()
        x_te_scaled = x_te.copy()
        x_tr_scaled[:, 1] *= 100.0
        x_te_scaled[1] *= 100.0
        self.assertAlmostEqual(
            ra.solve_ridge_lstsq(x_tr_scaled, y_tr, x_te_scaled, alpha=0.1), base, delta=1e-12
        )

    def test_rejects_degenerate_and_nonfinite(self) -> None:
        rng = np.random.default_rng(32)
        x_tr = rng.normal(0.0, 1.0, size=(10, 2))
        y_tr = rng.normal(0.0, 1.0, size=(10,))
        x_te = rng.normal(0.0, 1.0, size=(2,))

        x_const = x_tr.copy()
        x_const[:, 0] = 3.0
        with self.assertRaises(ValueError):
            ra.solve_ridge_lstsq(x_const, y_tr, x_te)

        for bad_val in (np.nan, np.inf):
            xb = x_tr.copy()
            xb[0, 0] = bad_val
            yb = y_tr.copy()
            yb[0] = bad_val
            tb = x_te.copy()
            tb[0] = bad_val
            with self.assertRaises(ValueError):
                ra.solve_ridge_lstsq(xb, y_tr, x_te)
            with self.assertRaises(ValueError):
                ra.solve_ridge_lstsq(x_tr, yb, x_te)
            with self.assertRaises(ValueError):
                ra.solve_ridge_lstsq(x_tr, y_tr, tb)

        for bad_alpha in (0.0, -0.1, np.nan, True):
            with self.assertRaises(ValueError):
                ra.solve_ridge_lstsq(x_tr, y_tr, x_te, alpha=bad_alpha)


class TestNegCtrl(unittest.TestCase):
    def test_roll1_with_gap_in_training_fold(self) -> None:
        truth, post = _make_grid(seed=41)
        monthly = _make_monthly(seed=42)
        monthly["soi_mam"][ra.ym_to_stamp(1990, 4)] = None
        feats = ra.build_features(monthly)
        pred, avail, n_train = ra.recompute_grid(truth, post, feats)

        li, k, ei, yi = 6, 11, 0, ra.EVAL_OFFSET
        valid = (
            np.isfinite(truth[li, k])
            & np.isfinite(post[li, k])
            & np.all(np.isfinite(feats[:, li, k, :]), axis=0)
        )
        tr_idx = [
            y - ra.FIRST_YEAR
            for y in ra.eligible_train_years(7, 12, 2000)
            if valid[y - ra.FIRST_YEAR]
        ]
        self.assertNotIn(1990 - ra.FIRST_YEAR, tr_idx)
        self.assertEqual(int(n_train[li, k, ei]), len(tr_idx))
        self.assertTrue(bool(avail[li, k, ei]))

        cols = ra.EXP_SPECS[7][1]  # B4_joint_negctrl
        pool = {"ocean": post[li, k], **{key: feats[j, li, k] for j, key in enumerate(ra.ATM_KEYS)}}
        mat = np.column_stack([pool[c] for c in cols])
        x_tr = mat[tr_idx].copy()
        y_tr = truth[li, k, tr_idx].copy()
        x_te = mat[yi].copy()
        x_neg = x_tr.copy()
        x_neg[:, 1:] = np.roll(x_tr[:, 1:], shift=1, axis=0)

        np.testing.assert_array_equal(x_neg[:, 0], x_tr[:, 0])
        exp_neg = ra.solve_ridge_lstsq(x_neg, y_tr, x_te, alpha=ra.DEFAULT_ALPHA)
        exp_joint = ra.solve_ridge_lstsq(x_tr, y_tr, x_te, alpha=ra.DEFAULT_ALPHA)
        self.assertAlmostEqual(float(pred[li, k, 7, ei]), exp_neg, delta=1e-12)
        self.assertAlmostEqual(float(pred[li, k, 6, ei]), exp_joint, delta=1e-12)
        self.assertNotAlmostEqual(exp_neg, exp_joint, delta=1e-6)


class TestEndToEndReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)
        cls.grid_path = cls.base / "grid.npz"
        cls.scores_dir = cls.base / "scores"
        cls.truth, cls.post = _make_grid(seed=51)
        cls.monthly = _make_monthly(seed=52, gap_olr_idx_2009=True)
        _write_grid_aux_outputs(
            cls.grid_path, cls.scores_dir, cls.truth, cls.post, cls.monthly, n_boot=200
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _clone_scores(self, name: str) -> Path:
        dst = self.base / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.scores_dir, dst)
        return dst

    def test_synthetic_replay_pass_and_chunk_invariance(self) -> None:
        res = ra.verify_run(self.grid_path, self.scores_dir, monthly=self.monthly, n_boot=200)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["cells"], 276)
        self.assertEqual(res["valid_cell_years"] + res["missing_cell_years"], 276 * 18)
        self.assertGreater(res["missing_cell_years"], 0)
        self.assertEqual(res["predictions"], res["valid_cell_years"] * 9)
        self.assertLess(res["max_abs_diff"], 1e-8)
        self.assertEqual(res["score_items"], 2484 * 6 + 216 * 8)

        res_c = ra.verify_run(
            self.grid_path, self.scores_dir, monthly=self.monthly, n_boot=200, chunk=70
        )
        self.assertEqual(res_c["status"], "PASS")
        self.assertLess(res_c["max_abs_diff"], 1e-8)

    def _save_tampered_npz(self, dst: Path, mutate) -> None:
        with np.load(str(dst / "yearly_arrays.npz"), allow_pickle=False) as d:
            arrays = {k: d[k].copy() for k in d.files}
        mutate(arrays)
        np.savez(str(dst / "yearly_arrays.npz"), **arrays)

    def test_tamper_yearly_arrays(self) -> None:
        with np.load(str(self.scores_dir / "yearly_arrays.npz"), allow_pickle=False) as d:
            avail = d["avail"]
        v_idx = tuple(int(x[0]) for x in np.where(avail))
        m_idx = tuple(int(x[0]) for x in np.where(~avail))

        # (a) perturb one valid prediction by +1e-5
        dst = self._clone_scores("t_pred_delta")
        self._save_tampered_npz(
            dst,
            lambda a: a["pred"].__setitem__(
                (v_idx[0], v_idx[1], 0, v_idx[2]), a["pred"][v_idx[0], v_idx[1], 0, v_idx[2]] + 1e-5
            ),
        )
        with self.assertRaises(ValueError):
            ra.verify_run(self.grid_path, dst, monthly=self.monthly, n_boot=200)

        # (b) replace one unavailable NaN prediction with 0.0
        dst = self._clone_scores("t_unavail_zero")
        self._save_tampered_npz(
            dst, lambda a: a["pred"].__setitem__((m_idx[0], m_idx[1], 0, m_idx[2]), 0.0)
        )
        with self.assertRaises(ValueError):
            ra.verify_run(self.grid_path, dst, monthly=self.monthly, n_boot=200)

        # (c) replace one valid prediction with inf and nan
        for label, bad_val in (("t_valid_inf", np.inf), ("t_valid_nan", np.nan)):
            dst = self._clone_scores(label)
            self._save_tampered_npz(
                dst,
                lambda a, bv=bad_val: a["pred"].__setitem__((v_idx[0], v_idx[1], 0, v_idx[2]), bv),
            )
            with self.assertRaises(ValueError):
                ra.verify_run(self.grid_path, dst, monthly=self.monthly, n_boot=200)

        # (d) alter n_train by +1
        dst = self._clone_scores("t_ntrain")
        self._save_tampered_npz(
            dst, lambda a: a["n_train"].__setitem__(v_idx, a["n_train"][v_idx] + 1)
        )
        with self.assertRaises(ValueError):
            ra.verify_run(self.grid_path, dst, monthly=self.monthly, n_boot=200)

    def test_tamper_cells_and_leads_csv(self) -> None:
        # (e) cells.csv metric +1e-4, "NaN", and "inf"
        for label, repl in (
            ("t_cells_num", lambda s: f"{float(s) + 1e-4:.8f}"),
            ("t_cells_nan", lambda _: "NaN"),
            ("t_cells_inf", lambda _: "inf"),
        ):
            dst = self._clone_scores(label)
            with (dst / "cells.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            rows[1][4] = repl(rows[1][4])
            _write_csv(dst / "cells.csv", rows[0], rows[1:])
            with self.assertRaises(ValueError):
                ra.verify_run(self.grid_path, dst, monthly=self.monthly, n_boot=200)

        # (f) leads.csv row "2-23" raw_lo +1e-4
        dst = self._clone_scores("t_leads_ci")
        with (dst / "leads.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        raw_lo_col = ra.LEADS_HEADER.index("raw_lo")
        target = next(r for r in rows[1:] if r[0] == "2-23" and r[1] == "B1_soi")
        target[raw_lo_col] = f"{float(target[raw_lo_col]) + 1e-4:.8f}"
        _write_csv(dst / "leads.csv", rows[0], rows[1:])
        with self.assertRaises(ValueError):
            ra.verify_run(self.grid_path, dst, monthly=self.monthly, n_boot=200)

    def test_cli_exit_codes_and_no_path_leak(self) -> None:
        buf = io.StringIO()
        missing = self.base / "nonexistent_scores"
        with (
            mock.patch.object(ra, "_load_sources", return_value=self.monthly),
            contextlib.redirect_stdout(buf),
        ):
            rc = ra.main(["--grid", str(self.grid_path), "--scores", str(missing)])
        out = buf.getvalue().strip()
        self.assertEqual(rc, 1)
        self.assertTrue(out.startswith("FAIL:"))
        self.assertNotIn(str(self.base), out)

        orig_verify = ra.verify_run
        buf = io.StringIO()
        with (
            mock.patch.object(ra, "_load_sources", return_value=self.monthly),
            mock.patch.object(
                ra, "verify_run", side_effect=lambda g, s, e, a: orig_verify(g, s, e, a, n_boot=200)
            ),
            contextlib.redirect_stdout(buf),
        ):
            rc = ra.main(["--grid", str(self.grid_path), "--scores", str(self.scores_dir)])
        lines = buf.getvalue().splitlines()
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines), 1)
        self.assertIn("cells=276", lines[0])
        self.assertIn("status=PASS", lines[0])
        self.assertNotIn(str(self.base), lines[0])


if __name__ == "__main__":
    unittest.main()
