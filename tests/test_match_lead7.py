"""Unit tests for validation.match_lead7 using purely synthetic fixtures."""

from __future__ import annotations

import contextlib
import csv
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if np is not None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from scripts.grid_aux import EXP_NAMES  # noqa: E402
    from validation import match_lead7 as m7  # noqa: E402
    from validation.audit_residual_pairs import (  # noqa: E402
        ADAPTER_SEEDS,
        OCEAN_SEEDS,
        PRED_HEADER,
        PRIMARY_STEP,
        SEASONS,
        YEARS,
    )

_O_OFFSETS = (-0.07, 0.0, 0.07)
_A_OFFSETS = (-0.03, 0.0, 0.03)
_ZERO_OFFSETS = (0.0, 0.0, 0.0)


def _read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _write_npz(
    path: Path, truth_all, pred_all, avail_all, eval_years=None, experiments=None
) -> None:
    if eval_years is None:
        eval_years = np.asarray(YEARS, dtype=np.int64)
    if experiments is None:
        experiments = np.asarray(EXP_NAMES)
    np.savez(
        str(path),
        truth=truth_all,
        pred=pred_all,
        avail=avail_all,
        eval_years=eval_years,
        experiments=experiments,
    )


def _write_batch(
    root: Path,
    truth,
    variants,
    o_offsets=_O_OFFSETS,
    a_offsets=_A_OFFSETS,
) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for yi, year in enumerate(YEARS):
        for si, oseed in enumerate(OCEAN_SEEDS):
            for ai, aseed in enumerate(ADAPTER_SEEDS):
                tdir = root / f"Y{year}-S{oseed}-A{aseed}"
                tdir.mkdir()
                with (tdir / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh, lineterminator="\n")
                    writer.writerow(PRED_HEADER)
                    for k in range(12):
                        t_val = repr(float(truth[k, yi]))
                        for vname, arr in variants.items():
                            if vname == "raw":
                                step = 0
                                p_val = float(arr[k, yi]) + o_offsets[si]
                            else:
                                step = PRIMARY_STEP
                                p_val = float(arr[k, yi]) + o_offsets[si] + a_offsets[ai]
                            writer.writerow(
                                [year, k + 1, oseed, aseed, vname, step, t_val, repr(p_val)]
                            )


def _build_base_arrays():
    truth_all = np.zeros((23, 12, 18), dtype=np.float64)
    pred_all = np.zeros((23, 12, len(EXP_NAMES), 18), dtype=np.float64)
    avail_all = np.ones((23, 12, 18), dtype=bool)
    for k in range(12):
        for y in range(18):
            truth_all[6, k, y] = (
                math.sin(0.5 * (k + 1) + 0.7 * y)
                + 0.15 * math.cos(1.1 * y - 0.3 * k)
                + 0.05 * (k - 5.5)
            )
    avail_all[6] = m7.EXPECTED_AVAIL.copy()
    for i in range(len(EXP_NAMES)):
        for k in range(12):
            for y in range(18):
                pred_all[6, k, i, y] = (
                    truth_all[6, k, y]
                    + 0.12 * (i + 1) * math.cos(0.45 * y + 0.6 * k + 0.3 * i)
                    + 0.04 * (i - 4.0)
                )
        pred_all[6, :, i, :][~m7.EXPECTED_AVAIL] = np.nan

    t7 = truth_all[6]
    b0_raw = pred_all[6, :, EXP_NAMES.index("B0_raw"), :].copy()
    b0_raw_finite = np.where(m7.EXPECTED_AVAIL, b0_raw, 0.25)

    def _mk(scale: float, phase: float, bias: float):
        out = np.empty((12, 18), dtype=np.float64)
        for k in range(12):
            for y in range(18):
                out[k, y] = t7[k, y] + scale * math.sin(0.55 * y + 0.4 * k + phase) + bias
        return out

    pool = {
        "raw": b0_raw_finite + 0.19,
        "ocean": _mk(0.42, 0.2, 0.03),
        "joint": _mk(0.31, 1.1, -0.02),
        "both": _mk(0.24, 2.0, 0.01),
    }
    res = {
        "raw": b0_raw_finite.copy(),
        "ocean": _mk(0.39, 0.5, -0.01),
        "joint": _mk(0.28, 1.5, 0.04),
        "both": _mk(0.21, 2.4, -0.03),
    }
    return truth_all, pred_all, avail_all, pool, res


def _expected_member_means(
    truth_all, pred_all, pool, res, o_offsets=_O_OFFSETS, a_offsets=_A_OFFSETS
):
    methods = {name: pred_all[6, :, i, :].copy() for i, name in enumerate(EXP_NAMES)}
    for prefix, batch in (("pooled", pool), ("residual", res)):
        for vname, arr in batch.items():
            acc = np.zeros((12, 18), dtype=np.float64)
            for si in range(len(OCEAN_SEEDS)):
                for ai in range(len(ADAPTER_SEEDS)):
                    if vname == "raw":
                        acc += arr + o_offsets[si]
                    else:
                        acc += arr + o_offsets[si] + a_offsets[ai]
            methods[f"{prefix}_{vname}"] = acc / float(len(OCEAN_SEEDS) * len(ADAPTER_SEEDS))
    return methods


def _naive_17_bootstrap(methods, truth, pairs, draws: int, seed: int):
    """Reference naive 17-contiguous-index bootstrap (dropping 2010 from all seasons)."""
    rng = np.random.RandomState([seed, 3])
    starts = rng.randint(0, 17, size=(draws, 6))
    keep_years = [j for j in range(18) if j != 10]
    boot_rmse = {m: np.empty((draws, 12), dtype=np.float64) for m in {x for p in pairs for x in p}}
    for d in range(draws):
        chosen = [keep_years[(int(s) + off) % 17] for s in starts[d] for off in range(3)][:17]
        for m, arr in boot_rmse.items():
            for k in range(12):
                mse = (
                    math.fsum((float(methods[m][k, j]) - float(truth[k, j])) ** 2 for j in chosen)
                    / 17.0
                )
                arr[d, k] = math.sqrt(mse)
    out = {}
    for a, b in pairs:
        for season in ("ALL", "DJF"):
            if season == "ALL":
                diffs = (boot_rmse[a] - boot_rmse[b]).mean(axis=1)
            else:
                diffs = boot_rmse[a][:, 11] - boot_rmse[b][:, 11]
            lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
            out[(a, b, season)] = (lo, hi)
    return out


@unittest.skipIf(np is None, "numpy is required")
class TestMatchLead7(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base_dir = Path(cls._tmp.name)
        cls.truth_all, cls.pred_all, cls.avail_all, cls.pool, cls.res = _build_base_arrays()
        cls.atm_path = cls.base_dir / "yearly_arrays.npz"
        cls.pool_dir = cls.base_dir / "pooled"
        cls.res_dir = cls.base_dir / "residual"
        _write_npz(cls.atm_path, cls.truth_all, cls.pred_all, cls.avail_all)
        _write_batch(cls.pool_dir, cls.truth_all[6], cls.pool)
        _write_batch(cls.res_dir, cls.truth_all[6], cls.res)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_hand_calculated_metrics_and_bootstrap(self) -> None:
        draws, seed = 60, 20260417
        expected_order = list(EXP_NAMES) + [
            "pooled_raw",
            "pooled_ocean",
            "pooled_joint",
            "pooled_both",
            "residual_raw",
            "residual_ocean",
            "residual_joint",
            "residual_both",
        ]
        ref_methods = _expected_member_means(self.truth_all, self.pred_all, self.pool, self.res)
        truth, avail = self.truth_all[6], m7.EXPECTED_AVAIL

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "match_small"
            summary = m7.run_match(
                self.atm_path,
                self.pool_dir,
                self.res_dir,
                out_dir,
                draws=draws,
                seed=seed,
                repo_root=Path(tmp) / "repo",
            )
            self.assertEqual(
                summary, {"methods": 17, "matched_rows": 221, "pair_rows": 18, "valid_windows": 208}
            )
            self.assertEqual(
                sorted(p.name for p in out_dir.iterdir()), ["matched.csv", "matched_pairs.csv"]
            )

            m_hdr, m_rows = _read_csv(out_dir / "matched.csv")
            p_hdr, p_rows = _read_csv(out_dir / "matched_pairs.csv")
            self.assertEqual(
                m_hdr, ["method", "season", "valid_windows", "rmse", "r", "mae", "bias"]
            )
            self.assertEqual(p_hdr, ["a", "b", "season", "delta_rmse", "rmse_low", "rmse_high"])
            self.assertEqual(len(m_rows), 221)
            self.assertEqual(len(p_rows), 18)

            seen_methods = [m_rows[i * 13][0] for i in range(17)]
            self.assertEqual(seen_methods, expected_order)

            ref_pt_rmse = {}
            for i, method in enumerate(expected_order):
                rmses, rs, maes, biases = [], [], [], []
                for k, season in enumerate(SEASONS):
                    valid = [j for j in range(18) if avail[k, j]]
                    ps = [float(ref_methods[method][k, j]) for j in valid]
                    ts = [float(truth[k, j]) for j in valid]
                    errs = [p - t for p, t in zip(ps, ts)]
                    n_k = len(valid)
                    rmse = math.sqrt(math.fsum(e * e for e in errs) / n_k)
                    mae = math.fsum(abs(e) for e in errs) / n_k
                    bias = math.fsum(errs) / n_k
                    mp, mt = math.fsum(ps) / n_k, math.fsum(ts) / n_k
                    dp, dt = [p - mp for p in ps], [t - mt for t in ts]
                    sp = math.sqrt(math.fsum(x * x for x in dp) / n_k)
                    st = math.sqrt(math.fsum(x * x for x in dt) / n_k)
                    r = math.fsum(a * b for a, b in zip(dp, dt)) / (n_k * sp * st)
                    rmses.append(rmse)
                    rs.append(r)
                    maes.append(mae)
                    biases.append(bias)

                    row = m_rows[i * 13 + k]
                    self.assertEqual(row[0], method)
                    self.assertEqual(row[1], season)
                    self.assertEqual(int(row[2]), n_k)
                    for got, exp in zip(row[3:], (rmse, r, mae, bias)):
                        self.assertAlmostEqual(float(got), exp, places=12)

                ref_pt_rmse[method] = rmses
                all_row = m_rows[i * 13 + 12]
                self.assertEqual(all_row[0], method)
                self.assertEqual(all_row[1], "ALL")
                self.assertEqual(int(all_row[2]), 208)
                for got, vals in zip(all_row[3:], (rmses, rs, maes, biases)):
                    self.assertAlmostEqual(float(got), math.fsum(vals) / 12.0, places=12)

            rng = np.random.RandomState([seed, 3])
            starts = rng.randint(0, 18, size=(draws, 6))
            needed = sorted({x for pair in m7.PAIRS for x in pair})
            ref_boot = {m: np.empty((draws, 12), dtype=np.float64) for m in needed}
            for d in range(draws):
                chosen = [(int(s) + off) % 18 for s in starts[d] for off in range(3)]
                for k in range(12):
                    valid_pos = [j for j in chosen if avail[k, j]]
                    for m in needed:
                        mse = math.fsum(
                            (float(ref_methods[m][k, j]) - float(truth[k, j])) ** 2
                            for j in valid_pos
                        ) / len(valid_pos)
                        ref_boot[m][d, k] = math.sqrt(mse)

            idx_row = 0
            for a, b in m7.PAIRS:
                for season in ("ALL", "DJF"):
                    if season == "ALL":
                        exp_d = math.fsum(ref_pt_rmse[a]) / 12.0 - math.fsum(ref_pt_rmse[b]) / 12.0
                        diffs = (ref_boot[a] - ref_boot[b]).mean(axis=1)
                    else:
                        exp_d = ref_pt_rmse[a][11] - ref_pt_rmse[b][11]
                        diffs = ref_boot[a][:, 11] - ref_boot[b][:, 11]
                    exp_lo, exp_hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
                    row = p_rows[idx_row]
                    idx_row += 1
                    self.assertEqual((row[0], row[1], row[2]), (a, b, season))
                    self.assertAlmostEqual(float(row[3]), exp_d, places=12)
                    self.assertAlmostEqual(float(row[4]), exp_lo, places=12)
                    self.assertAlmostEqual(float(row[5]), exp_hi, places=12)

            cli_out = Path(tmp) / "match_cli"
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = m7.main(
                    [
                        "--atmosphere",
                        str(self.atm_path),
                        "--pooled-runs",
                        str(self.pool_dir),
                        "--residual-runs",
                        str(self.res_dir),
                        "--out",
                        str(cli_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                stdout_buf.getvalue().strip(),
                "PASS methods=17 matched_rows=221 pair_rows=18 valid_windows=208",
            )
            self.assertEqual(
                sorted(p.name for p in cli_out.iterdir()), ["matched.csv", "matched_pairs.csv"]
            )

    def test_mask_and_years_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            all_true = self.avail_all.copy()
            all_true[6] = True
            extra_false = self.avail_all.copy()
            extra_false[6, 11, 17] = False
            shifted_year = self.avail_all.copy()
            shifted_year[6] = True
            shifted_year[6, :8, 9] = False
            shifted_months = self.avail_all.copy()
            shifted_months[6] = True
            shifted_months[6, 1:9, 10] = False

            bad_cases = [
                ("all_true.npz", all_true, None, None),
                ("extra_false.npz", extra_false, None, None),
                ("shifted_year.npz", shifted_year, None, None),
                ("shifted_months.npz", shifted_months, None, None),
                (
                    "bad_years.npz",
                    self.avail_all,
                    np.asarray(range(1999, 2017), dtype=np.int64),
                    None,
                ),
                ("bad_exps.npz", self.avail_all, None, np.asarray(tuple(reversed(EXP_NAMES)))),
            ]
            for fname, av, yrs, exps in bad_cases:
                p = tdir / fname
                _write_npz(p, self.truth_all, self.pred_all, av, eval_years=yrs, experiments=exps)
                with self.subTest(case=fname):
                    with self.assertRaises(ValueError):
                        m7.load_atmosphere(p)

    def test_identical_forecasts_zero_delta_and_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            b4 = np.round(self.pred_all[6, :, EXP_NAMES.index("B4_joint"), :] * 16.0) / 16.0
            pred_eq = self.pred_all.copy()
            for i in range(len(EXP_NAMES)):
                pred_eq[6, :, i, :] = b4.copy()
            b4_fin = np.where(m7.EXPECTED_AVAIL, b4, 0.0)
            eq_batch = {k: b4_fin.copy() for k in ("raw", "ocean", "joint", "both")}

            atm = tdir / "atm.npz"
            pool_d, res_d, out_d = tdir / "pool", tdir / "res", tdir / "out"
            _write_npz(atm, self.truth_all, pred_eq, self.avail_all)
            _write_batch(pool_d, self.truth_all[6], eq_batch, _ZERO_OFFSETS, _ZERO_OFFSETS)
            _write_batch(res_d, self.truth_all[6], eq_batch, _ZERO_OFFSETS, _ZERO_OFFSETS)

            m7.run_match(
                atm, pool_d, res_d, out_d, draws=80, seed=m7.BOOTSTRAP_SEED, repo_root=tdir / "repo"
            )
            _, p_rows = _read_csv(out_d / "matched_pairs.csv")
            self.assertEqual(len(p_rows), 18)
            for row in p_rows:
                for val_txt in row[3:]:
                    self.assertNotEqual(val_txt, "-0.0")
                    self.assertEqual(float(val_txt), 0.0)

    def test_unavailable_samples_excluded_and_no_17_index_compression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            out_base, out_mut = tdir / "out_base", tdir / "out_mut"
            m7.run_match(
                self.atm_path,
                self.pool_dir,
                self.res_dir,
                out_base,
                draws=200,
                seed=m7.BOOTSTRAP_SEED,
                repo_root=tdir / "repo",
            )

            pred_mut = self.pred_all.copy()
            for i in range(len(EXP_NAMES)):
                sentinel = 1e6 if i % 2 == 0 else -1e6
                pred_mut[6, :, i, :][~m7.EXPECTED_AVAIL] = sentinel
            pool_mut = {k: v.copy() for k, v in self.pool.items()}
            res_mut = {k: v.copy() for k, v in self.res.items()}
            for k, v in pool_mut.items():
                v[~m7.EXPECTED_AVAIL] = 1e6 if k in ("raw", "joint") else -1e6
            for k, v in res_mut.items():
                v[~m7.EXPECTED_AVAIL] = -1e6 if k in ("raw", "both") else 1e6

            atm_mut, pool_d, res_d = tdir / "atm_mut.npz", tdir / "pool_mut", tdir / "res_mut"
            _write_npz(atm_mut, self.truth_all, pred_mut, self.avail_all)
            _write_batch(pool_d, self.truth_all[6], pool_mut)
            _write_batch(res_d, self.truth_all[6], res_mut)
            m7.run_match(
                atm_mut,
                pool_d,
                res_d,
                out_mut,
                draws=200,
                seed=m7.BOOTSTRAP_SEED,
                repo_root=tdir / "repo",
            )

            for fname in ("matched.csv", "matched_pairs.csv"):
                self.assertEqual((out_base / fname).read_bytes(), (out_mut / fname).read_bytes())

            _, p_rows = _read_csv(out_base / "matched_pairs.csv")
            actual_ci = {(r[0], r[1], r[2]): (float(r[4]), float(r[5])) for r in p_rows}
            ref_methods = _expected_member_means(self.truth_all, self.pred_all, self.pool, self.res)
            naive_ci = _naive_17_bootstrap(
                ref_methods, self.truth_all[6], m7.PAIRS, 200, m7.BOOTSTRAP_SEED
            )
            self.assertNotEqual(actual_ci, naive_ci)
            self.assertNotEqual(
                actual_ci[("residual_both", "B4_joint", "ALL")],
                naive_ci[("residual_both", "B4_joint", "ALL")],
            )
            self.assertNotEqual(
                actual_ci[("residual_both", "B4_joint", "DJF")],
                naive_ci[("residual_both", "B4_joint", "DJF")],
            )

    def test_truth_raw_undefined_r_and_no_overwrite_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            repo = tdir / "repo"

            bad_t = self.truth_all[6].copy()
            bad_t[0, 0] += 2e-6
            pool_bad_t = tdir / "pool_bad_t"
            _write_batch(pool_bad_t, bad_t, self.pool)
            with self.assertRaises(ValueError):
                m7.run_match(
                    self.atm_path, pool_bad_t, self.res_dir, tdir / "o1", draws=10, repo_root=repo
                )

            res_bad_t = tdir / "res_bad_t"
            _write_batch(res_bad_t, bad_t, self.res)
            with self.assertRaises(ValueError):
                m7.run_match(
                    self.atm_path, self.pool_dir, res_bad_t, tdir / "o2", draws=10, repo_root=repo
                )

            atm_bad_t = tdir / "atm_bad_t.npz"
            t_all_bad = self.truth_all.copy()
            t_all_bad[6, 0, 0] += 2e-6
            _write_npz(atm_bad_t, t_all_bad, self.pred_all, self.avail_all)
            with self.assertRaises(ValueError):
                m7.run_match(
                    atm_bad_t, self.pool_dir, self.res_dir, tdir / "o3", draws=10, repo_root=repo
                )

            res_bad_raw_data = {k: v.copy() for k, v in self.res.items()}
            res_bad_raw_data["raw"][0, 0] += 2e-6
            res_bad_raw = tdir / "res_bad_raw"
            _write_batch(res_bad_raw, self.truth_all[6], res_bad_raw_data)
            with self.assertRaises(ValueError):
                m7.run_match(
                    self.atm_path, self.pool_dir, res_bad_raw, tdir / "o4", draws=10, repo_root=repo
                )

            pred_const = self.pred_all.copy()
            pred_const[6, 0, EXP_NAMES.index("B0_cal"), :] = 0.5
            pred_const[6, 0, EXP_NAMES.index("B0_cal"), 10] = np.nan
            atm_const = tdir / "atm_const.npz"
            _write_npz(atm_const, self.truth_all, pred_const, self.avail_all)
            with self.assertRaises(ValueError):
                m7.run_match(
                    atm_const, self.pool_dir, self.res_dir, tdir / "o5", draws=10, repo_root=repo
                )

            t_const_all = self.truth_all.copy()
            t_const_all[6, 0, :] = 0.25
            atm_ct, pool_ct, res_ct = tdir / "atm_ct.npz", tdir / "pool_ct", tdir / "res_ct"
            _write_npz(atm_ct, t_const_all, self.pred_all, self.avail_all)
            _write_batch(pool_ct, t_const_all[6], self.pool)
            _write_batch(res_ct, t_const_all[6], self.res)
            with self.assertRaises(ValueError):
                m7.run_match(atm_ct, pool_ct, res_ct, tdir / "o6", draws=10, repo_root=repo)

            existing = tdir / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                m7.run_match(
                    self.atm_path, self.pool_dir, self.res_dir, existing, draws=10, repo_root=repo
                )

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = m7.main(
                    [
                        "--atmosphere",
                        str(self.atm_path),
                        "--pooled-runs",
                        str(self.pool_dir),
                        "--residual-runs",
                        str(self.res_dir),
                        "--out",
                        str(existing),
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertTrue(err_buf.getvalue().startswith("FAIL: "))


if __name__ == "__main__":
    unittest.main()
