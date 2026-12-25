"""Unit tests for scripts/diagnose_calendar.py (stdlib-only at import time)."""

import contextlib
import csv
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
import warnings

np = None
dc = None


def setUpModule():
    global np, dc
    from scripts import diagnose_calendar as _dc

    try:
        import numpy as _np
    except ImportError as exc:
        missing = getattr(exc, "name", None) or ""
        if missing.split(".")[0] == "numpy":
            raise unittest.SkipTest("Optional dependency unavailable: %s" % exc)
        raise
    np = _np
    dc = _dc


def _write_npz(path, payload):
    with Path(path).open("wb") as fh:
        np.savez(fh, **payload)


def _read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _as_dict_rows(header, body):
    return [dict(zip(header, row)) for row in body]


def _make_run_json(lead, month, seed, code_sha=None):
    tid = ((lead - 1) * 12 + (month - 1)) * 3 + (seed - 42)
    k0 = month - 1
    rec = {
        "schema_version": "grid_v1",
        "status": "completed",
        "smoke": False,
        "lead": lead,
        "month": month,
        "seed": seed,
        "task_id": tid,
        "months": 3,
        "n_eval": dc.N_YEARS,
        "label_kind": "3mv",
        "target_months": [((k0 + i) % 12) + 1 for i in range(3)],
        "input_slice": [23 - lead + k0, 26 - lead + k0],
        "weights_saved_before_eval": True,
        "train_mse": {
            "pre": [0.4, 0.25],
            "post": [0.18, 0.12],
            "scratch": [0.22, 0.16],
        },
    }
    if code_sha is not None:
        rec["code_sha256"] = dict(code_sha)
    return rec


def _write_predictions_csv(path, truth_1d, pre_1d, post_1d, scratch_1d):
    lines = ["year,truth,pre,post,scratch\n"]
    for i, y in enumerate(dc.YEARS):
        lines.append(
            "%d,%r,%r,%r,%r\n"
            % (
                y,
                float(truth_1d[i]),
                float(pre_1d[i]),
                float(post_1d[i]),
                float(scratch_1d[i]),
            )
        )
    Path(path).write_text("".join(lines), encoding="utf-8")


def _write_synthetic_runs_root(
    runs_root,
    grid,
    seed_deltas=None,
    include_code_sha=True,
    include_extras=False,
):
    """Create all 792 L02..L23 run dirs whose 3-seed means match grid[1:] exactly."""
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    code_sha = (
        {"train_grid.py": "a" * 64, "factorial.py": "b" * 64}
        if include_code_sha
        else None
    )
    if seed_deltas is None:
        seed_deltas = {
            "pre": np.full((dc.N_LEADS_3MV, dc.N_MONTHS, dc.N_YEARS), 0.15, dtype=np.float64),
            "post": np.full((dc.N_LEADS_3MV, dc.N_MONTHS, dc.N_YEARS), 0.10, dtype=np.float64),
            "scratch": np.full((dc.N_LEADS_3MV, dc.N_MONTHS, dc.N_YEARS), 0.20, dtype=np.float64),
        }

    # Offset multipliers (-1, 0, +1) guarantee exact 3-seed mean == base.
    mults = (-1.0, 0.0, 1.0)
    for lead in dc.LEADS_3MV:
        li22 = lead - 2
        li23 = lead - 1
        for month in dc.MONTHS:
            k0 = month - 1
            t_vec = grid["truth"][li23, k0]
            for s_idx, seed in enumerate(dc.SEEDS):
                rdir = runs_root / ("L%02d-M%02d-S%02d" % (lead, month, seed))
                rdir.mkdir()
                rec = _make_run_json(lead, month, seed, code_sha=code_sha)
                (rdir / "run.json").write_text(
                    json.dumps(rec, sort_keys=True), encoding="utf-8"
                )
                m_val = mults[s_idx]
                pre_v = grid["pre"][li23, k0] + m_val * seed_deltas["pre"][li22, k0]
                post_v = grid["post"][li23, k0] + m_val * seed_deltas["post"][li22, k0]
                scr_v = grid["scratch"][li23, k0] + m_val * seed_deltas["scratch"][li22, k0]
                _write_predictions_csv(rdir / "predictions.csv", t_vec, pre_v, post_v, scr_v)

    if include_extras:
        for extra in ("smoke", "logs", "L01-M01-S42"):
            ed = runs_root / extra
            ed.mkdir()
            (ed / "run.json").write_text("{corrupt not read", encoding="utf-8")


def _make_exact_grid():
    """Deterministic grid with unequal seasonal obs_sd and exact closed-form Murphy terms."""
    # u: alternating -1, +1 (mean 0, pop SD 1; every block of len>=2 has non-zero variance).
    u = np.tile(np.array([-1.0, 1.0], dtype=np.float64), dc.N_YEARS // 2)
    # v: piecewise constant on adjacent pairs, zero mean, unit SD, strictly orthogonal to u.
    w = np.linspace(-1.0, 1.0, dc.N_YEARS // 2, dtype=np.float64)
    w = w / np.sqrt(np.mean(w * w))
    v = np.repeat(w, 2)

    sigma = np.array([1.0 + 0.1 * k0 for k0 in range(dc.N_MONTHS)], dtype=np.float64)
    truth = sigma[None, :, None] * u[None, None, :]
    truth = np.broadcast_to(truth, dc.GRID_SHAPE).copy()

    li = np.arange(dc.N_LEADS, dtype=np.float64)[:, None, None]
    k = np.arange(dc.N_MONTHS, dtype=np.float64)[None, :, None]
    post_bias = 0.1 + 0.01 * li + 0.02 * k

    post = 0.8 * truth + post_bias
    ham = 0.6 * truth + 0.8 * sigma[None, :, None] * v[None, None, :] + 0.2
    pre = -0.5 * truth
    scratch = 1.5 * truth
    persistence = truth + 0.5
    return {
        "truth": truth,
        "post": post,
        "ham": ham,
        "pre": pre,
        "scratch": scratch,
        "persistence": persistence,
    }


def _make_varying_grid(seed=20250101):
    rng = np.random.RandomState(seed)
    truth = rng.normal(0.0, 1.0, size=dc.GRID_SHAPE)
    # Scale seasons differently so cell_equal vs pooled nrmse differ noticeably.
    scale = np.linspace(0.7, 1.4, dc.N_MONTHS, dtype=np.float64)[None, :, None]
    truth = truth * scale
    return {
        "truth": truth,
        "post": 0.75 * truth + rng.normal(0.02, 0.45, size=dc.GRID_SHAPE),
        "ham": 0.65 * truth + rng.normal(0.05, 0.60, size=dc.GRID_SHAPE),
        "pre": 0.55 * truth + rng.normal(-0.04, 0.70, size=dc.GRID_SHAPE),
        "scratch": 0.50 * truth + rng.normal(0.01, 0.75, size=dc.GRID_SHAPE),
        "persistence": np.roll(truth, 1, axis=2),
    }


def _brute_cell_metrics(p_1d, t_1d):
    p = np.asarray(p_1d, dtype=np.float64)
    t = np.asarray(t_1d, dtype=np.float64)
    err = p - t
    bias = float(err.mean())
    mse = float((err * err).mean())
    rmse = math.sqrt(mse)
    pd = p - p.mean()
    td = t - t.mean()
    obs_var = float((td * td).mean())
    obs_sd = math.sqrt(obs_var)
    pred_sd = math.sqrt(float((pd * pd).mean()))
    nrmse = rmse / obs_sd
    mb = bias * bias
    if pred_sd > dc.TINY:
        r = float((pd * td).mean() / (pred_sd * obs_sd))
        ms = (pred_sd - r * obs_sd) ** 2
        omr2 = 1.0 - r * r
        if -1e-12 < omr2 < 0.0:
            omr2 = 0.0
        mu = obs_var * omr2
    else:
        r = float("nan")
        ms = float("nan")
        mu = float("nan")
    return {
        "r": r,
        "rmse": rmse,
        "nrmse": nrmse,
        "mse": mse,
        "murphy_bias_sq": mb,
        "murphy_scale": ms,
        "murphy_unexplained": mu,
    }


class TestDiagnoseCalendar(unittest.TestCase):
    def test_calendar_and_spring_labels(self):
        # Hand-worked calendar geometry cases.
        cases = [
            # (L, k, origin_m, origin_lbl, sp_m, sp_ep, full_ep, cross, cross_full)
            (2, 1, 12, "Dec", 0, 0, 0, 0, 0),   # JFM, (Dec, Feb] = Jan, Feb
            (7, 12, 6, "Jun", 0, 0, 0, 0, 0),   # DJF, (Jun, Jan] = Jul..Jan
            (9, 1, 5, "May", 0, 0, 0, 0, 0),    # JFM, (May, Feb] = Jun..Feb
            (9, 2, 6, "Jun", 1, 1, 0, 1, 0),    # FMA, (Jun, Mar] = Jul..Mar
            (3, 4, 2, "Feb", 3, 1, 1, 1, 1),    # AMJ, (Feb, May] = Mar, Apr, May
            (2, 4, 3, "Mar", 2, 1, 0, 1, 0),    # AMJ, (Mar, May] = Apr, May
            (4, 3, 12, "Dec", 2, 1, 0, 1, 0),   # MAM, (Dec, Apr] = Jan..Apr
            (23, 1, 3, "Mar", 5, 2, 1, 1, 1),   # JFM, 23m: Apr-May + Mar-Apr-May
            (23, 4, 6, "Jun", 6, 2, 2, 1, 1),   # AMJ, 23m: two full MAM episodes
        ]
        for lead, k, om, olbl, sp_m, sp_ep, full_ep, cr, cr_full in cases:
            info = dc.calendar_cell_info(lead, k)
            self.assertEqual(info["origin_month"], om)
            self.assertEqual(info["origin_label"], olbl)
            self.assertEqual(info["spring_months"], sp_m)
            self.assertEqual(info["spring_episodes"], sp_ep)
            self.assertEqual(info["full_spring_episodes"], full_ep)
            self.assertEqual(info["crosses_spring"], cr)
            self.assertEqual(info["crosses_full_spring"], cr_full)
            self.assertIs(type(info["crosses_spring"]), int)
            self.assertIs(type(info["crosses_full_spring"]), int)

        # At L>=10 every target season crosses at least one spring month.
        for lead in range(10, 24):
            for k in dc.MONTHS:
                self.assertGreaterEqual(dc.calendar_cell_info(lead, k)["spring_months"], 1)

        # Coexisting leads for both definitions.
        cal = dc.build_calendar_table()
        specs = dc._spring_coexisting_specs(cal)
        self.assertEqual([x[0] for x in specs["any_spring_vs_none"]], list(range(2, 10)))
        self.assertEqual([len(x[1]) for x in specs["any_spring_vs_none"]], [4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual([len(x[2]) for x in specs["any_spring_vs_none"]], [8, 7, 6, 5, 4, 3, 2, 1])
        self.assertEqual([x[0] for x in specs["full_spring_vs_none"]], list(range(3, 10)))
        self.assertEqual([len(x[1]) for x in specs["full_spring_vs_none"]], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([len(x[2]) for x in specs["full_spring_vs_none"]], [7, 6, 5, 4, 3, 2, 1])

        # Equal lead distributions and exact origin pairing for step=1 and step=3 transitions.
        for step, max_later in ((1, 22), (3, 20)):
            leads_later = list(range(2, max_later + 1))
            for om_to in dc.MONTHS:
                om_from = ((om_to - 1 - step) % 12) + 1
                seen_leads = []
                for l_lat in leads_later:
                    k0 = dc.target_k0_for_origin(l_lat, om_to)
                    self.assertEqual(
                        dc.calendar_cell_info(l_lat, k0 + 1)["origin_month"], om_to
                    )
                    self.assertEqual(
                        dc.calendar_cell_info(l_lat + step, k0 + 1)["origin_month"], om_from
                    )
                    seen_leads.append(l_lat)
                self.assertEqual(seen_leads, leads_later)

        # Verify NOSPRING7_TO_IDX are the exact 7 3-month transitions with 0 spring overlap.
        nospring = []
        for om_to in dc.MONTHS:
            om_from = ((om_to - 4) % 12) + 1
            crossed = [((om_from - 1 + j) % 12) + 1 for j in (1, 2, 3)]
            if not any(m in dc.SPRING_MONTHS for m in crossed):
                nospring.append(om_to - 1)
        self.assertEqual(tuple(nospring), dc.NOSPRING7_TO_IDX)

    def test_hand_computed_metrics_murphy_weighting_and_grouping(self):
        grid = _make_exact_grid()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gp = root / "grid.npz"
            rr = root / "runs"
            out = root / "out"
            _write_npz(gp, grid)
            _write_synthetic_runs_root(rr, grid)

            stderr = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                with contextlib.redirect_stderr(stderr):
                    res = dc.run(gp, rr, out, draws=25, seed=7, block_years=3, chunk=11)
            self.assertEqual(caught, [])
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(
                res["row_counts"],
                {
                    "cell_metrics.csv": 1584,
                    "band_summary.csv": 900,
                    "band_pairs.csv": 300,
                    "seed_ensemble.csv": 450,
                    "loyo_sensitivity.csv": 120,
                    "spring_within_lead.csv": 119,
                    "spring_transitions.csv": 435,
                },
            )

            # Check cell_metrics.csv exact values and Murphy 3-term identity.
            c_hdr, c_body = _read_csv(out / "cell_metrics.csv")
            self.assertEqual(tuple(c_hdr), dc.CELL_METRICS_HEADER)
            c_map = {
                (int(r["lead"]), int(r["target_month"]), r["method"]): r
                for r in _as_dict_rows(c_hdr, c_body)
            }
            # Cell L=4 (li=3), k=6 (k0=5, JJA, sigma=1.5), method=ham:
            # r=0.6, bias=0.2, murphy_bias_sq=0.04, murphy_scale=0.16*2.25=0.36,
            # murphy_unexplained=0.64*2.25=1.44, mse=1.84.
            r_ham = c_map[(4, 6, "ham")]
            self.assertEqual(r_ham["target_season"], "JJA")
            self.assertEqual(r_ham["origin_month"], "3")
            self.assertEqual(r_ham["origin_label"], "Mar")
            self.assertAlmostEqual(float(r_ham["obs_sd"]), 1.5, places=12)
            self.assertAlmostEqual(float(r_ham["obs_var"]), 2.25, places=12)
            self.assertAlmostEqual(float(r_ham["pred_sd"]), 1.5, places=12)
            self.assertAlmostEqual(float(r_ham["sd_ratio"]), 1.0, places=12)
            self.assertAlmostEqual(float(r_ham["bias"]), 0.2, places=12)
            self.assertAlmostEqual(float(r_ham["r"]), 0.6, places=12)
            self.assertAlmostEqual(float(r_ham["murphy_bias_sq"]), 0.04, places=12)
            self.assertAlmostEqual(float(r_ham["murphy_scale"]), 0.36, places=12)
            self.assertAlmostEqual(float(r_ham["murphy_unexplained"]), 1.44, places=12)
            self.assertAlmostEqual(float(r_ham["mse"]), 1.84, places=12)
            self.assertAlmostEqual(float(r_ham["rmse"]), math.sqrt(1.84), places=12)
            self.assertAlmostEqual(float(r_ham["nrmse"]), math.sqrt(1.84) / 1.5, places=12)

            # Zero baseline leaves r, murphy_scale, murphy_unexplained blank.
            r_zero = c_map[(4, 6, "zero")]
            self.assertEqual(r_zero["r"], "")
            self.assertEqual(r_zero["murphy_scale"], "")
            self.assertEqual(r_zero["murphy_unexplained"], "")
            self.assertAlmostEqual(float(r_zero["rmse"]), 1.5, places=12)
            self.assertAlmostEqual(float(r_zero["nrmse"]), 1.0, places=12)
            self.assertAlmostEqual(float(r_zero["sd_ratio"]), 0.0, places=12)

            # Check band_summary.csv: cell_equal vs pooled weighting AND origin_month grouping.
            b_hdr, b_body = _read_csv(out / "band_summary.csv")
            self.assertEqual(tuple(b_hdr), dc.BAND_SUMMARY_HEADER)
            b_map = {
                (r["band"], r["group_by"], r["group_value"], r["method"]): r
                for r in _as_dict_rows(b_hdr, b_body)
            }
            sigmas = [1.0 + 0.1 * k0 for k0 in range(12)]
            ham_mses = [0.04 + 0.80 * s * s for s in sigmas]
            ham_rmses = [math.sqrt(m) for m in ham_mses]
            ham_nrmses = [rm / s for rm, s in zip(ham_rmses, sigmas)]
            exp_eq_rmse = sum(ham_rmses) / 12.0
            exp_eq_nrmse = sum(ham_nrmses) / 12.0
            exp_rms_rmse = math.sqrt(sum(ham_mses) / 12.0)
            exp_rms_obs_sd = math.sqrt(sum(s * s for s in sigmas) / 12.0)
            exp_pooled_nrmse = exp_rms_rmse / exp_rms_obs_sd

            row_all = b_map[("2-6", "ALL", "ALL", "ham")]
            self.assertEqual(row_all["cells"], "60")
            self.assertAlmostEqual(float(row_all["rmse"]), exp_eq_rmse, places=12)
            self.assertAlmostEqual(float(row_all["nrmse"]), exp_eq_nrmse, places=12)
            self.assertAlmostEqual(float(row_all["rms_rmse"]), exp_rms_rmse, places=12)
            self.assertAlmostEqual(float(row_all["rms_obs_sd"]), exp_rms_obs_sd, places=12)
            self.assertAlmostEqual(float(row_all["pooled_nrmse"]), exp_pooled_nrmse, places=12)
            # Confirm strict difference between cell-equal and pooled metrics.
            self.assertGreater(float(row_all["rms_rmse"]) - float(row_all["rmse"]), 0.01)
            self.assertGreater(abs(float(row_all["pooled_nrmse"]) - float(row_all["nrmse"])), 1e-4)
            # Exact Murphy sum equals rms_rmse^2.
            murphy_sum = (
                float(row_all["murphy_bias_sq"])
                + float(row_all["murphy_scale"])
                + float(row_all["murphy_unexplained"])
            )
            self.assertAlmostEqual(murphy_sum, float(row_all["rms_rmse"]) ** 2, places=12)

            # Origin month grouping vs target month grouping in band 2-6:
            # origin_month=1 (Jan) for L=2..6 selects k0=1,2,3,4,5 (sigma=1.1..1.5, mean=1.3).
            row_om1 = b_map[("2-6", "origin_month", "1", "ham")]
            row_tm1 = b_map[("2-6", "target_month", "1", "ham")]
            self.assertEqual(row_om1["group_label"], "Jan")
            self.assertEqual(row_tm1["group_label"], "JFM")
            self.assertEqual(row_om1["cells"], "5")
            self.assertAlmostEqual(float(row_om1["obs_sd"]), 1.3, places=12)
            self.assertAlmostEqual(float(row_tm1["obs_sd"]), 1.0, places=12)

    def test_lead_1_strictly_excluded(self):
        grid_a = _make_varying_grid(seed=101)
        grid_b = {k: v.copy() for k, v in grid_a.items()}
        # Poison lead 1 (index 0) across all keys (including constant truth on lead 1).
        grid_b["truth"][0] = 42.0
        grid_b["post"][0] += 1234.0
        grid_b["pre"][0] = 9999.0
        grid_b["ham"][0] = -8888.0
        grid_b["scratch"][0] = 7777.0
        grid_b["persistence"][0] = -6666.0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_npz(root / "ga.npz", grid_a)
            _write_npz(root / "gb.npz", grid_b)
            _write_synthetic_runs_root(root / "ra", grid_a, include_extras=False)
            _write_synthetic_runs_root(root / "rb", grid_b, include_extras=True)

            dc.run(root / "ga.npz", root / "ra", root / "out_a", draws=20, seed=99)
            dc.run(root / "gb.npz", root / "rb", root / "out_b", draws=20, seed=99)
            for fname in dc.OUTPUT_FILES:
                self.assertEqual(
                    (root / "out_a" / fname).read_bytes(),
                    (root / "out_b" / fname).read_bytes(),
                    msg="Lead-1 poison or extra dirs altered %s" % fname,
                )

    def test_seed_ensemble_identity_and_mismatch_rejection(self):
        grid = _make_varying_grid(seed=202)
        rng = np.random.RandomState(303)
        # Non-identical per-cell, per-year seed spreads; constant 0.3 for post so exact spread=0.06.
        deltas = {
            "pre": rng.uniform(0.05, 0.35, size=(dc.N_LEADS_3MV, dc.N_MONTHS, dc.N_YEARS)),
            "post": np.full((dc.N_LEADS_3MV, dc.N_MONTHS, dc.N_YEARS), 0.3, dtype=np.float64),
            "scratch": rng.uniform(0.10, 0.40, size=(dc.N_LEADS_3MV, dc.N_MONTHS, dc.N_YEARS)),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gp = root / "grid.npz"
            rr = root / "runs"
            out = root / "out"
            _write_npz(gp, grid)
            _write_synthetic_runs_root(rr, grid, seed_deltas=deltas)

            res = dc.run(gp, rr, out, draws=15, seed=5)
            self.assertLessEqual(res["max_seed_identity_residual"], 1e-12)

            se_hdr, se_body = _read_csv(out / "seed_ensemble.csv")
            self.assertEqual(tuple(se_hdr), dc.SEED_ENSEMBLE_HEADER)
            self.assertEqual(len(se_body), 450)
            for row in _as_dict_rows(se_hdr, se_body):
                mm_mse = float(row["mean_member_mse"])
                ens_mse = float(row["ensemble_mse"])
                sp_var = float(row["ensemble_spread_var"])
                sp_sd = float(row["ensemble_spread_sd"])
                id_res = float(row["identity_residual"])
                red_pct = float(row["mse_reduction_pct"])
                self.assertLessEqual(id_res, 1e-12)
                self.assertAlmostEqual(mm_mse, ens_mse + sp_var, places=12)
                self.assertAlmostEqual(sp_sd, math.sqrt(sp_var), places=12)
                self.assertAlmostEqual(red_pct, 100.0 * sp_var / mm_mse, places=10)
                if row["stage"] == "post":
                    self.assertAlmostEqual(sp_var, 0.06, places=12)
                    self.assertAlmostEqual(sp_sd, math.sqrt(0.06), places=12)

            # Perturb one seed's predictions so 3-seed mean disagrees with grid.npz.
            p_path = rr / "L05-M04-S42" / "predictions.csv"
            lines = p_path.read_text(encoding="utf-8").splitlines()
            parts = lines[1].split(",")
            parts[3] = repr(float(parts[3]) + 1e-7)  # post shift -> mean shift 3.3e-8 > 1e-10
            lines[1] = ",".join(parts)
            p_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                dc.load_runs_root(rr, dc.load_grid_npz(gp))

    def test_loyo_sensitivity_all_34_years_and_outlier(self):
        grid = _make_varying_grid(seed=404)
        # Inject a deliberate single-year outlier in year 1997 (index 13).
        outlier_idx = 1997 - dc.FIRST_YEAR
        grid["post"][1:, :, outlier_idx] += 8.0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gp = root / "grid.npz"
            rr = root / "runs"
            out = root / "out"
            _write_npz(gp, grid)
            _write_synthetic_runs_root(rr, grid)
            dc.run(gp, rr, out, draws=15, seed=13)

            # Verify no output CSV contains a 'year' column or per-year rows.
            for fname in dc.OUTPUT_FILES:
                hdr, _ = _read_csv(out / fname)
                self.assertNotIn("year", hdr, msg="%s must not release per-year column" % fname)

            l_hdr, l_body = _read_csv(out / "loyo_sensitivity.csv")
            self.assertEqual(tuple(l_hdr), dc.LOYO_SENSITIVITY_HEADER)
            self.assertEqual(len(l_body), 120)
            l_map = {
                (r["scope"], r["band"], r["subject"], r["metric"]): r
                for r in _as_dict_rows(l_hdr, l_body)
            }

            row_rmse = l_map[("band_all", "2-23", "post", "rmse")]
            self.assertEqual(row_rmse["n_years_full"], "34")
            self.assertEqual(row_rmse["n_loyo_runs"], "34")
            self.assertEqual(row_rmse["max_abs_shift_year"], "1997")
            self.assertEqual(row_rmse["loyo_min_year"], "1997")

            # Brute-force reference check on band_all (2-23, post_minus_ham, r)
            # and spring_within_lead (any_spring_vs_none_L2_9, post, rmse).
            cal = dc.build_calendar_table()
            any_spec = dc._spring_coexisting_specs(cal)["any_spring_vs_none"]
            t22 = grid["truth"][1:]
            p22 = grid["post"][1:]
            h22 = grid["ham"][1:]

            def _bf_band_r(keep):
                vals = []
                for li in range(22):
                    for k0 in range(12):
                        rp = _brute_cell_metrics(p22[li, k0, keep], t22[li, k0, keep])["r"]
                        rh = _brute_cell_metrics(h22[li, k0, keep], t22[li, k0, keep])["r"]
                        vals.append(rp - rh)
                return float(np.mean(vals))

            def _bf_spring_rmse(keep):
                lead_diffs = []
                for lead, c_ks, nc_ks in any_spec:
                    li = lead - 2
                    cm = [
                        _brute_cell_metrics(p22[li, k0, keep], t22[li, k0, keep])["rmse"]
                        for k0 in c_ks
                    ]
                    ncm = [
                        _brute_cell_metrics(p22[li, k0, keep], t22[li, k0, keep])["rmse"]
                        for k0 in nc_ks
                    ]
                    lead_diffs.append(float(np.mean(cm) - np.mean(ncm)))
                return float(np.mean(lead_diffs))

            all_idx = list(range(dc.N_YEARS))
            for key, fn in (
                (("band_all", "2-23", "post_minus_ham", "r"), _bf_band_r),
                (("spring_within_lead", "any_spring_vs_none_L2_9", "post", "rmse"), _bf_spring_rmse),
            ):
                full_v = fn(all_idx)
                loyo_vs = np.array(
                    [fn([j for j in all_idx if j != d]) for d in all_idx],
                    dtype=np.float64,
                )
                r_got = l_map[key]
                self.assertAlmostEqual(float(r_got["full_val"]), full_v, places=12)
                self.assertAlmostEqual(float(r_got["loyo_min"]), float(loyo_vs.min()), places=12)
                self.assertEqual(int(r_got["loyo_min_year"]), dc.YEARS[int(np.argmin(loyo_vs))])
                self.assertAlmostEqual(float(r_got["loyo_max"]), float(loyo_vs.max()), places=12)
                self.assertEqual(int(r_got["loyo_max_year"]), dc.YEARS[int(np.argmax(loyo_vs))])
                q25, q50, q75 = np.percentile(loyo_vs, [25.0, 50.0, 75.0])
                self.assertAlmostEqual(float(r_got["loyo_median"]), float(q50), places=12)
                self.assertAlmostEqual(float(r_got["loyo_iqr"]), float(q75 - q25), places=12)
                shifts = np.abs(loyo_vs - full_v)
                ord_i = sorted(range(dc.N_YEARS), key=lambda i: (-float(shifts[i]), i))
                self.assertAlmostEqual(float(r_got["max_abs_shift"]), float(shifts[ord_i[0]]), places=12)
                self.assertEqual(int(r_got["max_abs_shift_year"]), dc.YEARS[ord_i[0]])
                self.assertAlmostEqual(float(r_got["second_max_abs_shift"]), float(shifts[ord_i[1]]), places=12)
                self.assertEqual(int(r_got["second_max_abs_shift_year"]), dc.YEARS[ord_i[1]])
                exp_flips = int(np.sum(loyo_vs < 0.0)) if full_v > 0.0 else (
                    int(np.sum(loyo_vs > 0.0)) if full_v < 0.0 else 0
                )
                self.assertEqual(int(r_got["n_sign_flips"]), exp_flips)

    def test_bootstrap_tables_against_bruteforce(self):
        grid = _make_varying_grid(seed=2026)
        draws, seed, block, chunk = 30, 12345, 3, 11
        idx = dc.block_indices(dc.N_YEARS, block, draws, seed)

        # Verify block_indices matches score_grid.block_indices when importable.
        try:
            from scripts import score_grid as sg
        except ImportError:
            sg = None
        if sg is not None:
            np.testing.assert_array_equal(idx, sg.block_indices(dc.N_YEARS, block, draws, seed))

        grid_22 = dc._slice_grid_22(grid)
        cal = dc.build_calendar_table()
        specs = dc._spring_coexisting_specs(cal)
        _, per_method = dc.compute_cell_metrics(grid_22, cal)

        bp_rows = dc.compute_band_pairs(grid_22, per_method, idx, block, chunk)
        sw_rows = dc.compute_spring_within_lead(grid_22, per_method, specs, idx, block, chunk)
        st_rows = dc.compute_spring_transitions(grid_22, per_method, idx, block, chunk)

        # Precompute brute-force cell metrics [draws, 22, 12] for post, ham, pre.
        bf_methods = ("post", "ham", "pre")
        bf_metrics = (
            "r", "rmse", "nrmse", "mse",
            "murphy_bias_sq", "murphy_scale", "murphy_unexplained",
        )
        bf_pt = {
            m: {met: np.empty((22, 12), dtype=np.float64) for met in bf_metrics}
            for m in bf_methods
        }
        bf_bt = {
            m: {met: np.empty((draws, 22, 12), dtype=np.float64) for met in bf_metrics}
            for m in bf_methods
        }
        t22 = grid_22["truth"]
        for m in bf_methods:
            p22 = grid_22[m]
            for li in range(22):
                for k0 in range(12):
                    cm = _brute_cell_metrics(p22[li, k0], t22[li, k0])
                    for met in bf_metrics:
                        bf_pt[m][met][li, k0] = cm[met]
                    for d in range(draws):
                        sel = idx[d]
                        dm = _brute_cell_metrics(p22[li, k0, sel], t22[li, k0, sel])
                        for met in bf_metrics:
                            bf_bt[m][met][d, li, k0] = dm[met]

        # 1. Verify band_pairs across target_month, origin_month, ALL, disjoint & composite bands.
        bp_idx = {col: i for i, col in enumerate(dc.BAND_PAIRS_HEADER)}
        bp_map = {(r[0], r[1], r[2], r[4], r[5]): r for r in bp_rows}
        band_bounds = {name: (ls, le) for name, ls, le in dc.BANDS}
        check_bp_cases = [
            ("2-6", "target_month", 3, "post", "ham"),
            ("13-23", "origin_month", 2, "post", "ham"),
            ("2-23", "ALL", "ALL", "post", "pre"),
            ("7-12", "origin_month", 11, "post", "pre"),
        ]
        for bname, gby, gval, a_m, b_m in check_bp_cases:
            ls, le = band_bounds[bname]
            li_arr, k_arr = dc._group_cell_indices(ls, le, gby, gval)
            row = bp_map[(bname, gby, gval, a_m, b_m)]
            for met in bf_metrics:
                pt_exp = float(
                    np.mean(bf_pt[a_m][met][li_arr, k_arr] - bf_pt[b_m][met][li_arr, k_arr])
                )
                bt_exp = np.mean(
                    bf_bt[a_m][met][:, li_arr, k_arr] - bf_bt[b_m][met][:, li_arr, k_arr],
                    axis=1,
                )
                lo_e, hi_e = np.percentile(bt_exp, [2.5, 97.5])
                self.assertAlmostEqual(row[bp_idx["delta_" + met]], pt_exp, places=12)
                self.assertAlmostEqual(row[bp_idx["delta_" + met + "_low"]], float(lo_e), places=12)
                self.assertAlmostEqual(row[bp_idx["delta_" + met + "_high"]], float(hi_e), places=12)
            # delta_rms_rmse
            pt_drms = (
                math.sqrt(float(np.mean(bf_pt[a_m]["mse"][li_arr, k_arr])))
                - math.sqrt(float(np.mean(bf_pt[b_m]["mse"][li_arr, k_arr])))
            )
            bt_drms = (
                np.sqrt(np.mean(bf_bt[a_m]["mse"][:, li_arr, k_arr], axis=1))
                - np.sqrt(np.mean(bf_bt[b_m]["mse"][:, li_arr, k_arr], axis=1))
            )
            lo_e, hi_e = np.percentile(bt_drms, [2.5, 97.5])
            self.assertAlmostEqual(row[bp_idx["delta_rms_rmse"]], pt_drms, places=12)
            self.assertAlmostEqual(row[bp_idx["delta_rms_rmse_low"]], float(lo_e), places=12)
            self.assertAlmostEqual(row[bp_idx["delta_rms_rmse_high"]], float(hi_e), places=12)

        # 2. Verify spring_within_lead (single lead + COEXISTING_MEAN + DiD).
        sw_idx = {col: i for i, col in enumerate(dc.SPRING_WITHIN_LEAD_HEADER)}
        sw_map = {(r[0], r[1], r[2]): r for r in sw_rows}
        for dn in ("any_spring_vs_none", "full_spring_vs_none"):
            lead_list = specs[dn]
            for subj in ("post", "ham", "post_minus_ham", "post_minus_pre"):
                row_mean = sw_map[(dn, "COEXISTING_MEAN", subj)]
                for met in ("r", "rmse", "nrmse"):
                    pt_c_list, pt_nc_list, bt_d_list = [], [], []
                    for lead, c_ks, nc_ks in lead_list:
                        li = lead - 2
                        if subj in ("post", "ham"):
                            c_v = float(bf_pt[subj][met][li, c_ks].mean())
                            nc_v = float(bf_pt[subj][met][li, nc_ks].mean())
                            bt_d = (
                                bf_bt[subj][met][:, li, c_ks].mean(axis=1)
                                - bf_bt[subj][met][:, li, nc_ks].mean(axis=1)
                            )
                        else:
                            other = "ham" if subj == "post_minus_ham" else "pre"
                            c_v = float(
                                bf_pt["post"][met][li, c_ks].mean()
                                - bf_pt[other][met][li, c_ks].mean()
                            )
                            nc_v = float(
                                bf_pt["post"][met][li, nc_ks].mean()
                                - bf_pt[other][met][li, nc_ks].mean()
                            )
                            bt_d = (
                                (bf_bt["post"][met][:, li, c_ks].mean(axis=1) - bf_bt["post"][met][:, li, nc_ks].mean(axis=1))
                                - (bf_bt[other][met][:, li, c_ks].mean(axis=1) - bf_bt[other][met][:, li, nc_ks].mean(axis=1))
                            )
                        pt_c_list.append(c_v)
                        pt_nc_list.append(nc_v)
                        bt_d_list.append(bt_d)
                        # Also verify individual lead row.
                        row_l = sw_map[(dn, str(lead), subj)]
                        lo_l, hi_l = np.percentile(bt_d, [2.5, 97.5])
                        self.assertAlmostEqual(row_l[sw_idx["cross_" + met]], c_v, places=12)
                        self.assertAlmostEqual(row_l[sw_idx["nocross_" + met]], nc_v, places=12)
                        self.assertAlmostEqual(row_l[sw_idx["diff_" + met]], c_v - nc_v, places=12)
                        self.assertAlmostEqual(row_l[sw_idx["diff_" + met + "_low"]], float(lo_l), places=12)
                        self.assertAlmostEqual(row_l[sw_idx["diff_" + met + "_high"]], float(hi_l), places=12)

                    bt_mean = np.mean(np.stack(bt_d_list, axis=1), axis=1)
                    lo_m, hi_m = np.percentile(bt_mean, [2.5, 97.5])
                    self.assertAlmostEqual(row_mean[sw_idx["cross_" + met]], float(np.mean(pt_c_list)), places=12)
                    self.assertAlmostEqual(row_mean[sw_idx["nocross_" + met]], float(np.mean(pt_nc_list)), places=12)
                    self.assertAlmostEqual(
                        row_mean[sw_idx["diff_" + met]],
                        float(np.mean(pt_c_list) - np.mean(pt_nc_list)),
                        places=12,
                    )
                    self.assertAlmostEqual(row_mean[sw_idx["diff_" + met + "_low"]], float(lo_m), places=12)
                    self.assertAlmostEqual(row_mean[sw_idx["diff_" + met + "_high"]], float(hi_m), places=12)

        # 3. Verify spring_transitions (step=1 and step=3, individual + summaries + DiD).
        st_idx = {col: i for i, col in enumerate(dc.SPRING_TRANSITIONS_HEADER)}
        st_map = {(r[0], r[1], r[2], r[5], r[6]): r for r in st_rows}

        def _bf_trans12(step, l_start, l_end, subj, met):
            pt12 = np.empty(12, dtype=np.float64)
            bt12 = np.empty((draws, 12), dtype=np.float64)
            leads = list(range(l_start, l_end + 1))
            for om in dc.MONTHS:
                om0 = om - 1
                li_lat = np.array([L - 2 for L in leads], dtype=np.intp)
                li_ear = np.array([L + step - 2 for L in leads], dtype=np.intp)
                k0s = np.array([dc.target_k0_for_origin(L, om) for L in leads], dtype=np.intp)
                if subj in ("post", "ham", "pre"):
                    pt12[om0] = float(np.mean(bf_pt[subj][met][li_lat, k0s] - bf_pt[subj][met][li_ear, k0s]))
                    bt12[:, om0] = np.mean(
                        bf_bt[subj][met][:, li_lat, k0s] - bf_bt[subj][met][:, li_ear, k0s],
                        axis=1,
                    )
                else:
                    other = "ham" if subj == "post_minus_ham" else "pre"
                    pa = np.mean(bf_pt["post"][met][li_lat, k0s] - bf_pt["post"][met][li_ear, k0s])
                    pb = np.mean(bf_pt[other][met][li_lat, k0s] - bf_pt[other][met][li_ear, k0s])
                    ba = np.mean(
                        bf_bt["post"][met][:, li_lat, k0s] - bf_bt["post"][met][:, li_ear, k0s],
                        axis=1,
                    )
                    bb = np.mean(
                        bf_bt[other][met][:, li_lat, k0s] - bf_bt[other][met][:, li_ear, k0s],
                        axis=1,
                    )
                    pt12[om0] = float(pa - pb)
                    bt12[:, om0] = ba - bb
            return pt12, bt12

        for subj in ("post", "ham", "post_minus_ham"):
            for met in ("r", "rmse", "nrmse"):
                # step=1, range 2-22
                pt12, bt12 = _bf_trans12(1, 2, 22, subj, met)
                row_fm = st_map[(1, "2-22", "single_month", "Feb->Mar", subj)]
                lo, hi = np.percentile(bt12[:, 2], [2.5, 97.5])
                self.assertAlmostEqual(row_fm[st_idx["delta_" + met]], float(pt12[2]), places=12)
                self.assertAlmostEqual(row_fm[st_idx["delta_" + met + "_low"]], float(lo), places=12)
                self.assertAlmostEqual(row_fm[st_idx["delta_" + met + "_high"]], float(hi), places=12)

                row_svo = st_map[(1, "2-22", "spring_vs_other", "Spring_minus_Other9", subj)]
                pt_svo = float(pt12[[2, 3, 4]].mean() - pt12[[0, 1, 5, 6, 7, 8, 9, 10, 11]].mean())
                bt_svo = bt12[:, [2, 3, 4]].mean(axis=1) - bt12[:, [0, 1, 5, 6, 7, 8, 9, 10, 11]].mean(axis=1)
                lo, hi = np.percentile(bt_svo, [2.5, 97.5])
                self.assertAlmostEqual(row_svo[st_idx["delta_" + met]], pt_svo, places=12)
                self.assertAlmostEqual(row_svo[st_idx["delta_" + met + "_low"]], float(lo), places=12)
                self.assertAlmostEqual(row_svo[st_idx["delta_" + met + "_high"]], float(hi), places=12)

                # step=3, range 2-20
                pt12_3, bt12_3 = _bf_trans12(3, 2, 20, subj, met)
                row_fmay = st_map[(3, "2-20", "three_month", "Feb->May", subj)]
                lo, hi = np.percentile(bt12_3[:, 4], [2.5, 97.5])
                self.assertAlmostEqual(row_fmay[st_idx["delta_" + met]], float(pt12_3[4]), places=12)
                self.assertAlmostEqual(row_fmay[st_idx["delta_" + met + "_low"]], float(lo), places=12)
                self.assertAlmostEqual(row_fmay[st_idx["delta_" + met + "_high"]], float(hi), places=12)

                row_ns7 = st_map[(3, "2-20", "feb_may_vs_nospring7", "Feb->May_minus_NoSpring7", subj)]
                pt_ns7 = float(pt12_3[4] - pt12_3[[0, 1, 7, 8, 9, 10, 11]].mean())
                bt_ns7 = bt12_3[:, 4] - bt12_3[:, [0, 1, 7, 8, 9, 10, 11]].mean(axis=1)
                lo, hi = np.percentile(bt_ns7, [2.5, 97.5])
                self.assertAlmostEqual(row_ns7[st_idx["delta_" + met]], pt_ns7, places=12)
                self.assertAlmostEqual(row_ns7[st_idx["delta_" + met + "_low"]], float(lo), places=12)
                self.assertAlmostEqual(row_ns7[st_idx["delta_" + met + "_high"]], float(hi), places=12)

    def test_undefined_r_point_and_bootstrap_draw(self):
        # Case A: constant forecast in ham on cell L=3 (li=2), k=4 (k0=3, AMJ, origin=Feb=2).
        grid_a = _make_varying_grid(seed=505)
        grid_a["ham"][2, 3, :] = 0.25
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_npz(root / "ga.npz", grid_a)
            _write_synthetic_runs_root(root / "ra", grid_a)
            stderr_a = io.StringIO()
            with contextlib.redirect_stderr(stderr_a):
                dc.run(root / "ga.npz", root / "ra", root / "out_a", draws=25, seed=55)
            self.assertIn("ham", stderr_a.getvalue())

            bs_hdr, bs_body = _read_csv(root / "out_a" / "band_summary.csv")
            bs_map = {
                (r["band"], r["group_by"], r["group_value"], r["method"]): r
                for r in _as_dict_rows(bs_hdr, bs_body)
            }
            for band in ("2-6", "2-23"):
                for gby, gval in (("target_month", "4"), ("origin_month", "2"), ("ALL", "ALL")):
                    row = bs_map[(band, gby, gval, "ham")]
                    self.assertEqual(row["r"], "")
                    self.assertEqual(row["murphy_scale"], "")
                    self.assertEqual(row["murphy_unexplained"], "")
                    self.assertTrue(math.isfinite(float(row["rmse"])))
                    self.assertTrue(math.isfinite(float(row["nrmse"])))
                    self.assertTrue(math.isfinite(float(row["bias"])))
            # Unaffected band stays finite.
            self.assertNotEqual(bs_map[("7-12", "target_month", "4", "ham")]["r"], "")

            bp_hdr, bp_body = _read_csv(root / "out_a" / "band_pairs.csv")
            bp_map = {
                (r["band"], r["group_by"], r["group_value"], r["a"], r["b"]): r
                for r in _as_dict_rows(bp_hdr, bp_body)
            }
            row_bp = bp_map[("2-6", "target_month", "4", "post", "ham")]
            for col in (
                "delta_r", "delta_r_low", "delta_r_high",
                "delta_murphy_scale", "delta_murphy_scale_low", "delta_murphy_scale_high",
                "delta_murphy_unexplained", "delta_murphy_unexplained_low", "delta_murphy_unexplained_high",
            ):
                self.assertEqual(row_bp[col], "")
            self.assertTrue(math.isfinite(float(row_bp["delta_rmse"])))
            self.assertTrue(math.isfinite(float(row_bp["delta_rms_rmse"])))
            self.assertNotEqual(bp_map[("2-6", "target_month", "4", "post", "pre")]["delta_r"], "")

            # spring_within_lead.csv: L=3, k=4 is in cross for both definitions.
            sw_hdr, sw_body = _read_csv(root / "out_a" / "spring_within_lead.csv")
            sw_map = {
                (r["definition"], r["lead"], r["subject"]): r
                for r in _as_dict_rows(sw_hdr, sw_body)
            }
            for dn in ("any_spring_vs_none", "full_spring_vs_none"):
                for lead_lbl in ("3", "COEXISTING_MEAN"):
                    for subj in ("ham", "post_minus_ham"):
                        r_sw = sw_map[(dn, lead_lbl, subj)]
                        self.assertEqual(r_sw["cross_r"], "")
                        self.assertNotEqual(r_sw["nocross_r"], "")
                        self.assertEqual(r_sw["diff_r"], "")
                        self.assertEqual(r_sw["diff_r_low"], "")
                        self.assertEqual(r_sw["diff_r_high"], "")
                        self.assertTrue(math.isfinite(float(r_sw["diff_rmse"])))
                self.assertNotEqual(sw_map[(dn, "4", "ham")]["diff_r"], "")

            # spring_transitions.csv: L=3, k=4 hits Jan->Feb (L_later=3), Feb->Mar (L_earlier=3)
            # in step=1, and Nov->Feb (L_later=3, in NOSPRING7) in step=3.
            st_hdr, st_body = _read_csv(root / "out_a" / "spring_transitions.csv")
            st_map = {
                (r["step_months"], r["lead_range"], r["transition_type"], r["label"], r["subject"]): r
                for r in _as_dict_rows(st_hdr, st_body)
            }
            for key in (
                ("1", "2-22", "single_month", "Feb->Mar", "ham"),
                ("1", "2-22", "spring_vs_other", "Spring_minus_Other9", "post_minus_ham"),
                ("3", "2-20", "three_month", "Nov->Feb", "ham"),
                ("3", "2-20", "feb_may_vs_nospring7", "Feb->May_minus_NoSpring7", "post_minus_ham"),
            ):
                r_st = st_map[key]
                self.assertEqual(r_st["delta_r"], "")
                self.assertEqual(r_st["delta_r_low"], "")
                self.assertEqual(r_st["delta_r_high"], "")
                self.assertTrue(math.isfinite(float(r_st["delta_rmse"])))
            self.assertNotEqual(
                st_map[("1", "12-22", "spring_vs_other", "Spring_minus_Other9", "ham")]["delta_r"],
                "",
            )
            self.assertNotEqual(
                st_map[("3", "2-20", "three_month", "Feb->May", "ham")]["delta_r"],
                "",
            )

            # LOYO: constant forecast blanks full_val, loyo_min, and n_sign_flips for r.
            la_hdr, la_body = _read_csv(root / "out_a" / "loyo_sensitivity.csv")
            la_map = {
                (r["scope"], r["band"], r["subject"], r["metric"]): r
                for r in _as_dict_rows(la_hdr, la_body)
            }
            row_la = la_map[("band_all", "2-6", "ham", "r")]
            self.assertEqual(row_la["full_val"], "")
            self.assertEqual(row_la["loyo_min"], "")
            self.assertEqual(row_la["n_sign_flips"], "")

        # Case B: single-spike forecast in ham on L=2 (li=1), k=1 (k0=0, JFM):
        # finite point r, zero-variance on at least one bootstrap draw and when dropping year 1984.
        grid_b = _make_varying_grid(seed=606)
        grid_b["ham"][1, 0, :] = 0.5
        grid_b["ham"][1, 0, 0] = 1.5
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_npz(root / "gb.npz", grid_b)
            _write_synthetic_runs_root(root / "rb", grid_b)
            stderr_b = io.StringIO()
            with contextlib.redirect_stderr(stderr_b):
                dc.run(root / "gb.npz", root / "rb", root / "out_b", draws=40, seed=11)
            self.assertIn("band_pairs.csv", stderr_b.getvalue())

            bp_hdr, bp_body = _read_csv(root / "out_b" / "band_pairs.csv")
            bp_map = {
                (r["band"], r["group_by"], r["group_value"], r["a"], r["b"]): r
                for r in _as_dict_rows(bp_hdr, bp_body)
            }
            for band in ("2-6", "2-23"):
                row_jfm = bp_map[(band, "target_month", "1", "post", "ham")]
                self.assertTrue(math.isfinite(float(row_jfm["delta_r"])))
                self.assertEqual(row_jfm["delta_r_low"], "")
                self.assertEqual(row_jfm["delta_r_high"], "")
                self.assertTrue(math.isfinite(float(row_jfm["delta_murphy_scale"])))
                self.assertEqual(row_jfm["delta_murphy_scale_low"], "")
                self.assertEqual(row_jfm["delta_murphy_scale_high"], "")
                self.assertTrue(math.isfinite(float(row_jfm["delta_rmse_low"])))
                self.assertTrue(math.isfinite(float(row_jfm["delta_rms_rmse_high"])))

            # spring_within_lead.csv: L=2, k=1 is in nocross of any_spring_vs_none (excluded from full).
            swb_hdr, swb_body = _read_csv(root / "out_b" / "spring_within_lead.csv")
            swb_map = {
                (r["definition"], r["lead"], r["subject"]): r
                for r in _as_dict_rows(swb_hdr, swb_body)
            }
            for lead_lbl in ("2", "COEXISTING_MEAN"):
                for subj in ("ham", "post_minus_ham"):
                    r_swb = swb_map[("any_spring_vs_none", lead_lbl, subj)]
                    self.assertTrue(math.isfinite(float(r_swb["diff_r"])))
                    self.assertEqual(r_swb["diff_r_low"], "")
                    self.assertEqual(r_swb["diff_r_high"], "")
                    self.assertTrue(math.isfinite(float(r_swb["diff_rmse_low"])))
            self.assertTrue(
                math.isfinite(float(swb_map[("full_spring_vs_none", "COEXISTING_MEAN", "ham")]["diff_r_low"]))
            )

            # spring_transitions.csv: L=2, k=1 hits Nov->Dec (step=1) and Sep->Dec (step=3, NOSPRING7).
            stb_hdr, stb_body = _read_csv(root / "out_b" / "spring_transitions.csv")
            stb_map = {
                (r["step_months"], r["lead_range"], r["transition_type"], r["label"], r["subject"]): r
                for r in _as_dict_rows(stb_hdr, stb_body)
            }
            for key in (
                ("1", "2-22", "single_month", "Nov->Dec", "ham"),
                ("1", "2-22", "spring_vs_other", "Spring_minus_Other9", "post_minus_ham"),
                ("3", "2-20", "three_month", "Sep->Dec", "ham"),
                ("3", "2-20", "feb_may_vs_nospring7", "Feb->May_minus_NoSpring7", "post_minus_ham"),
            ):
                r_stb = stb_map[key]
                self.assertTrue(math.isfinite(float(r_stb["delta_r"])))
                self.assertEqual(r_stb["delta_r_low"], "")
                self.assertEqual(r_stb["delta_r_high"], "")
                self.assertTrue(math.isfinite(float(r_stb["delta_rmse_low"])))

            # LOYO: dropping year 1984 yields NaN r -> full_val kept, loyo_min and n_sign_flips blank; rmse finite.
            l_hdr, l_body = _read_csv(root / "out_b" / "loyo_sensitivity.csv")
            l_map = {
                (r["scope"], r["band"], r["subject"], r["metric"]): r
                for r in _as_dict_rows(l_hdr, l_body)
            }
            row_lr = l_map[("band_all", "2-6", "ham", "r")]
            self.assertTrue(math.isfinite(float(row_lr["full_val"])))
            self.assertEqual(row_lr["loyo_min"], "")
            self.assertEqual(row_lr["loyo_min_year"], "")
            self.assertEqual(row_lr["n_sign_flips"], "")
            row_lm = l_map[("band_all", "2-6", "ham", "rmse")]
            self.assertTrue(math.isfinite(float(row_lm["loyo_min"])))
            self.assertNotEqual(row_lm["n_sign_flips"], "")

    def test_validation_output_guards_and_cli(self):
        base_grid = _make_varying_grid(seed=707)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_gp = root / "grid.npz"
            good_rr = root / "runs"
            _write_npz(good_gp, base_grid)
            _write_synthetic_runs_root(good_rr, base_grid)

            # Optional valid years passes.
            opt_gp = root / "opt_grid.npz"
            _write_npz(opt_gp, dict(base_grid, years=np.asarray(dc.YEARS, dtype=np.int64)))
            loaded_g = dc.load_grid_npz(opt_gp)
            dc.load_runs_root(good_rr, loaded_g)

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
                    dc.load_grid_npz(p)

            # Nonexistent runs_root raises FileNotFoundError.
            with self.assertRaises(FileNotFoundError):
                dc.load_runs_root(root / "no_such_runs", loaded_g)

            # Mutate one run directory at a time, restoring cleanly after each assertion.
            target_dir = good_rr / "L02-M01-S42"
            rj_path = target_dir / "run.json"
            pc_path = target_dir / "predictions.csv"
            orig_rj = rj_path.read_text(encoding="utf-8")
            orig_pc = pc_path.read_text(encoding="utf-8")
            base_rec = json.loads(orig_rj)

            bad_jsons = [
                ("smoke_true", dict(base_rec, smoke=True)),
                ("synthetic_true", dict(base_rec, synthetic=True)),
                ("nonnull_error", dict(base_rec, error="boom")),
                ("bad_schema_version", dict(base_rec, schema_version="grid_v2")),
                ("bad_status", dict(base_rec, status="failed")),
                ("bad_input_slice", dict(base_rec, input_slice=[0, 3])),
                ("bad_target_months", dict(base_rec, target_months=[2, 3, 4])),
                ("bad_task_id", dict(base_rec, task_id=999)),
                ("bad_label_kind", dict(base_rec, label_kind="2mv")),
                ("weights_false", dict(base_rec, weights_saved_before_eval=False)),
                ("neg_train_mse", dict(base_rec, train_mse={"pre": [-0.1], "post": [0.1], "scratch": [0.1]})),
                ("empty_train_mse", dict(base_rec, train_mse={"pre": [], "post": [0.1], "scratch": [0.1]})),
                ("drift_code_sha", dict(base_rec, code_sha256={"train_grid.py": "c" * 64, "factorial.py": "b" * 64})),
            ]
            for label, rec in bad_jsons:
                try:
                    rj_path.write_text(json.dumps(rec), encoding="utf-8")
                    with self.assertRaises(ValueError, msg="run.json %s should fail" % label):
                        dc.load_runs_root(good_rr, loaded_g)
                finally:
                    rj_path.write_text(orig_rj, encoding="utf-8")

            # NaN constant in run.json rejected strictly.
            self.assertIn("[0.4, 0.25]", orig_rj)
            try:
                rj_path.write_text(
                    orig_rj.replace("[0.4, 0.25]", "[NaN, 0.25]"), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    dc.load_runs_root(good_rr, loaded_g)
            finally:
                rj_path.write_text(orig_rj, encoding="utf-8")

            # Missing run.json with failed.json present.
            try:
                rj_path.unlink()
                (target_dir / "failed.json").write_text('{"status":"failed"}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    dc.load_runs_root(good_rr, loaded_g)
            finally:
                if (target_dir / "failed.json").exists():
                    (target_dir / "failed.json").unlink()
                rj_path.write_text(orig_rj, encoding="utf-8")

            # Missing run directory.
            backup_dir = root / "backup_run_dir"
            try:
                shutil.move(str(target_dir), str(backup_dir))
                with self.assertRaises(ValueError):
                    dc.load_runs_root(good_rr, loaded_g)
            finally:
                shutil.move(str(backup_dir), str(target_dir))

            # Bad predictions.csv: header, truth mismatch across seeds / vs grid.
            pc_lines = orig_pc.splitlines()
            bad_pcs = [
                ("bad_header", "\n".join(["yr,truth,pre,post,scratch"] + pc_lines[1:]) + "\n"),
                ("short_rows", "\n".join(pc_lines[:-1]) + "\n"),
            ]
            # Truth mismatch > 1e-12 vs other seeds and > 1e-6 vs grid.
            p1 = pc_lines[1].split(",")
            p1[1] = repr(float(p1[1]) + 1e-4)
            bad_pcs.append(("truth_mismatch", "\n".join([pc_lines[0], ",".join(p1)] + pc_lines[2:]) + "\n"))
            for label, txt in bad_pcs:
                try:
                    pc_path.write_text(txt, encoding="utf-8")
                    with self.assertRaises(ValueError, msg="predictions.csv %s should fail" % label):
                        dc.load_runs_root(good_rr, loaded_g)
                finally:
                    pc_path.write_text(orig_pc, encoding="utf-8")

            # Cross-seed truth mismatch > 1e-12 (but < 1e-6 vs grid) rejected strictly.
            s43_pc = good_rr / "L02-M01-S43" / "predictions.csv"
            orig_s43 = s43_pc.read_text(encoding="utf-8")
            s43_lines = orig_s43.splitlines()
            s43_p1 = s43_lines[1].split(",")
            s43_p1[1] = repr(float(s43_p1[1]) + 1e-9)
            try:
                s43_pc.write_text(
                    "\n".join([s43_lines[0], ",".join(s43_p1)] + s43_lines[2:]) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    dc.load_runs_root(good_rr, loaded_g)
            finally:
                s43_pc.write_text(orig_s43, encoding="utf-8")

            # Invalid bootstrap parameter rejections.
            for kw in (
                {"draws": 0},
                {"draws": True},
                {"block_years": 0},
                {"block_years": dc.N_YEARS + 1},
                {"seed": -1},
                {"chunk": 0},
            ):
                with self.assertRaises(ValueError, msg="bootstrap %r should fail" % kw):
                    dc.run(good_gp, good_rr, root / "never_made", **kw)

            # Path-like CSV rejection.
            for bad_val in ("a/b", r"C:\secret\file"):
                with self.assertRaises(ValueError):
                    dc._serialize_csv(("col",), [(bad_val,)])

            # Output overwrite guards and results/ guard.
            non_empty = root / "non_empty"
            non_empty.mkdir()
            (non_empty / "keep.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                dc.run(good_gp, good_rr, non_empty, draws=10, seed=1)

            existing_file = root / "a_file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                dc.run(good_gp, good_rr, existing_file, draws=10, seed=1)

            with self.assertRaises(ValueError):
                dc._check_output_dir(dc.REPO_ROOT / "results" / "forbidden_diag")

            # CLI end-to-end wiring into an existing EMPTY directory + stdout checks.
            empty_out = root / "empty_out"
            empty_out.mkdir()
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = dc.main([
                    "--grid", str(good_gp),
                    "--runs-root", str(good_rr),
                    "--out", str(empty_out),
                    "--draws", "20",
                    "--seed", "7",
                    "--block-years", "3",
                    "--chunk", "9",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual({p.name for p in empty_out.iterdir()}, set(dc.OUTPUT_FILES))

            out_text = stdout.getvalue()
            self.assertIn("DIAGNOSE_CALENDAR_OK", out_text)
            self.assertIn("792 runs checked", out_text)
            self.assertIn("in-sample optimization loss", out_text)
            self.assertIn("calendar associations", out_text)
            self.assertIn("cell_equal", out_text)
            self.assertIn("rms_rmse", out_text)
            self.assertIn("pooled_nrmse", out_text)
            self.assertIsNone(dc._PATHLIKE.search(out_text))
            for fname in dc.OUTPUT_FILES:
                self.assertIn(fname, out_text)
                raw = (empty_out / fname).read_bytes()
                self.assertNotIn(b"\r", raw)
                txt = raw.decode("utf-8")
                self.assertNotIn("-0.0,", txt)
                self.assertIsNone(dc._PATHLIKE.search(txt))


if __name__ == "__main__":
    unittest.main()
