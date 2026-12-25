"""Unit and end-to-end tests for validation/audit_joint_contrasts.py.

Uses stdlib unittest only (plus optional numpy). Skips numpy-dependent tests
gracefully when numpy is unavailable. Python 3.9+ compatible.
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
from typing import Dict, List, Mapping, Sequence, Tuple
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_PATH = REPO_ROOT / "validation" / "audit_joint_contrasts.py"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_joint_contrasts", AUDIT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load audit_joint_contrasts.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ref_block_indices(n: int, block: int, draws: int, seed: int):
    rng = np.random.RandomState([seed, block])
    n_blocks = (n + block - 1) // block
    starts = rng.randint(0, n, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, n_blocks * block)[:, :n]


def _ref_metrics(pred, truth):
    err = pred - truth
    rmse = np.sqrt(np.mean(err * err, axis=-1))
    pd = pred - np.mean(pred, axis=-1, keepdims=True)
    td = truth - np.mean(truth, axis=-1, keepdims=True)
    sp = np.sqrt(np.mean(pd * pd, axis=-1))
    st = np.sqrt(np.mean(td * td, axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sp > 1e-12, np.mean(pd * td, axis=-1) / (sp * st), np.nan)
    return r, rmse


def _ref_boot_metrics(pred, truth, idx):
    draws = idx.shape[0]
    n_seasons = pred.shape[0]
    r_out = np.empty((draws, n_seasons), dtype=np.float64)
    rmse_out = np.empty((draws, n_seasons), dtype=np.float64)
    for d in range(draws):
        sel = idx[d]
        r_d, rm_d = _ref_metrics(pred[:, sel], truth[:, sel])
        r_out[d] = r_d
        rmse_out[d] = rm_d
    return r_out, rmse_out


def _fmt_val(val) -> str:
    if isinstance(val, (float, np.floating)):
        return "" if math.isnan(float(val)) else repr(float(val))
    return str(val)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([_fmt_val(v) for v in row])


def _read_csv(path: Path) -> Tuple[List[str], List[List[str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _build_synthetic_data(audit, seed: int = 12345, constant_ocean: bool = False):
    rng = np.random.RandomState(seed)
    n_seasons = len(audit.SEASONS)
    n_years = audit.N_YEARS
    ys = np.arange(n_years, dtype=np.float64)[None, :]
    ks = np.arange(n_seasons, dtype=np.float64)[:, None]
    # Strictly increasing per season so every block resample has nonzero variance.
    truth = (ys - 8.5) * 0.15 + 0.03 * np.sin(0.9 * ys + 0.5 * ks) + 0.05 * (ks - 5.5)

    # raw: [12, 18, 3] (adapter-invariant)
    raw_ocean = (
        truth[:, :, None]
        + 0.35
        + 0.12 * rng.randn(n_seasons, n_years, len(audit.OCEAN_SEEDS))
    )
    # monthly_ocean: [12, 18, 3]
    ref_ocean = (
        truth[:, :, None]
        + 0.25
        + 0.10 * rng.randn(n_seasons, n_years, len(audit.OCEAN_SEEDS))
    )
    # variants: dict variant -> [12, 18, 3, 3]
    var_members: Dict[str, object] = {}
    for v_idx, variant in enumerate(audit.VARIANTS):
        scale = 0.08 + 0.008 * v_idx
        arr = truth[:, :, None, None] + scale * rng.randn(
            n_seasons, n_years, len(audit.OCEAN_SEEDS), len(audit.ADAPTER_SEEDS)
        )
        if constant_ocean and variant == "ocean":
            arr[0, :, :, :] = 0.3
        var_members[variant] = arr

    ensembles = {
        "raw": raw_ocean.mean(axis=2),
        "monthly_ocean": ref_ocean.mean(axis=2),
    }
    for variant in audit.VARIANTS:
        ensembles[variant] = var_members[variant].mean(axis=(2, 3))
    return truth, raw_ocean, ref_ocean, var_members, ensembles


def _write_runs_and_ref(
    audit,
    runs_root: Path,
    ref_root: Path,
    truth,
    raw_ocean,
    ref_ocean,
    var_members,
    shuffle: bool = True,
) -> None:
    shuf = random.Random(77)
    for y_idx, year in enumerate(audit.YEARS):
        for s_idx, oseed in enumerate(audit.OCEAN_SEEDS):
            for a_idx, aseed in enumerate(audit.ADAPTER_SEEDS):
                tname = f"Y{year}-S{oseed}-A{aseed}"
                rows: List[List[object]] = []
                add_skip = (y_idx == 0 and s_idx == 0 and a_idx == 0)
                for m_idx in range(12):
                    month = m_idx + 1
                    t_val = float(truth[m_idx, y_idx])
                    r_val = float(raw_ocean[m_idx, y_idx, s_idx])
                    rows.append([year, month, oseed, aseed, "raw", 0, t_val, r_val])
                    for variant in audit.VARIANTS:
                        p_val = float(var_members[variant][m_idx, y_idx, s_idx, a_idx])
                        rows.append([
                            year, month, oseed, aseed, variant,
                            audit.PRIMARY_STEP, t_val, p_val,
                        ])
                        if add_skip and variant in ("ocean", "joint"):
                            rows.append([
                                year, month, oseed, aseed, variant, 20, t_val, p_val + 1,
                            ])
                            rows.append([
                                year, month, oseed, aseed, variant, 120, t_val, p_val - 1,
                            ])
                if shuffle:
                    shuf.shuffle(rows)
                _write_csv(runs_root / tname / "predictions.csv", audit.PRED_HEADER, rows)

    for m_idx in range(12):
        month = m_idx + 1
        for s_idx, oseed in enumerate(audit.OCEAN_SEEDS):
            rname = f"L07-M{month:02d}-S{oseed:02d}"
            rows = []
            for year in audit.REF_YEARS:
                if year >= audit.FIRST_YEAR:
                    y_idx = year - audit.FIRST_YEAR
                    t_val = float(truth[m_idx, y_idx])
                    post_val = float(ref_ocean[m_idx, y_idx, s_idx])
                else:
                    t_val = 0.01 * (year - 1990)
                    post_val = t_val + 0.2
                rows.append([year, t_val, post_val + 0.05, post_val, post_val - 0.05])
            if shuffle:
                shuf.shuffle(rows)
            _write_csv(ref_root / rname / "predictions.csv", audit.REF_HEADER, rows)


def _build_paired_rows_ref(
    audit,
    ensembles: Mapping[str, object],
    truth,
    draws: int,
    seed: int = 20261225,
):
    needed = sorted({m for pair in audit.PAIRED_PAIRS for m in pair})
    points = {m: _ref_metrics(ensembles[m], truth) for m in needed}
    n_years = audit.N_YEARS

    loo_rmse = {}
    rmse_1516 = {}
    keep_1516 = [j for j in range(n_years) if j not in (15, 16)]
    for m in needed:
        p = ensembles[m]
        arr = np.empty((n_years, 12), dtype=np.float64)
        for i in range(n_years):
            keep = [j for j in range(n_years) if j != i]
            _, rm = _ref_metrics(p[:, keep], truth[:, keep])
            arr[i] = rm
        loo_rmse[m] = arr
        _, rm_x = _ref_metrics(p[:, keep_1516], truth[:, keep_1516])
        rmse_1516[m] = rm_x

    boot_cache = {}
    for block in audit.BLOCKS:
        idx = _ref_block_indices(n_years, block, draws, seed)
        boot_cache[block] = {
            m: _ref_boot_metrics(ensembles[m], truth, idx) for m in needed
        }

    rows: List[List[object]] = []
    season_labels = audit.SEASONS + ("ALL",)
    for a, b in audit.PAIRED_PAIRS:
        loo_diff = loo_rmse[a] - loo_rmse[b]
        loo_all = loo_diff.mean(axis=1)
        d1516 = rmse_1516[a] - rmse_1516[b]
        for k, season in enumerate(season_labels):
            if k < 12:
                d_rmse = float(points[a][1][k] - points[b][1][k])
                d_r_pt = float(points[a][0][k] - points[b][0][k])
                l_min = float(loo_diff[:, k].min())
                l_max = float(loo_diff[:, k].max())
                ex_15 = float(loo_diff[15, k])
                ex_1516 = float(d1516[k])
            else:
                d_rmse = float(points[a][1].mean() - points[b][1].mean())
                d_r_pt = float(points[a][0].mean() - points[b][0].mean())
                l_min = float(loo_all.min())
                l_max = float(loo_all.max())
                ex_15 = float(loo_all[15])
                ex_1516 = float(d1516.mean())
            for block in audit.BLOCKS:
                ra, rma = boot_cache[block][a]
                rb, rmb = boot_cache[block][b]
                if k < 12:
                    rm_draws = rma[:, k] - rmb[:, k]
                    r_draws = ra[:, k] - rb[:, k]
                else:
                    rm_draws = (rma - rmb).mean(axis=1)
                    r_draws = (ra - rb).mean(axis=1)
                ml, mh = np.percentile(rm_draws, [2.5, 97.5])
                if math.isnan(d_r_pt) or np.isnan(r_draws).any():
                    dr = rl = rh = float("nan")
                else:
                    rl_v, rh_v = np.percentile(r_draws, [2.5, 97.5])
                    dr, rl, rh = d_r_pt, float(rl_v), float(rh_v)
                rows.append([
                    a, b, season, block, d_rmse, float(ml), float(mh),
                    dr, rl, rh, l_min, l_max, ex_15, ex_1516,
                ])
    return rows, boot_cache[audit.FAMILYWISE_BLOCK], points


def _write_paired(audit, path: Path, rows: Sequence[Sequence[object]]) -> None:
    _write_csv(path, audit.PAIRED_HEADER, rows)


@unittest.skipIf(np is None, "numpy not installed")
class AuditJointContrastsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = _load_audit_module()
        cls.tmpdir_obj = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmpdir_obj.name)
        cls.runs_root = cls.base / "runs"
        cls.ref_root = cls.base / "ref"
        cls.scores_dir = cls.base / "scores"
        cls.draws = 40

        (
            cls.truth,
            cls.raw_ocean,
            cls.ref_ocean,
            cls.var_members,
            cls.ensembles,
        ) = _build_synthetic_data(cls.audit, seed=12345, constant_ocean=False)
        _write_runs_and_ref(
            cls.audit,
            cls.runs_root,
            cls.ref_root,
            cls.truth,
            cls.raw_ocean,
            cls.ref_ocean,
            cls.var_members,
            shuffle=True,
        )
        cls.paired_rows, cls.boot3, cls.points = _build_paired_rows_ref(
            cls.audit, cls.ensembles, cls.truth, draws=cls.draws
        )
        _write_paired(cls.audit, cls.scores_dir / "paired.csv", cls.paired_rows)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir_obj.cleanup()

    def _fresh_dir(self, name: str) -> Path:
        path = self.base / name
        if path.exists():
            shutil.rmtree(str(path))
        return path

    def test_hand_calculated_metrics_and_period_splits(self) -> None:
        a = self.audit
        n_years = a.N_YEARS
        truth = np.tile(np.arange(n_years, dtype=np.float64), (12, 1))
        # Model A: offset +0.1 for seasons 0..10, +1.3 for DJF (index 11).
        pred_a = truth.copy()
        pred_a[:11] += 0.1
        pred_a[11] += 1.3
        # Model B: scaled + shifted so index 15 and 16 carry distinct errors.
        pred_b = truth.copy()
        pred_b[:, :15] += 0.2
        pred_b[:, 15] += 1.0
        pred_b[:, 16] += 2.0
        pred_b[:, 17] += 0.2

        w_full = np.full((1, n_years), 1.0 / n_years)
        w_loo = (1.0 - np.eye(n_years)) / (n_years - 1)
        w_1516 = np.full((1, n_years), 1.0 / (n_years - 2))
        w_1516[0, 15] = 0.0
        w_1516[0, 16] = 0.0

        r_a, rm_a = a.weighted_rmse_r(pred_a, truth, w_full)
        r_b, rm_b = a.weighted_rmse_r(pred_b, truth, w_full)
        self.assertAlmostEqual(float(rm_a[0, 0]), 0.1, places=12)
        self.assertAlmostEqual(float(rm_a[0, 11]), 1.3, places=12)
        self.assertAlmostEqual(float(r_a[0, 0]), 1.0, places=12)
        expected_rm_b = math.sqrt((16 * 0.04 + 1.0 + 4.0) / 18.0)
        self.assertAlmostEqual(float(rm_b[0, 0]), expected_rm_b, places=12)
        self.assertAlmostEqual(float(rm_a[0, 0] - rm_b[0, 0]), 0.1 - expected_rm_b, places=12)

        # Manual Pearson r check for pred_b vs truth on season 0.
        xb = pred_b[0] - pred_b[0].mean()
        xt = truth[0] - truth[0].mean()
        exp_rb = float(np.mean(xb * xt) / (np.std(xb) * np.std(xt)))
        self.assertAlmostEqual(float(r_b[0, 0]), exp_rb, places=12)
        self.assertAlmostEqual(float(r_a[0, 0] - r_b[0, 0]), 1.0 - exp_rb, places=12)

        _, loo_a = a.weighted_rmse_r(pred_a, truth, w_loo)
        _, loo_b = a.weighted_rmse_r(pred_b, truth, w_loo)
        loo_d = loo_a[:, 0] - loo_b[:, 0]
        exp_ex15 = 0.1 - math.sqrt((16 * 0.04 + 4.0) / 17.0)
        exp_ex16 = 0.1 - math.sqrt((16 * 0.04 + 1.0) / 17.0)
        exp_other = 0.1 - math.sqrt((15 * 0.04 + 1.0 + 4.0) / 17.0)
        self.assertAlmostEqual(float(loo_d[15]), exp_ex15, places=12)
        self.assertAlmostEqual(float(loo_d.min()), exp_other, places=12)
        self.assertAlmostEqual(float(loo_d.max()), exp_ex16, places=12)

        _, x_a = a.weighted_rmse_r(pred_a, truth, w_1516)
        _, x_b = a.weighted_rmse_r(pred_b, truth, w_1516)
        self.assertAlmostEqual(float(x_a[0, 0] - x_b[0, 0]), 0.1 - 0.2, places=12)

        forecasts = np.zeros((len(a.MODELS), 12, n_years), dtype=np.float64)
        forecasts[a.MODEL_INDEX["joint"]] = pred_a
        forecasts[a.MODEL_INDEX["ocean"]] = pred_b
        pd_rows = a.build_periods_rows(forecasts, truth)
        self.assertEqual(len(pd_rows), 120)
        by_key = {(r[0], r[1], r[3], r[4], r[5]): r for r in pd_rows}

        # 2000-2006 (n=7) and 2007-2017 (n=11) checks.
        row_p1_all = by_key[(2000, 2006, "joint", "ocean", "ALL")]
        row_p1_djf = by_key[(2000, 2006, "joint", "ocean", "DJF")]
        row_p2_all = by_key[(2007, 2017, "joint", "ocean", "ALL")]
        self.assertEqual(row_p1_all[2], 7)
        self.assertEqual(row_p2_all[2], 11)
        self.assertAlmostEqual(row_p1_all[6], (11 * 0.1 + 1.3) / 12.0, places=12)
        self.assertAlmostEqual(row_p1_djf[6], 1.3, places=12)
        self.assertAlmostEqual(row_p1_all[7], 0.2, places=12)
        self.assertAlmostEqual(row_p1_all[8], 0.2 - 0.2, places=12)
        pooled_rms_p1 = math.sqrt((11 * 0.01 + 1.69) / 12.0)
        self.assertGreater(abs(row_p1_all[6] - pooled_rms_p1), 0.1)
        exp_p2_b = math.sqrt((9 * 0.04 + 1.0 + 4.0) / 11.0)
        self.assertAlmostEqual(row_p2_all[7], exp_p2_b, places=12)
        self.assertAlmostEqual(row_p2_all[8], 0.2 - exp_p2_b, places=12)

    def test_bootstrap_equivalence_constant_and_outlier(self) -> None:
        a = self.audit
        draws = 60
        pred = self.ensembles["joint"].copy()
        truth = self.truth.copy()
        # Season 0: constant prediction -> NaN r in every draw.
        pred[0, :] = 0.3
        # Season 1: single outlier at index 17 -> constant resamples & cancellation.
        pred[1, :] = 0.2
        pred[1, 17] = 5.0

        saw_nan_outlier = False
        for block in a.BLOCKS:
            idx = _ref_block_indices(a.N_YEARS, block, draws, a.BOOTSTRAP_SEED)
            ref_r, ref_rmse = _ref_boot_metrics(pred, truth, idx)
            w = a.block_weights(a.N_YEARS, block, draws, a.BOOTSTRAP_SEED)
            got_r, got_rmse = a.weighted_rmse_r(pred, truth, w)

            self.assertEqual(got_r.shape, (draws, 12))
            self.assertEqual(got_rmse.shape, (draws, 12))
            np.testing.assert_allclose(got_rmse, ref_rmse, atol=1e-12, rtol=0.0)
            np.testing.assert_array_equal(np.isnan(got_r), np.isnan(ref_r))
            self.assertTrue(np.isnan(got_r[:, 0]).all())
            if np.isnan(got_r[:, 1]).any():
                saw_nan_outlier = True
            finite = ~np.isnan(ref_r)
            np.testing.assert_allclose(got_r[finite], ref_r[finite], atol=1e-12, rtol=0.0)
        self.assertTrue(saw_nan_outlier)

    def test_end_to_end_and_main_stdout(self) -> None:
        a = self.audit
        out_dir = self._fresh_dir("out_e2e")
        res = a.run_audit(
            self.runs_root, self.ref_root, self.scores_dir, out_dir, draws=self.draws
        )
        self.assertEqual(res["rows"], 1170)
        self.assertEqual(res["familywise_rows"], 56)
        self.assertEqual(res["period_rows"], 120)
        self.assertLessEqual(res["max_err"], a.STAT_TOL)

        fw_hdr, fw_rows = _read_csv(out_dir / "familywise.csv")
        pd_hdr, pd_rows = _read_csv(out_dir / "periods.csv")
        self.assertEqual(fw_hdr, a.FAMILYWISE_HEADER)
        self.assertEqual(pd_hdr, a.PERIODS_HEADER)
        self.assertEqual(len(fw_rows), 56)
        self.assertEqual(len(pd_rows), 120)

        fam_counts: Dict[str, int] = {}
        fam_hw: Dict[str, set] = {}
        for row in fw_rows:
            fam = row[0]
            delta = float(row[5])
            hw = float(row[6])
            lo = float(row[7])
            hi = float(row[8])
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            fam_hw.setdefault(fam, set()).add(hw)
            self.assertAlmostEqual(0.5 * (lo + hi), delta, places=12)
            self.assertAlmostEqual(hi - delta, hw, places=12)

        self.assertEqual(fam_counts, {"primary": 2, "all_pairs": 30, "seasonal": 24})
        for fam, hws in fam_hw.items():
            self.assertEqual(len(hws), 1, msg=f"non-uniform half_width in {fam}")

        # Verify common half_width against independent synchronous calculation.
        fam_defs = {
            "primary": [(x, y, "ALL") for x, y in a.PRIMARY_PAIRS],
            "all_pairs": [(x, y, "ALL") for x, y in a.PAIRED_PAIRS],
            "seasonal": [(x, y, s) for x, y in a.PRIMARY_PAIRS for s in a.SEASONS],
        }
        for fam, items in fam_defs.items():
            devs = []
            for x, y, s in items:
                if s == "ALL":
                    d_pt = float(self.points[x][1].mean() - self.points[y][1].mean())
                    d_bt = (self.boot3[x][1] - self.boot3[y][1]).mean(axis=1)
                else:
                    k = a.SEASONS.index(s)
                    d_pt = float(self.points[x][1][k] - self.points[y][1][k])
                    d_bt = self.boot3[x][1][:, k] - self.boot3[y][1][:, k]
                devs.append(np.abs(d_bt - d_pt))
            exp_hw = float(np.percentile(np.column_stack(devs).max(axis=1), 95.0))
            got_hw = next(iter(fam_hw[fam]))
            self.assertAlmostEqual(got_hw, exp_hw, places=12)

        p1_rows = [r for r in pd_rows if r[0] == "2000" and r[1] == "2006"]
        p2_rows = [r for r in pd_rows if r[0] == "2007" and r[1] == "2017"]
        self.assertEqual(len(p1_rows), 60)
        self.assertEqual(len(p2_rows), 60)

        pd_by_key = {(int(r[0]), int(r[1]), r[3], r[4], r[5]): r for r in pd_rows}
        for first_y, last_y, start, end in ((2000, 2006, 0, 7), (2007, 2017, 7, 18)):
            for x, y in a.PRIMARY_PAIRS:
                rm_x = np.sqrt(
                    ((self.ensembles[x][:, start:end] - self.truth[:, start:end]) ** 2).mean(1)
                )
                rm_y = np.sqrt(
                    ((self.ensembles[y][:, start:end] - self.truth[:, start:end]) ** 2).mean(1)
                )
                for season, ex, ey in (
                    ("ALL", float(rm_x.mean()), float(rm_y.mean())),
                    ("DJF", float(rm_x[11]), float(rm_y[11])),
                ):
                    got = pd_by_key[(first_y, last_y, x, y, season)]
                    self.assertEqual(int(got[2]), end - start)
                    self.assertAlmostEqual(float(got[6]), ex, places=12)
                    self.assertAlmostEqual(float(got[7]), ey, places=12)
                    self.assertAlmostEqual(float(got[8]), ex - ey, places=12)

        # Verify main() stdout with patched DEFAULT_DRAWS=20.
        scores20 = self._fresh_dir("scores20")
        rows20, _, _ = _build_paired_rows_ref(
            a, self.ensembles, self.truth, draws=20
        )
        _write_paired(a, scores20 / "paired.csv", rows20)
        out20 = self._fresh_dir("out20")
        buf = io.StringIO()
        with mock.patch.object(a, "DEFAULT_DRAWS", 20), contextlib.redirect_stdout(buf):
            code = a.main([
                "--runs-root", str(self.runs_root),
                "--reference", str(self.ref_root),
                "--scores", str(scores20),
                "--out", str(out20),
            ])
        self.assertEqual(code, 0)
        line = buf.getvalue().strip()
        self.assertRegex(line, r"^rows=1170 max_err=\d\.\d{3}e[+-]\d{2,} PASS$")
        self.assertNotIn("/", line)
        self.assertNotIn("\\", line)
        self.assertNotIn(str(self.base), line)

    def test_constant_r_blank_nan_rules(self) -> None:
        a = self.audit
        sub = self._fresh_dir("const_r")
        runs_c = sub / "runs"
        ref_c = sub / "ref"
        scores_c = sub / "scores"
        truth, raw_o, ref_o, var_m, ens = _build_synthetic_data(
            a, seed=999, constant_ocean=True
        )
        _write_runs_and_ref(a, runs_c, ref_c, truth, raw_o, ref_o, var_m, shuffle=False)
        rows_c, _, _ = _build_paired_rows_ref(a, ens, truth, draws=20)
        _write_paired(a, scores_c / "paired.csv", rows_c)

        out_ok = sub / "out_ok"
        res = a.run_audit(runs_c, ref_c, scores_c, out_ok, draws=20)
        self.assertEqual(res["rows"], 1170)

        # Locate an expected-blank row (joint vs ocean, JFM, B=3) and finite row (joint vs raw).
        blank_idx = next(
            i for i, r in enumerate(rows_c)
            if (r[0], r[1], r[2], r[3]) == ("joint", "ocean", "JFM", 3)
        )
        fin_idx = next(
            i for i, r in enumerate(rows_c)
            if (r[0], r[1], r[2], r[3]) == ("joint", "raw", "JFM", 3)
        )

        for label, idx, col_i, bad_val in (
            ("blank_to_zero", blank_idx, 7, "0.0"),
            ("blank_to_nan", blank_idx, 7, "nan"),
            ("rlow_blank_to_zero", blank_idx, 8, "0.0"),
            ("rhigh_blank_to_nan", blank_idx, 9, "nan"),
            ("finite_to_blank", fin_idx, 7, ""),
            ("rlow_finite_to_blank", fin_idx, 8, ""),
            ("rhigh_finite_to_blank", fin_idx, 9, ""),
            ("finite_to_inf", fin_idx, 7, "inf"),
            ("finite_to_neginf", fin_idx, 8, "-inf"),
            ("rmse_blank", fin_idx, 4, ""),
            ("rmse_nan", fin_idx, 4, "nan"),
        ):
            t_scores = sub / f"scores_{label}"
            bad_rows = [list(r) for r in rows_c]
            bad_rows[idx][col_i] = bad_val
            _write_paired(a, t_scores / "paired.csv", bad_rows)
            out_bad = sub / f"out_{label}"
            with self.assertRaises(ValueError):
                a.run_audit(runs_c, ref_c, t_scores, out_bad, draws=20)
            self.assertFalse(out_bad.exists())

    def test_tamper_paired_columns_and_structure(self) -> None:
        a = self.audit
        # Perturb each of the 10 verified numeric columns by 1e-6 (> 1e-7).
        for col_idx in range(4, 14):
            t_scores = self._fresh_dir(f"tamper_col_{col_idx}")
            bad_rows = [list(r) for r in self.paired_rows]
            bad_rows[0][col_idx] = float(bad_rows[0][col_idx]) + 1e-6
            _write_paired(a, t_scores / "paired.csv", bad_rows)
            out_bad = self._fresh_dir(f"out_col_{col_idx}")
            with self.assertRaises(ValueError):
                a.run_audit(
                    self.runs_root, self.ref_root, t_scores, out_bad, draws=self.draws
                )
            self.assertFalse(out_bad.exists())

        # Missing row, duplicate row, swapped (a, b).
        missing_rows = [list(r) for r in self.paired_rows[:-1]]
        dup_rows = [list(r) for r in self.paired_rows] + [list(self.paired_rows[0])]
        swap_rows = [list(r) for r in self.paired_rows]
        swap_rows[0][0], swap_rows[0][1] = swap_rows[0][1], swap_rows[0][0]
        for label, bad_rows in (
            ("missing_row", missing_rows),
            ("duplicate_row", dup_rows),
            ("swapped_pair", swap_rows),
        ):
            t_scores = self._fresh_dir(f"tamper_{label}")
            _write_paired(a, t_scores / "paired.csv", bad_rows)
            out_bad = self._fresh_dir(f"out_{label}")
            with self.assertRaises(ValueError):
                a.run_audit(
                    self.runs_root, self.ref_root, t_scores, out_bad, draws=self.draws
                )
            self.assertFalse(out_bad.exists())

    def test_tamper_input_files_and_out_safety(self) -> None:
        a = self.audit
        task_csv = self.runs_root / "Y2000-S42-A101" / "predictions.csv"
        ref_csv = self.ref_root / "L07-M01-S42" / "predictions.csv"
        orig_task = task_csv.read_bytes()
        orig_ref = ref_csv.read_bytes()

        def run_expect_fail(name: str, exc_type) -> None:
            out_bad = self._fresh_dir(name)
            with self.assertRaises(exc_type):
                a.run_audit(
                    self.runs_root, self.ref_root, self.scores_dir, out_bad, draws=self.draws
                )
            self.assertFalse(out_bad.exists())

        # 1. Truth mismatch > 1e-6 in multimodal task (must hit a selected row).
        try:
            hdr, body = _read_csv(task_csv)
            sel_i = next(
                i for i, r in enumerate(body) if int(r[5]) in (0, a.PRIMARY_STEP)
            )
            body[sel_i][6] = repr(float(body[sel_i][6]) + 2e-6)
            _write_csv(task_csv, hdr, body)
            run_expect_fail("out_mm_truth", ValueError)
        finally:
            task_csv.write_bytes(orig_task)

        # 2. Truth mismatch > 1e-6 in reference file (for year >= 2000).
        try:
            hdr, body = _read_csv(ref_csv)
            for row in body:
                if int(row[0]) == 2000:
                    row[1] = repr(float(row[1]) + 2e-6)
                    break
            _write_csv(ref_csv, hdr, body)
            run_expect_fail("out_ref_truth", ValueError)
        finally:
            ref_csv.write_bytes(orig_ref)

        # 3. Raw step 0 adapter-seed divergence > 1e-6.
        try:
            hdr, body = _read_csv(task_csv)
            for row in body:
                if row[4] == "raw" and int(row[5]) == 0:
                    row[7] = repr(float(row[7]) + 2e-6)
                    break
            _write_csv(task_csv, hdr, body)
            run_expect_fail("out_raw_div", ValueError)
        finally:
            task_csv.write_bytes(orig_task)

        # 4. Missing selected key in task predictions.csv.
        try:
            hdr, body = _read_csv(task_csv)
            drop_i = next(i for i, r in enumerate(body) if int(r[5]) == a.PRIMARY_STEP)
            body.pop(drop_i)
            _write_csv(task_csv, hdr, body)
            run_expect_fail("out_missing_key", ValueError)
        finally:
            task_csv.write_bytes(orig_task)

        # 5. Duplicate selected key in task predictions.csv.
        try:
            hdr, body = _read_csv(task_csv)
            dup = next(list(r) for r in body if int(r[5]) == a.PRIMARY_STEP)
            body.append(dup)
            _write_csv(task_csv, hdr, body)
            run_expect_fail("out_dup_key", ValueError)
        finally:
            task_csv.write_bytes(orig_task)

        # 6. Reference CSV duplicate year and missing year rejection.
        try:
            hdr, body = _read_csv(ref_csv)
            _write_csv(ref_csv, hdr, body + [list(body[0])])
            run_expect_fail("out_ref_dup_year", ValueError)
        finally:
            ref_csv.write_bytes(orig_ref)

        try:
            hdr, body = _read_csv(ref_csv)
            _write_csv(ref_csv, hdr, body[:-1])
            run_expect_fail("out_ref_missing_year", ValueError)
        finally:
            ref_csv.write_bytes(orig_ref)

        # 7. Refuse to overwrite existing --out or stale .partial directory.
        existing = self._fresh_dir("out_existing")
        existing.mkdir()
        with self.assertRaises(FileExistsError):
            a.run_audit(
                self.runs_root, self.ref_root, self.scores_dir, existing, draws=self.draws
            )

        stale_out = self._fresh_dir("out_stale")
        stale_partial = self._fresh_dir("out_stale.partial")
        stale_partial.mkdir()
        with self.assertRaises(FileExistsError):
            a.run_audit(
                self.runs_root, self.ref_root, self.scores_dir, stale_out, draws=self.draws
            )
        self.assertFalse(stale_out.exists())

        # 8. Refuse --out inside --runs-root, --reference, or --scores.
        for bad_out in (
            self.runs_root / "diag",
            self.ref_root / "diag",
            self.scores_dir / "diag",
        ):
            with self.assertRaises(ValueError):
                a.run_audit(
                    self.runs_root, self.ref_root, self.scores_dir, bad_out, draws=self.draws
                )
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
