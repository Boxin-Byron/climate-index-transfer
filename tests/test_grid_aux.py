"""Tests for scripts/grid_aux.py (unittest, synthetic data only).

Pure-standard-library tests always run.  numpy tests are skipped without numpy and
the NetCDF reader tests without netCDF4.
"""

import contextlib
import csv
import datetime
import gzip
import hashlib
import io
import json
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import grid_aux as ga  # noqa: E402

aux = ga.aux

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore
try:
    import netCDF4 as nc4  # type: ignore
except ImportError:  # pragma: no cover
    nc4 = None  # type: ignore

HAS_NP = np is not None
HAS_NC = HAS_NP and nc4 is not None

LITERAL_EXPERIMENTS = (
    ("B0_raw", (), "raw"),
    ("B0_cal", ("ocean",), "ridge"),
    ("B1_soi", ("ocean", "soi_mam"), "ridge"),
    ("B2_slp", ("ocean", "slp_grad_mam"), "ridge"),
    ("B3_olr_boxes", ("ocean", "olr_w_mam", "olr_c_mam", "olr_e_mam"), "ridge"),
    ("B3_olr_index", ("ocean", "olr_idx_mam"), "ridge"),
    (
        "B4_joint",
        ("ocean", "soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam"),
        "ridge",
    ),
    (
        "B4_joint_negctrl",
        ("ocean", "soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam"),
        "ridge_negctrl_roll1",
    ),
    ("B12_pressure", ("ocean", "soi_mam", "slp_grad_mam"), "ridge"),
)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def naive_window_months(lead, year, k):
    """(year, month) of the three atmospheric months, stepping back one month at a time."""

    def step_back(ym):
        y, m = ym
        return (y - 1, 12) if m == 1 else (y, m - 1)

    cur = (year, k + 1)  # first target month
    for _ in range(max(1, lead - 1)):
        cur = step_back(cur)  # last ocean input month
    months = []
    for _ in range(3):
        cur = step_back(cur)
        months.append(cur)
    return months


def sha_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_audit(path, hashes, missing=None):
    with open(str(path), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        header = ["source"] + (["missing_months_1983_2017"] if missing is not None else []) + ["sha256"]
        writer.writerow(header)
        for name in aux.REQUIRED_EXTERNAL_FILES:
            row = [name] + ([missing[name]] if missing is not None else []) + [hashes[name]]
            writer.writerow(row)


def write_index_file(path, first, last, sentinel, seed, missing=()):
    rng = random.Random(seed)
    lines = ["%d %d" % (first, last)]
    for year in range(first, last + 1):
        row = ["%d" % year]
        for month in range(1, 13):
            if (year, month) in missing:
                row.append("%.2f" % sentinel)
            else:
                row.append("%.2f" % rng.gauss(0.0, 1.0))
        lines.append(" ".join(row))
    lines.append("%s" % sentinel)
    Path(path).write_text("\n".join(lines) + "\n", encoding="latin1")


def write_dummy_sources(data_dir):
    data_dir = Path(data_dir)
    for i, name in enumerate(aux.REQUIRED_EXTERNAL_FILES):
        (data_dir / name).write_bytes(("synthetic-%d-%s" % (i, name)).encode("ascii") * 5)
    return {name: sha_of(data_dir / name) for name in aux.REQUIRED_EXTERNAL_FILES}


def write_hadslp(path, months, bad=()):
    with gzip.open(str(path), "wt", encoding="ascii") as handle:
        for (y, m) in months:
            handle.write("%d %d\n" % (y, m))
            for _ in range(37):
                vals = [101000] * 72
                for j in range(10, 21):  # lon -130..-80 = 230E..280E
                    vals[j] = 102000
                if (y, m) in bad:
                    vals[0] = 500
                handle.write(" ".join(str(v) for v in vals) + "\n")


def write_hadslp_varied(path, months, seed, odd=()):
    """Random valid 37x72 integer grids (1000..1040 hPa); months in ``odd`` hold a 1300 hPa cell."""
    rng = random.Random(seed)
    with gzip.open(str(path), "wt", encoding="ascii") as handle:
        for (y, m) in months:
            handle.write("%d %d\n" % (y, m))
            for r in range(37):
                vals = [rng.randint(100000, 104000) for _ in range(72)]
                if (y, m) in odd and r == 20:
                    vals[30] = 130000
                handle.write(" ".join(str(v) for v in vals) + "\n")


def months_range(first_year, last_year):
    return [(y, m) for y in range(first_year, last_year + 1) for m in range(1, 13)]


def mam_from_monthly(monthly, years):
    """(m3 + m4 + m5) / 3 in the same summation order as aux.extract_mam_series."""
    out = []
    for y in years:
        out.append((monthly[aux.stamp(y, 3)] + monthly[aux.stamp(y, 4)] + monthly[aux.stamp(y, 5)]) / 3.0)
    return out


def write_olr_nc(path, months, masked=(), high=(), low=(), seed=None):
    """Synthetic noaa-olr.mon.mean.nc; seed=None gives the fixed box pattern, else random fields."""
    rng = np.random.RandomState(seed) if seed is not None else None
    ds = nc4.Dataset(str(path), "w", format="NETCDF3_CLASSIC")
    try:
        ds.createDimension("time", None)
        ds.createDimension("lat", 73)
        ds.createDimension("lon", 144)
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "days since 1800-01-01 00:00:00"
        tv.calendar = "standard"
        lv = ds.createVariable("lat", "f8", ("lat",))
        ov = ds.createVariable("lon", "f8", ("lon",))
        v = ds.createVariable("olr", "f4", ("time", "lat", "lon"), fill_value=-9999.0)
        v.units = "W/m^2"
        lv[:] = np.arange(90.0, -90.1, -2.5)
        ov[:] = np.arange(0.0, 357.6, 2.5)
        base = datetime.date(1800, 1, 1)
        for i, (y, m) in enumerate(months):
            tv[i] = (datetime.date(y, m, 1) - base).days
            if rng is None:
                grid = np.full((73, 144), 200.0)
                grid[:, 48:65] = 250.0  # lon 120..160
            else:
                grid = 150.0 + 100.0 * rng.rand(73, 144)  # finite, inside [0, 500]
            if (y, m) in high:
                grid[:] = 600.0
            if (y, m) in low:
                grid[20, 30] = -1.0
            if (y, m) in masked:
                v[i, :, :] = np.ma.masked_all((73, 144), dtype=np.float32)
            else:
                v[i, :, :] = grid
    finally:
        ds.close()


def rand_series(seed):
    rng = np.random.RandomState(seed)
    n = ga.NEED_LAST - ga.NEED_FIRST + 1
    return {key: rng.normal(size=n) for key in ga.ATM_KEYS}


def rand_grid(seed):
    rng = np.random.RandomState(seed)
    truth = rng.normal(size=ga.GRID_SHAPE)
    post = 0.6 * truth + 0.8 * rng.normal(size=ga.GRID_SHAPE)
    return truth, post


def cell_pred(lead, k, truth, post, series):
    feats = ga.build_windows(series)
    return ga.predict_cell(lead, k, truth[lead - 1, k], post[lead - 1, k], feats[:, lead - 1, k, :])


# ----------------------------------------------------------------------------
# Pure standard library
# ----------------------------------------------------------------------------
class TestMonthArithmetic(unittest.TestCase):
    def test_target_months_and_lag(self):
        self.assertEqual(ga.n_target_months(1), 2)
        for lead in range(2, 24):
            self.assertEqual(ga.n_target_months(lead), 3)
        self.assertEqual(ga.ocean_lag(1), 1)
        self.assertEqual(ga.ocean_lag(2), 1)
        self.assertEqual(ga.ocean_lag(7), 6)
        self.assertEqual(ga.ocean_lag(23), 22)

    def test_target_stamp_matches_aux(self):
        for year in (1984, 2000, 2017):
            for k in range(12):
                self.assertEqual(ga.target_start_stamp(year, k), aux.stamp(year, k + 1))

    def test_lead7_djf_is_mam(self):
        for year in range(1984, 2018):
            self.assertEqual(ga.last_ocean_stamp(7, year, 11), aux.stamp(year, 6))
            self.assertEqual(
                ga.window_stamps(7, year, 11),
                (aux.stamp(year, 3), aux.stamp(year, 4), aux.stamp(year, 5)),
            )

    def test_window_endpoints(self):
        lo, hi = None, None
        for lead in range(1, 24):
            for k in range(12):
                for year in range(1984, 2018):
                    w = ga.window_stamps(lead, year, k)
                    self.assertEqual((w[1], w[2]), (w[0] + 1, w[0] + 2))
                    if lo is None or w[0] < lo[0]:
                        lo = (w[0], lead, k, year)
                    if hi is None or w[2] > hi[0]:
                        hi = (w[2], lead, k, year)
        self.assertEqual(lo, (aux.stamp(1981, 12), 23, 0, 1984))
        self.assertEqual(hi, (aux.stamp(2017, 10), 1, 11, 2017))
        self.assertEqual(ga.NEED_FIRST, aux.stamp(1981, 12))
        self.assertEqual(ga.NEED_LAST, aux.stamp(2017, 10))

    def test_invalid_arguments(self):
        for bad in ((0, 0), (24, 0), (1, 12), (1, -1), (True, 0), (1.0, 0)):
            with self.assertRaises(ValueError):
                ga.last_ocean_stamp(bad[0], 2000, bad[1])
        with self.assertRaises(ValueError):
            ga.target_start_stamp(2000.0, 0)


class TestTrainCutoff(unittest.TestCase):
    @staticmethod
    def released_naive(lead, y, k, year):
        months = [12 * y + k + i for i in range(2 if lead == 1 else 3)]
        publish = months[-1] + 1
        ocean_last = 12 * year + k - max(1, lead - 1)
        return publish <= ocean_last

    def test_exhaustive(self):
        for lead in range(1, 24):
            for k in range(12):
                for year in range(2000, 2018):
                    c = ga.train_cutoff_year(lead, year, k)
                    self.assertLessEqual(c, year - 2)
                    self.assertTrue(self.released_naive(lead, c, k, year))
                    nxt = c + 1
                    self.assertTrue(nxt > year - 2 or not self.released_naive(lead, nxt, k, year))
                    # every year after the cutoff is excluded
                    for y in range(nxt, year + 1):
                        self.assertTrue(y > year - 2 or not self.released_naive(lead, y, k, year))
                    self.assertEqual(c, year - 3 if lead == 23 else year - 2)

    def test_default_k_and_k_independence(self):
        for lead in (1, 7, 22, 23):
            for k in range(12):
                self.assertEqual(ga.train_cutoff_year(lead, 2010, k), ga.train_cutoff_year(lead, 2010))

    def test_specific_leads(self):
        self.assertEqual(ga.train_cutoff_year(23, 2010, 5), 2007)
        self.assertEqual(ga.train_cutoff_year(22, 2010, 5), 2008)
        self.assertEqual(ga.train_cutoff_year(1, 2010, 5), 2008)
        self.assertEqual(ga.train_cutoff_year(7, 2010, 11), 2008)

    def test_release_boundary(self):
        # L=22: label of year Y-2 is released exactly at o_Y; L=23: one month late.
        o22 = ga.last_ocean_stamp(22, 2010, 3)
        self.assertTrue(ga.label_released(22, 2008, 3, o22))
        o23 = ga.last_ocean_stamp(23, 2010, 3)
        self.assertFalse(ga.label_released(23, 2008, 3, o23))
        self.assertTrue(ga.label_released(23, 2007, 3, o23))


class TestExperimentTable(unittest.TestCase):
    def test_literal_nine(self):
        self.assertEqual(tuple(ga.EXPERIMENTS), LITERAL_EXPERIMENTS)
        self.assertEqual(len(ga.EXP_NAMES), 9)
        self.assertEqual(ga.EXP_NAMES[ga.RAW_IDX], "B0_raw")
        self.assertEqual(ga.EXP_NAMES[ga.CAL_IDX], "B0_cal")
        for name, feats, _ in ga.EXPERIMENTS:
            if name in ("B4_joint", "B4_joint_negctrl"):
                self.assertNotIn("olr_idx_mam", feats)
        self.assertEqual(tuple(ga.EXPERIMENTS[:8]), tuple(aux.EXPERIMENTS))

    def test_atm_keys(self):
        self.assertEqual(
            ga.ATM_KEYS,
            ("soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam", "olr_idx_mam"),
        )
        for name, _ in aux.OLR_BOXES:
            self.assertIn(name, ga.ATM_KEYS)
        self.assertEqual(set(ga.SOURCE_KEYS), set(aux.REQUIRED_EXTERNAL_FILES))
        self.assertEqual(set(ga.SOURCE_KEYS.values()) <= set(ga.ATM_KEYS), True)

    def test_equals_fno_winter_aux_when_importable(self):
        try:
            import fno_winter_aux  # type: ignore
        except Exception:
            self.skipTest("fno_winter_aux is not importable here")
        self.assertEqual(tuple(ga.EXPERIMENTS), tuple(fno_winter_aux.EXPERIMENTS))
        self.assertEqual(tuple(ga.ATM_KEYS), tuple(fno_winter_aux.ATM_KEYS))
        self.assertEqual(ga.B12_PRESSURE, fno_winter_aux.EXTRA_EXPERIMENT)


class TestCliAndHeaders(unittest.TestCase):
    def test_defaults(self):
        args = ga.build_arg_parser().parse_args(["--grid", "g.npz", "--out", "o"])
        self.assertEqual(args.grid, Path("g.npz"))
        self.assertEqual(args.out, Path("o"))
        self.assertEqual(args.data_dir, Path("data/external"))
        self.assertEqual(args.audit_csv, Path("results/nino34/source_audit.csv"))

    def test_explicit_and_required(self):
        args = ga.build_arg_parser().parse_args(
            ["--grid", "a", "--out", "b", "--data-dir", "c", "--audit-csv", "d.csv"]
        )
        self.assertEqual((args.data_dir, args.audit_csv), (Path("c"), Path("d.csv")))
        for argv in ([], ["--grid", "g.npz"], ["--out", "o"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    ga.build_arg_parser().parse_args(argv)

    def test_main_dispatch(self):
        with mock.patch.object(ga, "run", return_value={"n_cells_rows": 1, "n_leads_rows": 2}) as run:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(ga.main(["--grid", "g.npz", "--out", "o"]), 0)
        run.assert_called_once_with(
            Path("g.npz"), Path("o"), Path("data/external"), Path("results/nino34/source_audit.csv")
        )
        self.assertIn("GRID_AUX_OK", buf.getvalue())

    def test_headers_verbatim(self):
        self.assertEqual(
            ",".join(ga.CELLS_HEADER), "lead,month,experiment,n,rmse,r,mae,bias,delta_raw,delta_cal"
        )
        self.assertEqual(
            ",".join(ga.LEADS_HEADER),
            "lead,experiment,cells,n_mean,rmse,delta_raw,raw_lo,raw_hi,delta_cal,cal_lo,cal_hi",
        )
        self.assertEqual(ga.OVERALL_LABEL, "2-23")
        self.assertEqual(ga.SCHEMA_VERSION, "grid_aux_v1")


class TestWindowMissingExhaustive(unittest.TestCase):
    def setUp(self):
        self.bad_ym = set((2009, m) for m in range(6, 12))
        self.bad_stamps = set(aux.stamp(y, m) for y, m in self.bad_ym)

    def test_all_cells_match_naive_loop(self):
        n_hit = 0
        for lead in range(1, 24):
            for k in range(12):
                for year in range(1984, 2018):
                    naive = bool(set(naive_window_months(lead, year, k)) & self.bad_ym)
                    got = ga.window_has_missing(lead, year, k, self.bad_stamps)
                    self.assertEqual(naive, got, (lead, k, year))
                    n_hit += int(naive)
        self.assertGreater(n_hit, 0)

    def test_examples(self):
        # L=1, September start: window May-Jul 2009 touches June/July.
        self.assertEqual(naive_window_months(1, 2009, 8), [(2009, 7), (2009, 6), (2009, 5)])
        self.assertTrue(ga.window_has_missing(1, 2009, 8, self.bad_stamps))
        self.assertFalse(ga.window_has_missing(1, 2008, 8, self.bad_stamps))
        self.assertFalse(ga.window_has_missing(1, 2010, 8, self.bad_stamps))
        # L=7 DJF uses MAM, which is complete in 2009.
        self.assertFalse(ga.window_has_missing(7, 2009, 11, self.bad_stamps))

    def test_at_most_one_year_per_cell(self):
        for lead in range(1, 24):
            for k in range(12):
                hits = [y for y in range(1984, 2018) if ga.window_has_missing(lead, y, k, self.bad_stamps)]
                self.assertLessEqual(len(hits), 1)


class TestFormatting(unittest.TestCase):
    def test_no_negative_zero(self):
        self.assertEqual(ga._f(0.0), "0.00000000")
        self.assertEqual(ga._f(-0.0), "0.00000000")
        self.assertEqual(ga._f(-1e-10), "0.00000000")
        self.assertEqual(ga._f(1e-10), "0.00000000")
        self.assertEqual(ga._f(-4e-9), "0.00000000")  # |x| < 5e-9 rounds to zero
        self.assertEqual(ga._f(-6e-9), "-0.00000001")
        self.assertEqual(ga._f(6e-9), "0.00000001")
        self.assertEqual(ga._f(-1.5), "-1.50000000")
        self.assertEqual(ga._f(2), "2.00000000")
        with self.assertRaises(ValueError):
            ga._f(float("nan"))


class TestAuditAndSha(unittest.TestCase):
    @staticmethod
    def fake_monthly():
        monthly = {}
        for key in ga.ATM_KEYS:
            monthly[key] = dict((st, 1.0) for st in range(ga.LOAD_FIRST, ga.LOAD_LAST + 1))
        for m in range(6, 12):
            monthly["olr_idx_mam"][aux.stamp(2009, m)] = None
        return monthly

    def test_count_missing(self):
        monthly = {aux.stamp(1983, 1) + i: 1.0 for i in range(10)}
        # 10 present, rest of 1983-01..2017-12 (420 months) outside calendar
        self.assertEqual(ga.count_missing_months(monthly), 420 - 10)
        monthly[aux.stamp(1983, 2)] = None
        self.assertEqual(ga.count_missing_months(monthly), 420 - 10 + 1)
        self.assertEqual(ga.missing_month_labels({aux.stamp(2009, 6): None, aux.stamp(2009, 7): 1.0},
                                                 aux.stamp(2009, 5), aux.stamp(2009, 8)),
                         ["2009-05", "2009-06", "2009-08"])

    def test_audit_cross_check(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hashes = dict((n, "a" * 64) for n in aux.REQUIRED_EXTERNAL_FILES)
            good = dict((n, 0) for n in aux.REQUIRED_EXTERNAL_FILES)
            good["olr.data"] = 6
            write_audit(root / "good.csv", hashes, good)
            counts, checked = ga.check_audit_missing(self.fake_monthly(), root / "good.csv")
            self.assertTrue(checked)
            self.assertEqual(counts["olr.data"], 6)
            self.assertEqual(counts["soi.long.data"], 0)
            bad = dict(good)
            bad["olr.data"] = 5
            write_audit(root / "bad.csv", hashes, bad)
            with self.assertRaises(ValueError):
                ga.check_audit_missing(self.fake_monthly(), root / "bad.csv")
            write_audit(root / "nocol.csv", hashes, None)  # column absent -> reported, not silent
            counts, checked = ga.check_audit_missing(self.fake_monthly(), root / "nocol.csv")
            self.assertFalse(checked)
            self.assertEqual(counts["olr.data"], 6)
            # months beyond the calendar count as missing
            short = self.fake_monthly()
            del short["soi_mam"][aux.stamp(2017, 12)]
            with self.assertRaises(ValueError):
                ga.check_audit_missing(short, root / "good.csv")
            short_ok = dict(good)
            short_ok["soi.long.data"] = 1
            write_audit(root / "short.csv", hashes, short_ok)
            counts, checked = ga.check_audit_missing(short, root / "short.csv")
            self.assertTrue(checked)
            self.assertEqual(counts["soi.long.data"], 1)

    def test_sha_verification_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "data"
            data.mkdir()
            hashes = write_dummy_sources(data)
            write_audit(root / "audit.csv", hashes, None)
            self.assertEqual(aux.verify_external_sha256(data, root / "audit.csv"), hashes)
            target = data / "olr.data"
            raw = bytearray(target.read_bytes())
            raw[0] ^= 0x01
            target.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                aux.verify_external_sha256(data, root / "audit.csv")
            # load_sources verifies before parsing anything
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                ga.load_sources(data, root / "audit.csv")


# ----------------------------------------------------------------------------
# numpy tests
# ----------------------------------------------------------------------------
@unittest.skipUnless(HAS_NP, "numpy is required")
class TestWindows(unittest.TestCase):
    def test_build_windows_matches_stdlib(self):
        arr = np.arange(ga.NEED_FIRST, ga.NEED_LAST + 1, dtype=np.float64)
        feats = ga.build_windows(dict((key, arr) for key in ga.ATM_KEYS))
        self.assertEqual(feats.shape, (6, 23, 12, 34))
        o = ga.last_ocean_stamp_array()
        for lead in range(1, 24):
            for k in range(12):
                for year in range(1984, 2018):
                    w = ga.window_stamps(lead, year, k)
                    self.assertEqual(int(o[lead - 1, k, year - 1984]), ga.last_ocean_stamp(lead, year, k))
                    self.assertEqual(feats[0, lead - 1, k, year - 1984], (w[0] + w[1] + w[2]) / 3.0)

    def test_nan_windows_match_naive(self):
        series = rand_series(1)
        for m in range(6, 12):
            series["olr_idx_mam"][aux.stamp(2009, m) - ga.NEED_FIRST] = np.nan
        feats = ga.build_windows(series)
        bad = set(aux.stamp(2009, m) for m in range(6, 12))
        n_nan = 0
        for lead in range(1, 24):
            for k in range(12):
                for year in range(1984, 2018):
                    want = ga.window_has_missing(lead, year, k, bad)
                    idx = (5, lead - 1, k, year - 1984)
                    self.assertEqual(bool(np.isnan(feats[idx])), want)
                    self.assertTrue(np.all(np.isfinite(feats[:5, lead - 1, k, year - 1984])))
                    n_nan += int(want)
        self.assertGreater(n_nan, 0)

    def test_coverage_errors(self):
        with self.assertRaises(ValueError):
            ga.monthly_to_array({aux.stamp(2000, 1): 1.0}, aux.stamp(2000, 1), aux.stamp(2000, 2))
        arr = ga.monthly_to_array(
            {aux.stamp(2000, 1): 1.5, aux.stamp(2000, 2): None, aux.stamp(2000, 3): float("nan")},
            aux.stamp(2000, 1),
            aux.stamp(2000, 3),
        )
        self.assertEqual(arr[0], 1.5)
        self.assertTrue(np.isnan(arr[1]) and np.isnan(arr[2]))
        short = dict((key, np.zeros(10)) for key in ga.ATM_KEYS)
        with self.assertRaises(ValueError):
            ga.build_windows(short)


@unittest.skipUnless(HAS_NP, "numpy is required")
class TestCellModelling(unittest.TestCase):
    def test_winter_cell_matches_phase1(self):
        series = rand_series(2)
        truth, post = rand_grid(3)
        feats = ga.build_windows(series)
        mam = {}
        for j, key in enumerate(ga.ATM_KEYS):
            monthly = dict((ga.NEED_FIRST + i, float(v)) for i, v in enumerate(series[key]))
            mam[key] = aux.extract_mam_series(monthly, aux.FULL_YEARS, key)
            np.testing.assert_allclose(feats[j, 6, 11, :], mam[key], rtol=0, atol=1e-12)
        pred, n_train, ok = ga.predict_cell(7, 11, truth[6, 11], post[6, 11], feats[:, 6, 11, :])
        self.assertTrue(np.all(ok))
        self.assertEqual(list(n_train), [y - 1985 for y in ga.EVAL_YEARS])
        pool = {"ocean": post[6, 11]}
        pool.update(mam)
        for xi, (name, names, mode) in enumerate(ga.EXPERIMENTS):
            mat = None if mode == "raw" else np.column_stack([np.asarray(pool[f], dtype=np.float64) for f in names])
            ref = aux.run_expanding_experiment(
                years=aux.FULL_YEARS,
                truth=truth[6, 11],
                ocean_pred=post[6, 11],
                feature_matrix=mat,
                mode=mode,
                eval_years=aux.EVAL_YEARS,
            )
            np.testing.assert_allclose(pred[xi], ref, rtol=0, atol=1e-10, err_msg=name)

    def test_no_future_information(self):
        truth, post = rand_grid(4)
        series = rand_series(5)
        for lead, k, year in ((7, 11, 2010), (23, 0, 2005), (1, 11, 2017), (12, 5, 2003), (2, 8, 2000)):
            e = year - 2000
            base_feats = ga.build_windows(series)
            base = ga.predict_cell(lead, k, truth[lead - 1, k], post[lead - 1, k], base_feats[:, lead - 1, k, :])[0]
            o = ga.last_ocean_stamp(lead, year, k)
            series2 = dict((key, arr.copy()) for key, arr in series.items())
            for arr in series2.values():
                arr[o - ga.NEED_FIRST:] = 1e6  # months >= o
            truth2, post2 = truth.copy(), post.copy()
            truth2[lead - 1, k, year - 1984:] = 1e6
            post2[lead - 1, k, year - 1984 + 1:] = 1e6
            feats2 = ga.build_windows(series2)
            np.testing.assert_array_equal(
                feats2[:, lead - 1, k, :year - 1984 + 1], base_feats[:, lead - 1, k, :year - 1984 + 1]
            )
            new = ga.predict_cell(lead, k, truth2[lead - 1, k], post2[lead - 1, k], feats2[:, lead - 1, k, :])[0]
            np.testing.assert_array_equal(new[:, e], base[:, e], err_msg=str((lead, k, year)))

    def test_label_gap_is_respected(self):
        truth, post = rand_grid(6)
        series = rand_series(7)
        k, year = 3, 2010
        e, yi = year - 2000, year - 1984
        for lead, should_change in ((22, True), (23, False)):
            base = cell_pred(lead, k, truth, post, series)[0]
            truth2 = truth.copy()
            truth2[lead - 1, k, yi - 2] += 5.0  # label of Y-2
            new = cell_pred(lead, k, truth2, post, series)[0]
            changed = not np.array_equal(new[ga.CAL_IDX, e], base[ga.CAL_IDX, e])
            self.assertEqual(changed, should_change, lead)
            truth3 = truth.copy()
            truth3[lead - 1, k, yi - 1] += 5.0  # label of Y-1 is never used
            same = cell_pred(lead, k, truth3, post, series)[0]
            self.assertEqual(same[ga.CAL_IDX, e], base[ga.CAL_IDX, e])

    def test_negative_control_only_touches_training_aux_columns(self):
        truth, post = rand_grid(8)
        series = rand_series(9)
        feats = ga.build_windows(series)
        li, k, year = 6, 11, 2010
        e, yi = year - 2000, year - 1984
        names = dict((n, f) for n, f, _ in ga.EXPERIMENTS)["B4_joint_negctrl"]

        def manual(feats_cell, skip=()):
            pool = {"ocean": post[li, k]}
            for j, key in enumerate(ga.ATM_KEYS):
                pool[key] = feats_cell[j]
            x_all = np.column_stack([pool[f] for f in names])
            train = [i for i in range(0, yi - 1) if i not in skip]  # 1984..Y-2
            x_train = x_all[train].copy()
            x_train[:, 1:] = np.roll(x_train[:, 1:], shift=1, axis=0)
            plain = aux.fit_predict_ridge(x_all[train], truth[li, k][train], x_all[yi])[0]
            return aux.fit_predict_ridge(x_train, truth[li, k][train], x_all[yi])[0], plain, x_train, x_all[train]

        pred = ga.predict_cell(7, k, truth[li, k], post[li, k], feats[:, li, k, :])[0]
        want, plain, x_train, x_plain = manual(feats[:, li, k, :])
        self.assertEqual(pred[7, e], want)
        self.assertEqual(pred[6, e], plain)
        self.assertNotAlmostEqual(pred[7, e], pred[6, e], places=6)
        np.testing.assert_array_equal(x_train[:, 0], x_plain[:, 0])  # ocean column untouched
        np.testing.assert_array_equal(x_train[1:, 1:], x_plain[:-1, 1:])  # aux shifted by one year
        # with a gap the common-sample sequence shifts by one position
        gap = feats.copy()
        gap[0, li, k, 5] = np.nan  # SOI window of 1989
        pred_gap = ga.predict_cell(7, k, truth[li, k], post[li, k], gap[:, li, k, :])[0]
        want_gap = manual(gap[:, li, k, :], skip=(5,))[0]
        self.assertEqual(pred_gap[7, e], want_gap)

    def test_common_sample_for_all_experiments(self):
        truth, post = rand_grid(10)
        series = rand_series(11)
        feats = ga.build_windows(series)
        li, k = 6, 11
        f = feats[:, li, k, :].copy()
        f[5, 5] = np.nan  # olr_idx window of 1989: training year
        f[5, 21] = np.nan  # olr_idx window of 2005: test year
        pred, n_train, ok = ga.predict_cell(7, k, truth[li, k], post[li, k], f)
        self.assertFalse(ok[5])
        self.assertTrue(np.all(np.isnan(pred[:, 5])))
        self.assertEqual(int(n_train[5]), 0)
        self.assertEqual(int(n_train[0]), 14)  # 1984..1998 without 1989
        for e in range(ga.N_EXP):
            m = ga.cell_metrics(truth[li, k, 16:], pred[e], ok)
            self.assertEqual(m["n"], 17)
        # B0_cal ignores olr_idx but still trains on the common sample only
        train = [i for i in range(0, 15) if i != 5]
        want = aux.fit_predict_ridge(post[li, k][train][:, None], truth[li, k][train], np.asarray([post[li, k, 16]]))[0]
        self.assertEqual(pred[ga.CAL_IDX, 0], want)
        full = aux.fit_predict_ridge(post[li, k][:15][:, None], truth[li, k][:15], np.asarray([post[li, k, 16]]))[0]
        self.assertNotEqual(want, full)

    def test_insufficient_training_raises(self):
        truth, post = rand_grid(12)
        feats = ga.build_windows(rand_series(13))
        f = feats[:, 6, 11, :].copy()
        f[:, 1:16] = np.nan  # leaves only 1984 before the first test year's cutoff
        with self.assertRaises(ValueError):
            ga.predict_cell(7, 11, truth[6, 11], post[6, 11], f)

    def test_lead1_and_lead23_cells(self):
        truth, post = rand_grid(14)
        series = rand_series(15)
        pred1, n1, ok1 = cell_pred(1, 11, truth, post, series)
        self.assertEqual(list(n1), [y - 1985 for y in ga.EVAL_YEARS])  # cutoff Y-2
        self.assertTrue(np.all(ok1) and np.all(np.isfinite(pred1)))
        pred23, n23, ok23 = cell_pred(23, 0, truth, post, series)
        self.assertEqual(list(n23), [y - 1986 for y in ga.EVAL_YEARS])  # cutoff Y-3
        self.assertTrue(np.all(ok23) and np.all(np.isfinite(pred23)))
        self.assertEqual(ga.n_target_months(1), 2)
        w = ga.window_stamps(1, 2017, 11)
        self.assertEqual(w, (aux.stamp(2017, 8), aux.stamp(2017, 9), aux.stamp(2017, 10)))
        w = ga.window_stamps(23, 1984, 0)
        self.assertEqual(w[0], aux.stamp(1981, 12))

    def test_metrics_definition(self):
        rng = np.random.RandomState(16)
        truth_e = rng.normal(size=18)
        pred_e = truth_e + rng.normal(size=18)
        avail = np.ones(18, dtype=bool)
        avail[3] = False
        m = ga.cell_metrics(truth_e, pred_e, avail)
        t, p = truth_e[avail], pred_e[avail]
        self.assertEqual(m["n"], 17)
        self.assertAlmostEqual(m["rmse"], math.sqrt(np.mean((p - t) ** 2)), places=12)
        self.assertAlmostEqual(m["mae"], float(np.mean(np.abs(p - t))), places=12)
        self.assertAlmostEqual(m["bias"], float(np.mean(p - t)), places=12)
        self.assertAlmostEqual(m["r"], float(np.corrcoef(t, p)[0, 1]), places=12)
        with self.assertRaises(ValueError):
            ga.cell_metrics(truth_e, pred_e, np.zeros(18, dtype=bool))
        with self.assertRaises(ValueError):  # zero variance is not swallowed
            ga.cell_metrics(truth_e, np.zeros(18), avail)


@unittest.skipUnless(HAS_NP, "numpy is required")
class TestBootstrap(unittest.TestCase):
    def test_indices_structure_and_determinism(self):
        idx = ga.block_bootstrap_indices(200, aux.DEFAULT_BOOTSTRAP_SEED)
        self.assertEqual(idx.shape, (200, 18))
        self.assertTrue(idx.min() >= 0 and idx.max() <= 17)
        for b in range(6):
            np.testing.assert_array_equal(idx[:, 3 * b + 1], (idx[:, 3 * b] + 1) % 18)
            np.testing.assert_array_equal(idx[:, 3 * b + 2], (idx[:, 3 * b] + 2) % 18)
        np.testing.assert_array_equal(idx, ga.block_bootstrap_indices(200, aux.DEFAULT_BOOTSTRAP_SEED))
        self.assertFalse(np.array_equal(idx, ga.block_bootstrap_indices(200, aux.DEFAULT_BOOTSTRAP_SEED + 1)))
        rng = np.random.RandomState([aux.DEFAULT_BOOTSTRAP_SEED, 3])
        starts = rng.randint(0, 18, size=(200, 6))
        np.testing.assert_array_equal(idx[:, 0::3], starts)
        with self.assertRaises(ValueError):
            ga.block_bootstrap_indices(0, 1)

    def test_counts(self):
        idx = ga.block_bootstrap_indices(30, 5)
        counts = ga.counts_from_indices(idx)
        self.assertEqual(counts.shape, (30, 18))
        np.testing.assert_array_equal(counts.sum(axis=1), np.full(30, 18.0))
        for d in range(30):
            for j in range(18):
                self.assertEqual(counts[d, j], float(np.sum(idx[d] == j)))

    def test_matches_naive_with_missing_years(self):
        rng = np.random.RandomState(0)
        truth_eval = rng.normal(size=(23, 12, 18))
        noise = rng.normal(size=(23, 12, 9, 18)) * (0.5 + 0.1 * np.arange(9))[None, None, :, None]
        avail = rng.rand(23, 12, 18) > 0.12
        pred = np.where(avail[:, :, None, :], truth_eval[:, :, None, :] + noise, np.nan)
        sq = ga.squared_errors(pred, truth_eval, avail)
        self.assertTrue(np.all(sq[~np.broadcast_to(avail[:, :, None, :], sq.shape)] == 0.0))
        n_boot = 25
        idx = ga.block_bootstrap_indices(n_boot, 99)
        ci = ga.bootstrap_group_cis(sq, avail, ga.counts_from_indices(idx), chunk=7)
        self.assertEqual(ci.shape, (24, 9, 2, 2))
        groups = np.empty((n_boot, 24, 9))
        for d in range(n_boot):
            sel = idx[d]
            num = sq[..., sel].sum(axis=-1)
            den = avail[..., sel].sum(axis=-1)
            rm = np.sqrt(num / den[:, :, None])
            groups[d, :23] = rm.mean(axis=1)
            groups[d, 23] = rm[1:].reshape(-1, 9).mean(axis=0)
        for r, ref in enumerate((ga.RAW_IDX, ga.CAL_IDX)):
            diff = groups - groups[:, :, ref:ref + 1]
            lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
            np.testing.assert_allclose(ci[:, :, r, 0], lo, rtol=0, atol=1e-12)
            np.testing.assert_allclose(ci[:, :, r, 1], hi, rtol=0, atol=1e-12)
            self.assertTrue(np.all(ci[:, ref, r, :] == 0.0))
        # chunking does not change the result
        ci_all = ga.bootstrap_group_cis(sq, avail, ga.counts_from_indices(idx), chunk=1000)
        np.testing.assert_allclose(ci, ci_all, rtol=0, atol=1e-14)

    def test_zero_denominator_raises(self):
        sq = np.zeros((23, 12, 9, 18))
        avail = np.ones((23, 12, 18), dtype=bool)
        avail[0, 0, 1:] = False
        counts = np.zeros((2, 18))
        counts[0, 1] = 18.0
        counts[1, 0] = 18.0
        with self.assertRaises(ValueError):
            ga.bootstrap_group_cis(sq, avail, counts)

    def test_squared_errors_rejects_nonfinite_available(self):
        pred = np.zeros((23, 12, 9, 18))
        pred[0, 0, 0, 0] = np.nan
        avail = np.ones((23, 12, 18), dtype=bool)
        with self.assertRaises(ValueError):
            ga.squared_errors(pred, np.zeros((23, 12, 18)), avail)


@unittest.skipUnless(HAS_NP, "numpy is required")
class TestGridAndReaders(unittest.TestCase):
    def test_load_grid_validation(self):
        truth, post = rand_grid(20)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def save(name, **arrays):
                np.savez(str(root / name), **arrays)
                return root / (name if name.endswith(".npz") else name + ".npz")

            t, p = ga.load_grid(save("ok", truth=truth, post=post, extra=np.zeros(2)))
            np.testing.assert_array_equal(t, truth)
            np.testing.assert_array_equal(p, post)
            with self.assertRaises(ValueError):
                ga.load_grid(save("nokey", truth=truth))
            with self.assertRaises(ValueError):
                ga.load_grid(save("shape", truth=truth[:22], post=post[:22]))
            bad = post.copy()
            bad[0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                ga.load_grid(save("nan", truth=truth, post=bad))
            with self.assertRaises(ValueError):
                ga.load_grid(save("const", truth=np.ones_like(truth), post=post))
            with self.assertRaises(ValueError):
                ga.load_grid(save("f32", truth=truth.astype(np.float32), post=post))

    def test_hadslp_reader(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "h.gz"
            months = [(2000, 1), (2000, 2), (2000, 3), (2000, 4)]
            write_hadslp(path, months, bad={(2000, 3)})
            got = ga.load_hadslp2r_monthly(path, aux.stamp(2000, 1), aux.stamp(2000, 4))
            self.assertEqual(sorted(got), [aux.stamp(*ym) for ym in months])
            self.assertAlmostEqual(got[aux.stamp(2000, 1)], 10.0, places=9)
            self.assertIsNone(got[aux.stamp(2000, 3)])
            part = ga.load_hadslp2r_monthly(path, aux.stamp(2000, 2), aux.stamp(2000, 3))
            self.assertEqual(sorted(part), [aux.stamp(2000, 2), aux.stamp(2000, 3)])
            wide = ga.load_hadslp2r_monthly(path, aux.stamp(1999, 12), aux.stamp(2000, 2))
            self.assertEqual(sorted(wide), [aux.stamp(2000, 1), aux.stamp(2000, 2)])
            self.assertEqual(ga.count_missing_months(got, aux.stamp(1999, 12), aux.stamp(2000, 5)), 3)
            gap = Path(d) / "gap.gz"
            write_hadslp(gap, [(2000, 1), (2000, 3)])
            with self.assertRaises(ValueError):
                ga.load_hadslp2r_monthly(gap, aux.stamp(2000, 1), aux.stamp(2000, 3))
            trunc = Path(d) / "trunc.gz"
            with gzip.open(str(path), "rt", encoding="ascii") as src:
                lines = src.read().splitlines()
            with gzip.open(str(trunc), "wt", encoding="ascii") as dst:
                dst.write("\n".join(lines[:-3]) + "\n")
            with self.assertRaises(ValueError):
                ga.load_hadslp2r_monthly(trunc, aux.stamp(2000, 1), aux.stamp(2000, 4))

    def test_yearly_serialization(self):
        truth_eval = np.zeros((23, 12, 18))
        pred = np.full((23, 12, 9, 18), np.nan)
        avail = np.zeros((23, 12, 18), dtype=bool)
        n_train = np.zeros((23, 12, 18), dtype=np.int64)
        data = ga.serialize_yearly_arrays(truth_eval, pred, avail, n_train)
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            self.assertEqual(
                sorted(z.files), ["avail", "eval_years", "experiments", "n_train", "pred", "truth"]
            )
            self.assertEqual(z["pred"].shape, (23, 12, 9, 18))
            self.assertEqual(list(z["experiments"]), list(ga.EXP_NAMES))
            self.assertEqual(list(z["eval_years"]), list(range(2000, 2018)))
            self.assertEqual(z["avail"].dtype, np.bool_)


@unittest.skipUnless(HAS_NC, "numpy and netCDF4 are required")
class TestOlrNetcdfReader(unittest.TestCase):
    def test_boxes_and_invalid_months(self):
        months = [(2000, 1), (2000, 2), (2000, 3), (2000, 4), (2000, 5)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "olr.nc"
            write_olr_nc(path, months, masked={(2000, 2)}, high={(2000, 4)})
            got = ga.load_noaa_olr_monthly(path, aux.stamp(2000, 1), aux.stamp(2000, 4))
            self.assertEqual(sorted(got), ["olr_c_mam", "olr_e_mam", "olr_w_mam"])
            for name in got:
                self.assertEqual(sorted(got[name]), [aux.stamp(2000, m) for m in (1, 2, 3, 4)])
                self.assertIsNone(got[name][aux.stamp(2000, 2)])
                self.assertIsNone(got[name][aux.stamp(2000, 4)])
            st = aux.stamp(2000, 1)
            self.assertAlmostEqual(got["olr_w_mam"][st], 250.0, places=6)
            self.assertAlmostEqual(got["olr_e_mam"][st], 200.0, places=6)
            self.assertTrue(200.0 < got["olr_c_mam"][st] < 250.0)
            self.assertAlmostEqual(got["olr_w_mam"][aux.stamp(2000, 3)], 250.0, places=6)
            full = ga.load_noaa_olr_monthly(path, aux.stamp(1999, 12), aux.stamp(2000, 12))
            self.assertEqual(sorted(full["olr_w_mam"]), [aux.stamp(2000, m) for m in range(1, 6)])
            gap = Path(d) / "gap.nc"
            write_olr_nc(gap, [(2000, 1), (2000, 3)])
            with self.assertRaises(ValueError):
                ga.load_noaa_olr_monthly(gap, aux.stamp(2000, 1), aux.stamp(2000, 3))


@unittest.skipUnless(HAS_NP, "numpy is required")
class TestHadslpParityWithPhase1(unittest.TestCase):
    """grid_aux monthly reader vs the phase-1 MAM reader: thresholds/weights/units must not drift."""

    def test_mam_matches_phase1_reader(self):
        years = [1999, 2000, 2001]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hadslp2r.asc.gz"
            write_hadslp_varied(path, months_range(1999, 2001), seed=5)
            monthly = ga.load_hadslp2r_monthly(path, aux.stamp(1999, 1), aux.stamp(2001, 12))
            self.assertEqual(len(monthly), 36)
            self.assertTrue(all(v is not None for v in monthly.values()))
            got = mam_from_monthly(monthly, years)
            ref = aux.load_hadslp2r_mam(path, years)
            self.assertGreater(float(np.ptp(np.asarray(ref))), 0.0)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)

    def test_invalid_month_is_none_here_but_aborts_phase1(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hadslp2r.asc.gz"
            write_hadslp_varied(path, months_range(1999, 2001), seed=5, odd={(2001, 4)})
            monthly = ga.load_hadslp2r_monthly(path, aux.stamp(1999, 1), aux.stamp(2001, 12))
            self.assertIsNone(monthly[aux.stamp(2001, 4)])
            self.assertEqual(sum(1 for v in monthly.values() if v is None), 1)
            years = [1999, 2000]
            np.testing.assert_allclose(
                mam_from_monthly(monthly, years), aux.load_hadslp2r_mam(path, years), rtol=0, atol=1e-12
            )
            with self.assertRaises(ValueError):  # intentional difference: phase 1 aborts
                aux.load_hadslp2r_mam(path, [2001])


@unittest.skipUnless(HAS_NC, "numpy and netCDF4 are required")
class TestOlrParityWithPhase1(unittest.TestCase):
    def test_mam_matches_phase1_reader(self):
        years = [1999, 2000, 2001]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "noaa-olr.mon.mean.nc"
            write_olr_nc(path, months_range(1999, 2001), seed=3)
            boxes = ga.load_noaa_olr_monthly(path, aux.stamp(1999, 1), aux.stamp(2001, 12))
            ref = aux.load_noaa_olr_mam(path, years)
            self.assertEqual(sorted(ref), sorted(boxes))
            for name, _ in aux.OLR_BOXES:
                self.assertEqual(len(boxes[name]), 36)
                self.assertTrue(all(v is not None for v in boxes[name].values()))
                np.testing.assert_allclose(
                    mam_from_monthly(boxes[name], years), ref[name], rtol=0, atol=1e-12, err_msg=name
                )

    def test_invalid_months_are_none_here_but_abort_phase1(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "noaa-olr.mon.mean.nc"
            write_olr_nc(path, months_range(1999, 2001), masked={(2001, 5)}, low={(2001, 4)}, seed=3)
            boxes = ga.load_noaa_olr_monthly(path, aux.stamp(1999, 1), aux.stamp(2001, 12))
            years = [1999, 2000]
            ref = aux.load_noaa_olr_mam(path, years)
            for name, _ in aux.OLR_BOXES:
                self.assertIsNone(boxes[name][aux.stamp(2001, 4)])  # -1 W/m^2: out of range
                self.assertIsNone(boxes[name][aux.stamp(2001, 5)])  # masked
                self.assertEqual(sum(1 for v in boxes[name].values() if v is None), 2)
                np.testing.assert_allclose(
                    mam_from_monthly(boxes[name], years), ref[name], rtol=0, atol=1e-12, err_msg=name
                )
            with self.assertRaises(ValueError):  # intentional difference: phase 1 aborts
                aux.load_noaa_olr_mam(path, [2001])


# ----------------------------------------------------------------------------
# End-to-end (patched heavy readers, real SHA / audit / parsers)
# ----------------------------------------------------------------------------
@unittest.skipUnless(HAS_NP, "numpy is required")
class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        data = root / "data"
        data.mkdir()
        write_index_file(data / "soi.long.data", 1950, 2020, -99.99, 1)
        write_index_file(
            data / "olr.data", 1974, 2020, -999.9, 2, missing=set((2009, m) for m in range(6, 12))
        )
        (data / "hadslp2r.asc.gz").write_bytes(b"synthetic-slp")
        (data / "noaa-olr.mon.mean.nc").write_bytes(b"synthetic-nc")
        hashes = dict((n, sha_of(data / n)) for n in aux.REQUIRED_EXTERNAL_FILES)
        missing = {"hadslp2r.asc.gz": 0, "soi.long.data": 0, "noaa-olr.mon.mean.nc": 0, "olr.data": 6}
        cls.audit = root / "audit.csv"
        write_audit(cls.audit, hashes, missing)
        cls.data = data
        cls.truth, cls.post = rand_grid(30)
        cls.grid = root / "grid.npz"
        np.savez(str(cls.grid), truth=cls.truth, post=cls.post, extra=np.zeros(3))

        rng = np.random.RandomState(31)
        n = ga.LOAD_LAST - ga.LOAD_FIRST + 1
        slp_vals = rng.normal(size=n)
        box_vals = dict((name, rng.normal(size=n)) for name, _ in aux.OLR_BOXES)

        def fake_slp(path, first=ga.LOAD_FIRST, last=ga.LOAD_LAST):
            return dict((st, float(slp_vals[st - ga.LOAD_FIRST])) for st in range(first, last + 1))

        def fake_olr(path, first=ga.LOAD_FIRST, last=ga.LOAD_LAST):
            return dict(
                (name, dict((st, float(vals[st - ga.LOAD_FIRST])) for st in range(first, last + 1)))
                for name, vals in box_vals.items()
            )

        cls.out = root / "out"
        with mock.patch.object(ga, "load_hadslp2r_monthly", fake_slp):
            with mock.patch.object(ga, "load_noaa_olr_monthly", fake_olr):
                cls.result = ga.run(cls.grid, cls.out, data, cls.audit, n_boot=40, seed=7, chunk=16)
        cls.patches = (fake_slp, fake_olr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def read_csv(self, name):
        with (self.out / name).open("r", encoding="utf-8", newline="") as handle:
            return list(csv.reader(handle))

    def test_files_and_tables(self):
        self.assertEqual(
            sorted(p.name for p in self.out.iterdir()),
            ["cells.csv", "leads.csv", "run_meta.json", "yearly_arrays.npz"],
        )
        cells = self.read_csv("cells.csv")
        self.assertEqual(cells[0], list(ga.CELLS_HEADER))
        self.assertEqual(len(cells), 1 + 23 * 12 * 9)
        order = [(int(r[0]), int(r[1]), r[2]) for r in cells[1:]]
        want = [(L, M, n) for L in range(1, 24) for M in range(1, 13) for n in ga.EXP_NAMES]
        self.assertEqual(order, want)
        for r in cells[1:]:
            if r[2] == "B0_raw":
                self.assertEqual(r[8], "0.00000000")
            if r[2] == "B0_cal":
                self.assertEqual(r[9], "0.00000000")
            for v in r[4:]:
                self.assertRegex(v, r"^-?\d+\.\d{8}$")
        leads = self.read_csv("leads.csv")
        self.assertEqual(leads[0], list(ga.LEADS_HEADER))
        self.assertEqual(len(leads), 1 + 24 * 9)
        self.assertEqual([r[0] for r in leads[1:10]], ["1"] * 9)
        self.assertEqual([r[0] for r in leads[-9:]], ["2-23"] * 9)
        self.assertEqual([r[1] for r in leads[-9:]], list(ga.EXP_NAMES))
        for r in leads[1:]:
            if r[1] == "B0_raw":
                self.assertEqual(r[5:8], ["0.00000000"] * 3)
            if r[1] == "B0_cal":
                self.assertEqual(r[8:11], ["0.00000000"] * 3)
            self.assertLessEqual(float(r[6]), float(r[7]))
            self.assertLessEqual(float(r[9]), float(r[10]))
        self.assertEqual(leads[-1][2], "264")
        self.assertEqual(leads[1][2], "12")

    def test_common_sample_counts_and_missing_calendar(self):
        cells = self.read_csv("cells.csv")
        by_cell = {}
        for r in cells[1:]:
            by_cell.setdefault((int(r[0]), int(r[1])), set()).add(int(r[3]))
        for key, ns in by_cell.items():
            self.assertEqual(len(ns), 1, key)  # same n for all nine experiments
        self.assertEqual(by_cell[(1, 9)], {17})  # 2009 window touches the olr.data gap
        self.assertEqual(by_cell[(7, 12)], {18})
        with np.load(str(self.out / "yearly_arrays.npz"), allow_pickle=False) as z:
            pred, avail, n_train = z["pred"], z["avail"], z["n_train"]
            truth_eval, years = z["truth"], z["eval_years"]
            self.assertEqual(list(z["experiments"]), list(ga.EXP_NAMES))
        self.assertEqual(pred.shape, (23, 12, 9, 18))
        self.assertEqual(avail.shape, (23, 12, 18))
        self.assertEqual(n_train.shape, (23, 12, 18))
        self.assertEqual(list(years), list(range(2000, 2018)))
        np.testing.assert_array_equal(truth_eval, self.truth[:, :, 16:])
        self.assertFalse(avail[0, 8, 9])
        self.assertTrue(np.all(np.isnan(pred[0, 8, :, 9])))
        self.assertEqual(int(n_train[0, 8, 9]), 0)
        self.assertTrue(avail[6, 11, 9])
        bad = set(aux.stamp(2009, m) for m in range(6, 12))
        n_dropped = 0
        for L in range(1, 24):
            for k in range(12):
                for yi, year in enumerate(range(2000, 2018)):
                    want = not ga.window_has_missing(L, year, k, bad)
                    self.assertEqual(bool(avail[L - 1, k, yi]), want)
                    n_dropped += int(not want)
        meta = json.loads((self.out / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["dropped_cell_years"], n_dropped)
        self.assertEqual(meta["total_cell_years"], 23 * 12 * 18)
        self.assertEqual((meta["n_min"], meta["n_max"]), (17, 18))
        # raw mode is the frozen ocean forecast
        m = avail
        np.testing.assert_array_equal(pred[:, :, 0, :][m], self.post[:, :, 16:][m])

    def test_leads_consistent_with_cells(self):
        cells = self.read_csv("cells.csv")
        leads = self.read_csv("leads.csv")
        rmse = dict(((int(r[0]), int(r[1]), r[2]), float(r[4])) for r in cells[1:])
        for r in leads[1:]:
            exp = r[1]
            if r[0] == "2-23":
                members = [(L, M) for L in range(2, 24) for M in range(1, 13)]
            else:
                members = [(int(r[0]), M) for M in range(1, 13)]
            mean_e = sum(rmse[(L, M, exp)] for L, M in members) / len(members)
            mean_raw = sum(rmse[(L, M, "B0_raw")] for L, M in members) / len(members)
            mean_cal = sum(rmse[(L, M, "B0_cal")] for L, M in members) / len(members)
            self.assertAlmostEqual(float(r[4]), mean_e, delta=3e-8)
            self.assertAlmostEqual(float(r[5]), mean_e - mean_raw, delta=3e-8)
            self.assertAlmostEqual(float(r[8]), mean_e - mean_cal, delta=3e-8)

    def test_run_meta(self):
        text = (self.out / "run_meta.json").read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), text)
        meta = json.loads(text)
        self.assertEqual(meta["schema_version"], "grid_aux_v1")
        self.assertEqual((meta["ridge_alpha"], meta["n_boot"], meta["seed"]), (0.1, 40, 7))
        self.assertEqual(meta["eval_years"], list(range(2000, 2018)))
        self.assertEqual(
            meta["missing_months"]["olr.data"], ["2009-%02d" % m for m in range(6, 12)]
        )
        self.assertEqual(meta["missing_months"]["soi.long.data"], [])
        self.assertEqual(meta["missing_months_1983_2017"]["olr.data"], 6)
        self.assertEqual(set(meta["input_sha256"]), set(aux.REQUIRED_EXTERNAL_FILES))
        self.assertEqual(meta["audit_csv_sha256"], sha_of(self.audit))
        self.assertEqual(meta["grid_sha256"], sha_of(self.grid))
        self.assertEqual(set(meta["code_sha256"]), {"grid_aux.py", "nino_auxiliary.py", "climate_indices.py"})
        self.assertEqual(list(meta["experiments"]), list(ga.EXP_NAMES))
        self.assertEqual(meta["experiments"]["B12_pressure"]["features"], ["ocean", "soi_mam", "slp_grad_mam"])
        self.assertEqual(meta["required_range"], ["1981-12", "2017-10"])
        self.assertIn("numpy", meta["versions"])
        self.assertIs(meta["audit_missing_crosscheck"], True)

    def test_missing_audit_column_is_reported_not_silent(self):
        hashes = dict((n, sha_of(self.data / n)) for n in aux.REQUIRED_EXTERNAL_FILES)
        nocol = self.root / "audit_nocol.csv"
        write_audit(nocol, hashes, None)  # valid SHA256, no missing_months_1983_2017 column
        out4 = self.root / "out4"
        fake_slp, fake_olr = self.patches
        err = io.StringIO()
        with mock.patch.object(ga, "load_hadslp2r_monthly", fake_slp):
            with mock.patch.object(ga, "load_noaa_olr_monthly", fake_olr):
                with contextlib.redirect_stderr(err):
                    ga.run(self.grid, out4, self.data, nocol, n_boot=5, seed=7, chunk=2)
        self.assertIn("WARNING", err.getvalue())
        self.assertIn("missing_months_1983_2017", err.getvalue())
        meta = json.loads((out4 / "run_meta.json").read_text(encoding="utf-8"))
        self.assertIs(meta["audit_missing_crosscheck"], False)
        self.assertEqual(meta["missing_months_1983_2017"]["olr.data"], 6)
        self.assertEqual(meta["audit_csv_sha256"], sha_of(nocol))
        self.assertEqual(
            sorted(p.name for p in out4.iterdir()),
            ["cells.csv", "leads.csv", "run_meta.json", "yearly_arrays.npz"],
        )

    def test_nonempty_output_directory_is_refused(self):
        before = sorted(p.name for p in self.out.iterdir())
        with self.assertRaises(FileExistsError):
            ga.run(self.grid, self.out, self.data, self.audit, n_boot=5, seed=7)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), before)

    def test_sha_failure_writes_nothing(self):
        bad_audit = self.root / "audit_bad.csv"
        text = self.audit.read_text(encoding="utf-8")
        lines = text.splitlines()
        parts = lines[1].split(",")
        parts[-1] = ("0" if parts[-1][0] != "0" else "1") + parts[-1][1:]
        lines[1] = ",".join(parts)
        bad_audit.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out2 = self.root / "out2"
        with self.assertRaises(ValueError):
            ga.run(self.grid, out2, self.data, bad_audit, n_boot=5, seed=7)
        self.assertFalse(out2.exists())

    def test_audit_mismatch_writes_nothing(self):
        # same hashes, wrong missing-month count for olr.data
        text = self.audit.read_text(encoding="utf-8").splitlines()
        header = text[0].split(",")
        col = header.index("missing_months_1983_2017")
        out_lines = [text[0]]
        for line in text[1:]:
            parts = line.split(",")
            if parts[0] == "olr.data":
                parts[col] = "5"
            out_lines.append(",".join(parts))
        bad = self.root / "audit_count.csv"
        bad.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        out3 = self.root / "out3"
        fake_slp, fake_olr = self.patches
        with mock.patch.object(ga, "load_hadslp2r_monthly", fake_slp):
            with mock.patch.object(ga, "load_noaa_olr_monthly", fake_olr):
                with self.assertRaises(ValueError):
                    ga.run(self.grid, out3, self.data, bad, n_boot=5, seed=7)
        self.assertFalse(out3.exists())


if __name__ == "__main__":
    unittest.main()
