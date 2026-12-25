"""Unit and end-to-end tests for scripts/physical_fields.py."""

import calendar
import csv
import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import physical_fields as pf

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import netCDF4 as nc

    HAS_NETCDF4 = True
except ImportError:
    nc = None  # type: ignore[assignment]
    HAS_NETCDF4 = False


DRIVE_RE = re.compile(r"[A-Za-z]:[\\/]")


def _write_sidecar(file_path: Path, line: str) -> Path:
    sc = file_path.parent / f"{file_path.name}.sha256"
    sc.write_text(line, encoding="utf-8")
    return sc


def _make_synthetic_fields(seed: int = 0):
    rng = np.random.default_rng(seed)
    wind_stamps, salt_stamps, window = pf.build_calendars()
    days = np.array(
        [calendar.monthrange(*pf.stamp_to_ym(int(st)))[1] for st in wind_stamps],
        dtype=np.int64,
    )
    wind = np.full(
        (pf.N_MONTHS_SERIES, pf.MAX_DAYS, pf.N_WIND_BANDS),
        np.nan,
        dtype=np.float64,
    )
    for idx, st in enumerate(wind_stamps):
        y, m = pf.stamp_to_ym(int(st))
        nd = int(days[idx])
        base = rng.normal(loc=0.5 * (y - 2000) + 0.1 * m, scale=2.0, size=(nd, 8))
        wind[idx, :nd, :] = np.clip(base, -80.0, 80.0)

    salt_surf = rng.uniform(
        33.0,
        36.0,
        size=(pf.N_MONTHS_SERIES, pf.EN4_TARGET_LAT_LEN, pf.EN4_TARGET_LON_LEN),
    )
    salt_diff = rng.uniform(
        -0.5,
        1.5,
        size=(pf.N_MONTHS_SERIES, pf.EN4_TARGET_LAT_LEN, pf.EN4_TARGET_LON_LEN),
    )
    salt = np.stack([salt_surf, salt_diff], axis=1).astype(np.float64)
    weight = rng.uniform(
        -0.1,
        1.3,
        size=(pf.N_MONTHS_SERIES, 2, pf.EN4_TARGET_LAT_LEN, pf.EN4_TARGET_LON_LEN),
    ).astype(np.float64)
    return {
        "wind": wind,
        "days": days,
        "salt": salt,
        "weight": weight,
        "wind_stamps": wind_stamps,
        "salt_stamps": salt_stamps,
        "window": window,
    }


def _default_en4_depth():
    return np.concatenate(
        [
            np.array(
                [5.02159, 15.07854, 25.16046, 35.2783, 45.44776],
                dtype=np.float64,
            ),
            np.linspace(56.0, 5350.0, 37, dtype=np.float64),
        ]
    )


def _gaussian_lat():
    nodes, _ = np.polynomial.legendre.leggauss(pf.WIND_LAT_LEN)
    return np.rad2deg(np.arcsin(nodes))[::-1]


def _gaussian_lon():
    return np.arange(pf.WIND_LON_LEN, dtype=np.float64) * 1.875


def _assert_no_paths_in_outputs(test_case: unittest.TestCase, out_dir: Path, tmp_str: str) -> None:
    run_text = (out_dir / "run.json").read_text(encoding="utf-8")
    qc_text = (out_dir / "qc.csv").read_text(encoding="utf-8")

    test_case.assertNotIn(tmp_str, run_text)
    test_case.assertNotIn("/", run_text)
    test_case.assertNotIn("\\", run_text)
    test_case.assertIsNone(DRIVE_RE.search(run_text))

    test_case.assertNotIn(tmp_str, qc_text)
    test_case.assertNotIn("\\", qc_text)
    test_case.assertIsNone(DRIVE_RE.search(qc_text))
    # Only the physical wind unit "m/s" may contain a forward slash in qc.csv.
    test_case.assertNotIn("/", qc_text.replace("m/s", ""))


def _write_uwnd_nc(
    path: Path,
    year: int,
    fill_func=None,
    bad_time_mode: str = "",
    mask_outside: bool = False,
    mask_inside: bool = False,
    poison_after_month: int = 0,
    exceed_bound: bool = False,
) -> None:
    lat = _gaussian_lat()
    lon = _gaussian_lon()
    w_lat, w_lon = pf.compute_wind_band_weights(lat, lon)
    lat_idx = np.flatnonzero(w_lat > 0.0)
    lon_idx = np.flatnonzero(np.any(w_lon > 0.0, axis=0))
    lat_s, lat_e = int(lat_idx[0]), int(lat_idx[-1]) + 1
    lon_s, lon_e = int(lon_idx[0]), int(lon_idx[-1]) + 1

    ndays = 366 if calendar.isleap(year) else 365
    if bad_time_mode == "missing_day":
        ndays -= 1
    elif bad_time_mode == "missing_leap_day":
        ndays = 365

    time_vals = np.arange(ndays, dtype=np.float64) * 24.0
    time_bnds = np.stack([time_vals, time_vals + 24.0], axis=1)
    if bad_time_mode == "duplicate_day":
        time_vals[10] = time_vals[9]
    elif bad_time_mode == "non_24h_bnds":
        time_bnds[5, 1] = time_bnds[5, 0] + 12.0
    elif bad_time_mode == "non_contig_bnds":
        time_bnds[5, 0] += 1.0
        time_bnds[5, 1] += 1.0

    ds = nc.Dataset(str(path), "w", format="NETCDF4")
    try:
        ds.createDimension("time", ndays)
        ds.createDimension("bnds", 2)
        ds.createDimension("lat", pf.WIND_LAT_LEN)
        ds.createDimension("lon", pf.WIND_LON_LEN)

        time_units = f"hours since {year:04d}-01-01 00:00:00"
        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = time_units
        v_time.calendar = "standard"
        v_time[:] = time_vals

        v_bnds = ds.createVariable("time_bnds", "f8", ("time", "bnds"))
        v_bnds.units = time_units
        v_bnds[:] = time_bnds

        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lat[:] = lat
        v_lon = ds.createVariable("lon", "f8", ("lon",))
        v_lon[:] = lon

        v_uwnd = ds.createVariable(
            "uwnd",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=1,
            chunksizes=(1, pf.WIND_LAT_LEN, pf.WIND_LON_LEN),
            fill_value=np.float32(np.nan),
        )
        v_uwnd.units = "m/s"

        block = np.empty((ndays, lat_e - lat_s, lon_e - lon_s), dtype=np.float32)
        if fill_func is None:
            for d in range(ndays):
                block[d] = np.float32(0.01 * (year - 1983) + 0.005 * d)
        else:
            block[:] = fill_func(year, ndays, lat[lat_s:lat_e], lon[lon_s:lon_e])

        if poison_after_month:
            start_d = datetime.date(year, 1, 1)
            for d in range(ndays):
                cur = start_d + datetime.timedelta(days=d)
                if cur.month > poison_after_month:
                    block[d] = np.nan
        if mask_inside:
            block[0, 0, 0] = np.nan
        if exceed_bound:
            block[0, 0, 0] = np.float32(105.0)

        v_uwnd[:, lat_s:lat_e, lon_s:lon_e] = block
        if mask_outside:
            v_uwnd[:, 0, 0] = np.nan
    finally:
        ds.close()


def _create_en4_member_bytes(
    tmp_dir: Path,
    tag: str,
    decoded_year: int,
    decoded_month: int,
    depth=None,
    depth_units: str = "m",
    include_temperature: bool = False,
    temp_nan: bool = False,
    sal_surf_box=None,
    sal_deep_box=None,
    w_surf_box=None,
    w_deep_box=None,
    poison_box: bool = False,
) -> bytes:
    if depth is None:
        depth = _default_en4_depth()
    lat = np.arange(-83.0, 89.1, 1.0, dtype=np.float64)
    lon = np.arange(1.0, 360.1, 1.0, dtype=np.float64)
    nc_path = tmp_dir / f"{tag}.nc"
    ds = nc.Dataset(str(nc_path), "w", format="NETCDF4")
    try:
        ds.createDimension("time", 1)
        ds.createDimension("depth", pf.EN4_DEPTH_LEN)
        ds.createDimension("lat", pf.EN4_LAT_LEN)
        ds.createDimension("lon", pf.EN4_LON_LEN)

        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = f"days since {decoded_year:04d}-01-01 00:00:00"
        v_time.calendar = "standard"
        day_off = (
            datetime.date(decoded_year, decoded_month, 15)
            - datetime.date(decoded_year, 1, 1)
        ).days
        v_time[:] = np.array([float(day_off)], dtype=np.float64)

        v_depth = ds.createVariable("depth", "f8", ("depth",))
        v_depth.units = depth_units
        v_depth[:] = depth

        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lat[:] = lat
        v_lon = ds.createVariable("lon", "f8", ("lon",))
        v_lon[:] = lon

        v_sal = ds.createVariable(
            "salinity",
            "f4",
            ("time", "depth", "lat", "lon"),
            zlib=True,
            complevel=1,
            chunksizes=(1, 1, pf.EN4_LAT_LEN, pf.EN4_LON_LEN),
            fill_value=np.float32(np.nan),
        )
        v_sal.units = "1"

        v_w = ds.createVariable(
            "salinity_observation_weights",
            "f4",
            ("time", "depth", "lat", "lon"),
            zlib=True,
            complevel=1,
            chunksizes=(1, 1, pf.EN4_LAT_LEN, pf.EN4_LON_LEN),
            fill_value=np.float32(np.nan),
        )

        if include_temperature:
            v_temp = ds.createVariable(
                "temperature",
                "f4",
                ("time", "depth", "lat", "lon"),
                zlib=True,
                complevel=1,
                chunksizes=(1, 1, pf.EN4_LAT_LEN, pf.EN4_LON_LEN),
                fill_value=np.float32(np.nan),
            )
            if not temp_nan:
                v_temp[0, 0, 78:89, 149:180] = np.float32(300.0)

        if not poison_box:
            base = 34.0 + 0.01 * (decoded_year - 1983) + 0.02 * decoded_month
            s0 = (
                np.full((11, 31), base, dtype=np.float32)
                if sal_surf_box is None
                else np.asarray(sal_surf_box, dtype=np.float32)
            )
            s4 = (
                np.full(
                    (11, 31),
                    base + 0.5 + 0.005 * (decoded_year - 1983),
                    dtype=np.float32,
                )
                if sal_deep_box is None
                else np.asarray(sal_deep_box, dtype=np.float32)
            )
            w0 = (
                np.full((11, 31), 0.25 + 0.01 * decoded_month, dtype=np.float32)
                if w_surf_box is None
                else np.asarray(w_surf_box, dtype=np.float32)
            )
            w4 = (
                np.full((11, 31), 0.5 + 0.01 * decoded_month, dtype=np.float32)
                if w_deep_box is None
                else np.asarray(w_deep_box, dtype=np.float32)
            )
            # Stored ascending in latitude (-5..+5) in the EN4 file.
            v_sal[0, 0, 78:89, 149:180] = s0
            v_sal[0, 4, 78:89, 149:180] = s4
            v_w[0, 0, 78:89, 149:180] = w0
            v_w[0, 4, 78:89, 149:180] = w4
    finally:
        ds.close()
    raw = nc_path.read_bytes()
    nc_path.unlink()
    return raw


def _write_en4_zip(
    zip_path: Path,
    year: int,
    tmp_dir: Path,
    reverse_order: bool = False,
    swap_months=None,
    provisional_month: int = 0,
    poison_after_month: int = 0,
    depth=None,
    depth_units: str = "m",
    include_temperature: bool = False,
    temp_nan: bool = False,
    box_builder=None,
) -> None:
    months = list(range(12, 0, -1)) if reverse_order else list(range(1, 13))
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_STORED) as zf:
        for fm in months:
            dm = fm
            if swap_months is not None:
                a, b = swap_months
                if fm == a:
                    dm = b
                elif fm == b:
                    dm = a
            status = "l" if fm == provisional_month else "f"
            member_name = f"EN.4.2.2.{status}.analysis.g10.{year:04d}{fm:02d}.nc"
            kw = {}
            if box_builder is not None:
                kw = box_builder(year, dm)
            raw = _create_en4_member_bytes(
                tmp_dir,
                f"tmp_{year}_{fm}",
                year,
                dm,
                depth=depth,
                depth_units=depth_units,
                include_temperature=include_temperature,
                temp_nan=temp_nan,
                poison_box=bool(poison_after_month and dm > poison_after_month),
                **kw,
            )
            zf.writestr(member_name, raw)


class TestStdlibContracts(unittest.TestCase):
    def test_stamp_roundtrip_and_validation(self) -> None:
        self.assertEqual(pf.stamp(1983, 3), 23798)
        self.assertEqual(pf.stamp(1983, 4), 23799)
        self.assertEqual(pf.stamp(2017, 4), 24207)
        self.assertEqual(pf.stamp(2017, 5), 24208)
        self.assertEqual(pf.stamp_to_ym(23799), (1983, 4))
        self.assertEqual(pf.month_label(24208), "2017-05")
        for bad_y, bad_m in (
            (True, 1),
            (1984, False),
            (1984.0, 1),
            (1984, 0),
            (1984, 13),
        ):
            with self.assertRaises(ValueError):
                pf.stamp(bad_y, bad_m)  # type: ignore[arg-type]

    def test_parse_sha256_sidecar_valid_and_invalid(self) -> None:
        digest = "a" * 64
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "uwnd.10m.gauss.1983.nc"
            for line in (
                f"{digest}\n",
                f"{digest.upper()}  uwnd.10m.gauss.1983.nc\n",
                f"{digest} *uwnd.10m.gauss.1983.nc\n",
                f"{digest} */srv/data/uwnd.10m.gauss.1983.nc\n",
                f"{digest}  C:\\data\\uwnd.10m.gauss.1983.nc\n",
            ):
                sc = _write_sidecar(p, line)
                self.assertEqual(pf.parse_sha256_sidecar(sc, p.name), digest)

            for bad_line in (
                "",
                "\n  \n",
                f"{digest}  a\n{digest}  b\n",
                f"{digest}  foo bar\n",
                "xyz  uwnd.10m.gauss.1983.nc\n",
                f"{'a' * 63}  uwnd.10m.gauss.1983.nc\n",
                f"{digest}  other.nc\n",
                f"{digest}  *\n",
                f"{digest}  dir/\n",
            ):
                sc = _write_sidecar(p, bad_line)
                with self.assertRaises(ValueError):
                    pf.parse_sha256_sidecar(sc, p.name)

    def test_verify_source_sha256_mismatch_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "uwnd.10m.gauss.1983.nc"
            with self.assertRaises(ValueError):
                pf.verify_source_sha256(f)
            f.write_bytes(b"hello")
            with self.assertRaises(ValueError):
                pf.verify_source_sha256(f)
            good_digest = sha256(b"hello").hexdigest()
            _write_sidecar(f, f"{good_digest} *{f.name}\n")
            self.assertEqual(pf.verify_source_sha256(f), good_digest)
            bad_digest = "0" * 64
            _write_sidecar(f, f"{bad_digest} *{f.name}\n")
            with self.assertRaises(ValueError):
                pf.verify_source_sha256(f)

    def test_arg_parser_and_overwrite_refusal(self) -> None:
        parser = pf.build_arg_parser()
        args = parser.parse_args(["--out", "runs/test-out"])
        self.assertEqual(args.data, Path("data/external"))
        self.assertEqual(args.out, Path("runs/test-out"))
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        with tempfile.TemporaryDirectory() as tmp:
            existing_dir = Path(tmp) / "exists"
            existing_dir.mkdir()
            with self.assertRaises(FileExistsError):
                pf.build_physical_fields(Path(tmp) / "missing_data", existing_dir)
            existing_file = Path(tmp) / "file.txt"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                pf.build_physical_fields(Path(tmp) / "missing_data", existing_file)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestCalendarAndFold(unittest.TestCase):
    def test_cross_year_alignment_and_window_bounds(self) -> None:
        wind_stamps, salt_stamps, window = pf.build_calendars()
        self.assertEqual(wind_stamps.shape, (410,))
        self.assertEqual(salt_stamps.shape, (410,))
        self.assertEqual(window.shape, (408, 3))
        self.assertEqual(pf.month_label(int(wind_stamps[0])), "1983-04")
        self.assertEqual(pf.month_label(int(wind_stamps[-1])), "2017-05")
        self.assertEqual(pf.month_label(int(salt_stamps[0])), "1983-03")
        self.assertEqual(pf.month_label(int(salt_stamps[-1])), "2017-04")
        # 1984-01 (index 0): o = 1983-07 -> wind 1983-04..06, salt 1983-03..05
        self.assertEqual(window[0].tolist(), [0, 1, 2])
        self.assertEqual(
            [pf.month_label(int(s)) for s in wind_stamps[window[0]]],
            ["1983-04", "1983-05", "1983-06"],
        )
        self.assertEqual(
            [pf.month_label(int(s)) for s in salt_stamps[window[0]]],
            ["1983-03", "1983-04", "1983-05"],
        )
        # Cross-year Dec->Jan transition (1984-12 index 11, 1985-01 index 12)
        self.assertEqual(
            [pf.month_label(int(s)) for s in wind_stamps[window[11]]],
            ["1984-03", "1984-04", "1984-05"],
        )
        self.assertEqual(
            [pf.month_label(int(s)) for s in wind_stamps[window[12]]],
            ["1984-04", "1984-05", "1984-06"],
        )
        # 2017-12 (index 407): o = 2017-06 -> wind 2017-03..05, salt 2017-02..04
        self.assertEqual(window[407].tolist(), [407, 408, 409])
        self.assertEqual(
            [pf.month_label(int(s)) for s in wind_stamps[window[407]]],
            ["2017-03", "2017-04", "2017-05"],
        )
        self.assertEqual(
            [pf.month_label(int(s)) for s in salt_stamps[window[407]]],
            ["2017-02", "2017-03", "2017-04"],
        )

    def test_days_and_leap_years(self) -> None:
        fields = _make_synthetic_fields(1)
        pf.validate_physical_fields(fields)
        self.assertEqual(int(fields["days"].sum()), 12480)
        self.assertEqual(int(np.isnan(fields["wind"]).sum()), 1840)
        idx_map = {int(st): i for i, st in enumerate(fields["wind_stamps"])}
        self.assertEqual(int(fields["days"][idx_map[pf.stamp(1984, 2)]]), 29)
        self.assertEqual(int(fields["days"][idx_map[pf.stamp(1985, 2)]]), 28)
        self.assertEqual(int(fields["days"][idx_map[pf.stamp(2000, 2)]]), 29)
        self.assertEqual(int(fields["days"][idx_map[pf.stamp(2016, 2)]]), 29)
        self.assertEqual(int(fields["days"][idx_map[pf.stamp(2017, 2)]]), 28)

    def test_wind_band_weights_geometry_and_rejections(self) -> None:
        lat = _gaussian_lat()
        lon = _gaussian_lon()
        w_lat, w_lon = pf.compute_wind_band_weights(lat, lon)
        self.assertEqual(w_lat.shape, (94,))
        self.assertEqual(w_lon.shape, (8, 192))
        self.assertTrue(np.all(w_lat >= 0.0))
        self.assertTrue(np.all(w_lon >= 0.0))
        self.assertAlmostEqual(float(w_lat.sum()), 1.0, places=12)
        np.testing.assert_allclose(w_lon.sum(axis=1), np.ones(8), atol=1e-12)

        # Strict in-band latitude support and independent spherical weights
        lat_mids = 0.5 * (lat[:-1] + lat[1:])
        north_edge = np.concatenate(([90.0], lat_mids))
        south_edge = np.concatenate((lat_mids, [-90.0]))
        lat_in_band = (south_edge < 5.0) & (north_edge > -5.0)
        self.assertTrue(np.array_equal(w_lat > 0.0, lat_in_band))
        ov_s = np.maximum(-5.0, south_edge)
        ov_n = np.minimum(5.0, north_edge)
        ref_lat_strip = np.maximum(
            0.0,
            np.sin(np.deg2rad(ov_n)) - np.sin(np.deg2rad(ov_s)),
        )
        ref_w_lat = ref_lat_strip / (
            np.sin(np.deg2rad(5.0)) - np.sin(np.deg2rad(-5.0))
        )
        np.testing.assert_allclose(w_lat, ref_w_lat, atol=1e-12)

        # Strict in-band longitude support and independent overlap weights
        ref_w_lon = np.zeros((8, 192), dtype=np.float64)
        for b in range(8):
            west = 130.0 + 10.0 * b
            east = west + 10.0
            ov = np.maximum(
                0.0,
                np.minimum(lon + 0.9375, east) - np.maximum(lon - 0.9375, west),
            )
            self.assertTrue(np.array_equal(w_lon[b] > 0.0, ov > 0.0))
            ref_w_lon[b] = ov / 10.0
        np.testing.assert_allclose(w_lon, ref_w_lon, atol=1e-12)

        # Constant field preservation
        const_field = np.full((3, 94, 192), 7.25, dtype=np.float64)
        out = np.tensordot(const_field, w_lat, axes=([-2], [0])) @ w_lon.T
        np.testing.assert_allclose(out, 7.25, atol=1e-12)

        # Exact cell-weighted centers for piecewise-constant cells on 1.875 deg grid
        lon_field = np.broadcast_to(lon[None, :], (94, 192))
        band_means = np.tensordot(lon_field, w_lat, axes=([-2], [0])) @ w_lon.T
        expected_centers = np.array(
            [
                135.0,
                145.01953125,
                154.98046875,
                165.0,
                175.01953125,
                184.98046875,
                195.0,
                205.01953125,
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(ref_w_lon @ lon, expected_centers, atol=1e-12)
        np.testing.assert_allclose(band_means, expected_centers, atol=1e-12)

        with self.assertRaises(ValueError):
            pf.compute_wind_band_weights(lat[::-1], lon)
        with self.assertRaises(ValueError):
            pf.compute_wind_band_weights(np.linspace(88.0, -88.0, 94), lon)
        with self.assertRaises(ValueError):
            pf.compute_wind_band_weights(lat, lon + 0.5)
        with self.assertRaises(ValueError):
            pf.compute_wind_band_weights(np.ma.masked_array(lat, mask=lat > 80.0), lon)

    def test_validate_masks_padding_and_weight_range(self) -> None:
        fields = _make_synthetic_fields(2)
        # Weights outside [0, 1] must be accepted.
        fields["weight"][0, 0, 0, 0] = -0.5
        fields["weight"][0, 1, 0, 0] = 2.75
        pf.validate_physical_fields(fields)

        # Valid wind NaN rejected
        bad = {k: np.array(v, copy=True) for k, v in fields.items()}
        bad["wind"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            pf.validate_physical_fields(bad)

        # Trailing invalid padding slot set to 0.0 rejected
        bad = {k: np.array(v, copy=True) for k, v in fields.items()}
        bad["wind"][0, 30, 0] = 0.0  # 1983-04 has 30 days
        with self.assertRaises(ValueError):
            pf.validate_physical_fields(bad)

        # Salinity out of bounds rejected
        bad = {k: np.array(v, copy=True) for k, v in fields.items()}
        bad["salt"][0, 0, 0, 0] = 0.0
        with self.assertRaises(ValueError):
            pf.validate_physical_fields(bad)
        bad = {k: np.array(v, copy=True) for k, v in fields.items()}
        bad["salt"][0, 1, 0, 0] = 20.0
        with self.assertRaises(ValueError):
            pf.validate_physical_fields(bad)

        # Masked array rejected
        bad = dict(fields)
        bad["weight"] = np.ma.masked_array(fields["weight"], mask=False)
        with self.assertRaises(ValueError):
            pf.validate_physical_fields(bad)

        # Extra key rejected
        bad = dict(fields)
        bad["extra"] = np.zeros(1)
        with self.assertRaises(ValueError):
            pf.validate_physical_fields(bad)

    def test_pooled_daily_wind_and_unique_month_standardization(self) -> None:
        fields = _make_synthetic_fields(3)
        wind_stamps = fields["wind_stamps"]
        salt_stamps = fields["salt_stamps"]
        days = fields["days"]

        # Inject sharply different yearly February means (leap=+10, non-leap=0)
        # so pooled-day stats differ from equal-month-mean and demeaned stats.
        feb_idx = np.flatnonzero((wind_stamps % 12) == 1)
        for idx in feb_idx:
            nd = int(days[idx])
            base = 10.0 if nd == 29 else 0.0
            vals = base + np.linspace(-1.0, 1.0, nd)[:, None]
            fields["wind"][idx, :nd, :] = vals

        fold = pf.make_physical_fold(fields, 2000)
        self.assertEqual(set(fold.keys()), {"train", "test", "wind", "days", "salt"})
        self.assertEqual(fold["wind"].dtype, np.float32)
        self.assertEqual(fold["days"].dtype, np.int64)
        self.assertEqual(fold["salt"].dtype, np.float32)
        self.assertEqual(fold["wind"].shape, (408, 3, 31, 8))
        self.assertEqual(fold["days"].shape, (408, 3))
        self.assertEqual(fold["salt"].shape, (408, 3, 2, 11, 31))

        # Source fields still have NaN padding; fold output has 0.0 padding.
        self.assertTrue(np.all(np.isnan(fields["wind"][0, 30, :])))
        self.assertTrue(np.all(fold["wind"][0, 0, 30, :] == 0.0))
        self.assertEqual(int(fold["days"][0, 0]), 30)

        unique_train_idx = np.unique(fields["window"][fold["train"]])
        valid_mask = np.arange(31)[None, :] < days[:, None]

        # Check February pooled daily standardization exactly.
        train_feb = unique_train_idx[(wind_stamps[unique_train_idx] % 12) == 1]
        pooled = fields["wind"][train_feb][valid_mask[train_feb]]
        expected_mean = np.mean(pooled, axis=0, dtype=np.float64)
        expected_std = np.std(pooled, axis=0, ddof=0, dtype=np.float64)

        per_month_means = np.stack(
            [fields["wind"][i, : days[i], :].mean(axis=0) for i in train_feb], axis=0
        )
        equal_month_mean = per_month_means.mean(axis=0)
        self.assertGreater(float(np.abs(expected_mean[0] - equal_month_mean[0])), 1e-3)

        demeaned_std = np.std(
            np.concatenate(
                [
                    fields["wind"][i, : days[i], :]
                    - fields["wind"][i, : days[i], :].mean(axis=0, keepdims=True)
                    for i in train_feb
                ],
                axis=0,
            ),
            axis=0,
            ddof=0,
        )
        self.assertGreater(float(np.abs(expected_std[0] - demeaned_std[0])), 1.0)

        # Verify fold test February window matches exact pooled stats.
        feb_test_sample = int(fold["test"][10])  # 2000-11 -> o=2000-05 -> wind 2000-02..04
        feb_month_idx = int(fields["window"][feb_test_sample, 0])
        self.assertEqual(pf.month_label(int(wind_stamps[feb_month_idx])), "2000-02")
        expected_feb_norm = (
            (fields["wind"][feb_month_idx, :29, :] - expected_mean) / expected_std
        ).astype(np.float32)
        np.testing.assert_allclose(
            fold["wind"][feb_test_sample, 0, :29, :],
            expected_feb_norm,
            atol=1e-6,
            rtol=1e-6,
        )

        # Verify unique month counting differs from naive overlapping count.
        naive_idx = fields["window"][fold["train"]].ravel()
        naive_feb = naive_idx[(wind_stamps[naive_idx] % 12) == 1]
        self.assertGreater(naive_feb.size, train_feb.size)

        # Verify salt uses salt_stamps % 12 (distinct from wind_stamps % 12).
        train_salt_m = unique_train_idx[(salt_stamps[unique_train_idx] % 12) == 1]
        s_mean = np.mean(fields["salt"][train_salt_m], axis=0, dtype=np.float64)
        s_std = np.std(fields["salt"][train_salt_m], axis=0, ddof=0, dtype=np.float64)
        salt_test_sample = int(fold["test"][11])  # 2000-12 -> o=2000-06 -> salt 2000-02..04
        salt_feb_idx = int(fields["window"][salt_test_sample, 0])
        self.assertEqual(pf.month_label(int(salt_stamps[salt_feb_idx])), "2000-02")
        expected_salt_norm = (
            (fields["salt"][salt_feb_idx] - s_mean) / s_std
        ).astype(np.float32)
        np.testing.assert_allclose(
            fold["salt"][salt_test_sample, 0], expected_salt_norm, atol=1e-6, rtol=1e-6
        )

    def test_future_perturbation_zero_leakage_and_bad_years(self) -> None:
        fields = _make_synthetic_fields(4)
        for bad_y in (1999, 2018, True, False, 2000.0):
            with self.assertRaises(ValueError):
                pf.make_physical_fold(fields, bad_y)  # type: ignore[arg-type]

        for eval_year in (2000, 2010):
            base = pf.make_physical_fold(fields, eval_year)
            train_max = int(np.max(fields["window"][base["train"]]))
            test_max = int(np.max(fields["window"][base["test"]]))

            pert_train = {k: np.array(v, copy=True) for k, v in fields.items()}
            valid_mask = np.arange(31)[None, :] < fields["days"][:, None]
            m_after_train = (np.arange(410) > train_max)[:, None] & valid_mask
            pert_train["wind"][m_after_train] = np.clip(
                pert_train["wind"][m_after_train] + 10.0, -90.0, 90.0
            )
            pert_train["salt"][train_max + 1 :, 0] += 2.0
            f1 = pf.make_physical_fold(pert_train, eval_year)
            self.assertTrue(np.array_equal(base["wind"][base["train"]], f1["wind"][base["train"]]))
            self.assertTrue(np.array_equal(base["salt"][base["train"]], f1["salt"][base["train"]]))

            pert_future = {k: np.array(v, copy=True) for k, v in fields.items()}
            m_after_test = (np.arange(410) > test_max)[:, None] & valid_mask
            pert_future["wind"][m_after_test] = np.clip(
                pert_future["wind"][m_after_test] - 12.0, -90.0, 90.0
            )
            pert_future["salt"][test_max + 1 :, 0] += 1.5
            f2 = pf.make_physical_fold(pert_future, eval_year)
            self.assertTrue(np.array_equal(base["wind"][base["test"]], f2["wind"][base["test"]]))
            self.assertTrue(np.array_equal(base["salt"][base["test"]], f2["salt"][base["test"]]))

    def test_load_physical_tamper_and_missing_metadata(self) -> None:
        fields = _make_synthetic_fields(5)
        ref_depth = _default_en4_depth()
        sources = {f"uwnd.10m.gauss.{y:04d}.nc": "a" * 64 for y in range(1983, 2018)}
        sources.update(
            {f"EN.4.2.2.analyses.g10.{y:04d}.zip": "b" * 64 for y in range(1983, 2018)}
        )
        npz_bytes = pf._serialize_npz_bytes(fields)
        qc_bytes = pf._build_qc_csv(fields).encode("utf-8")
        meta = pf._build_run_metadata(
            fields,
            sha256(npz_bytes).hexdigest(),
            sha256(qc_bytes).hexdigest(),
            sources,
            ref_depth,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            out_dir.mkdir()
            npz_path = out_dir / "fields.npz"
            run_path = out_dir / "run.json"
            qc_path = out_dir / "qc.csv"
            npz_path.write_bytes(npz_bytes)
            run_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            qc_path.write_bytes(qc_bytes)

            loaded = pf.load_physical(npz_path)
            self.assertEqual(set(loaded.keys()), set(pf.EXPECTED_NPZ_KEYS))
            _assert_no_paths_in_outputs(self, out_dir, str(tmp))

            # Verify exact 9 QC rows and aggregate counts.
            with qc_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(tuple(rows[0]), pf.QC_HEADER)
            self.assertEqual(len(rows) - 1, 9)
            self.assertEqual(rows[1][4:6], ["410", "99840"])
            self.assertEqual(rows[2][4:6], ["410", "139810"])
            self.assertEqual(rows[3][4:6], ["410", "139810"])
            self.assertEqual([r[4] for r in rows[4:7]], ["202", "84", "124"])
            self.assertEqual([r[4] for r in rows[7:10]], ["202", "84", "124"])
            for r in rows[4:10]:
                self.assertEqual(r[8], "raw_analysis_weight")

            # Tamper run.json fields
            for key, val in (
                ("fields_sha256", "0" * 64),
                ("status", "failed"),
                ("schema_version", "other_v1"),
                ("fields_npz", "other.npz"),
                ("shapes", {}),
                ("dtypes", {}),
            ):
                bad_meta = dict(meta)
                bad_meta[key] = val
                run_path.write_text(json.dumps(bad_meta), encoding="utf-8")
                with self.assertRaises(ValueError):
                    pf.load_physical(npz_path)

            run_path.write_text(json.dumps(meta), encoding="utf-8")
            npz_path.write_bytes(npz_bytes + b"x")
            with self.assertRaises(ValueError):
                pf.load_physical(npz_path)
            run_path.unlink()
            with self.assertRaises(ValueError):
                pf.load_physical(npz_path)


@unittest.skipUnless(HAS_NUMPY and HAS_NETCDF4, "numpy and netCDF4 required")
class TestNetCDFAndEndToEnd(unittest.TestCase):
    def test_uwnd_year_calendar_and_mask_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            p_leap = td / "uwnd.10m.gauss.2000.nc"
            _write_uwnd_nc(p_leap, 2000, mask_outside=True)
            req = {pf.stamp(2000, 2), pf.stamp(2000, 3)}
            out, lat, lon = pf.load_ncep_uwnd_year(p_leap, 2000, req)
            self.assertEqual(out[pf.stamp(2000, 2)].shape, (29, 8))
            self.assertEqual(out[pf.stamp(2000, 3)].shape, (31, 8))
            self.assertEqual(lat.shape, (94,))
            self.assertEqual(lon.shape, (192,))

            p_2017 = td / "uwnd.10m.gauss.2017.nc"
            _write_uwnd_nc(p_2017, 2017, poison_after_month=5)
            req_2017 = {pf.stamp(2017, m) for m in range(1, 6)}
            out_17, _, _ = pf.load_ncep_uwnd_year(p_2017, 2017, req_2017)
            self.assertEqual(len(out_17), 5)

            for idx, mode in enumerate(
                ("missing_day", "duplicate_day", "missing_leap_day", "non_24h_bnds", "non_contig_bnds")
            ):
                bad = td / f"bad_{idx}.nc"
                _write_uwnd_nc(bad, 2000, bad_time_mode=mode)
                with self.assertRaises(ValueError):
                    pf.load_ncep_uwnd_year(bad, 2000, req)

            p_mask = td / "mask_in.nc"
            _write_uwnd_nc(p_mask, 2001, mask_inside=True)
            with self.assertRaises(ValueError):
                pf.load_ncep_uwnd_year(p_mask, 2001, {pf.stamp(2001, 1)})

            p_big = td / "exceed.nc"
            _write_uwnd_nc(p_big, 2001, exceed_bound=True)
            with self.assertRaises(ValueError):
                pf.load_ncep_uwnd_year(p_big, 2001, {pf.stamp(2001, 1)})

    def test_en4_year_orientation_memory_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            work = td / "work"
            work.mkdir()

            def orient_builder(year: int, dm: int):
                lat_asc = np.arange(-5.0, 5.1, 1.0)[:, None]
                lon_asc = np.arange(150.0, 180.1, 1.0)[None, :]
                surf = 30.0 + 0.001 * (lat_asc * 100.0 + lon_asc) + 0.01 * dm
                deep = surf + 2.5
                w0 = np.full((11, 31), -0.1, dtype=np.float32)
                w4 = np.full((11, 31), 1.3, dtype=np.float32)
                return {
                    "sal_surf_box": surf,
                    "sal_deep_box": deep,
                    "w_surf_box": w0,
                    "w_deep_box": w4,
                }

            zp = td / "EN.4.2.2.analyses.g10.1983.zip"
            _write_en4_zip(
                zp,
                1983,
                work,
                reverse_order=True,
                swap_months=(3, 4),
                include_temperature=True,
                temp_nan=True,
                box_builder=orient_builder,
            )
            req = {pf.stamp(1983, m) for m in range(3, 13)}
            salt_y, w_y, ref_depth = pf.load_en4_salinity_year(zp, 1983, req)
            self.assertEqual(len(salt_y), 10)
            self.assertIsNotNone(ref_depth)
            # No files extracted into td/work
            self.assertEqual(list(work.iterdir()), [])

            # Check orientation: N->S (+5..-5), W->E (150..180) and swapped internal time
            s_mar = salt_y[pf.stamp(1983, 3)]
            s_apr = salt_y[pf.stamp(1983, 4)]
            self.assertAlmostEqual(
                float(s_mar[0, 0, 0]), 30.0 + 0.001 * (500.0 + 150.0) + 0.03, places=5
            )
            self.assertAlmostEqual(
                float(s_mar[0, 10, 30]), 30.0 + 0.001 * (-500.0 + 180.0) + 0.03, places=5
            )
            np.testing.assert_allclose(s_mar[1], 2.5, atol=1e-5)
            self.assertAlmostEqual(
                float(s_apr[0, 0, 0]), 30.0 + 0.001 * (500.0 + 150.0) + 0.04, places=5
            )
            np.testing.assert_allclose(w_y[pf.stamp(1983, 3)][0], -0.1, atol=1e-6)
            np.testing.assert_allclose(w_y[pf.stamp(1983, 3)][1], 1.3, atol=1e-6)

            # Future months poisoned with NaN succeed when unrequested
            zp_2017 = td / "EN.4.2.2.analyses.g10.2017.zip"
            _write_en4_zip(zp_2017, 2017, work, poison_after_month=4)
            s17, _, _ = pf.load_en4_salinity_year(
                zp_2017, 2017, {pf.stamp(2017, m) for m in range(1, 5)}, ref_depth=ref_depth
            )
            self.assertEqual(len(s17), 4)

            # Provisional .l. file rejected
            zp_prov = td / "EN.4.2.2.analyses.g10.1984.zip"
            _write_en4_zip(zp_prov, 1984, work, provisional_month=5)
            with self.assertRaises(ValueError):
                pf.load_en4_salinity_year(zp_prov, 1984, {pf.stamp(1984, 5)})

            # Masked cell inside [11, 31] rejected with diagnostic details
            def mask_one_cell(year: int, dm: int):
                s = np.full((11, 31), 35.0, dtype=np.float32)
                if dm == 6:
                    s[10, 0] = np.nan  # lat=+5 after reversal, lon=150
                return {"sal_surf_box": s}

            zp_bad_mask = td / "EN.4.2.2.analyses.g10.1985.zip"
            _write_en4_zip(zp_bad_mask, 1985, work, box_builder=mask_one_cell)
            with self.assertRaises(ValueError) as ctx:
                pf.load_en4_salinity_year(zp_bad_mask, 1985, {pf.stamp(1985, 6)})
            self.assertIn("1985-06", str(ctx.exception))
            self.assertIn("salinity", str(ctx.exception))
            self.assertIn("(5, 150)", str(ctx.exception))

            # Wrong depth units rejected
            zp_bad_depth = td / "EN.4.2.2.analyses.g10.1986.zip"
            _write_en4_zip(zp_bad_depth, 1986, work, depth_units="cm")
            with self.assertRaises(ValueError):
                pf.load_en4_salinity_year(zp_bad_depth, 1986, {pf.stamp(1986, 1)})

            # Wrong depth value rejected
            bad_depth = _default_en4_depth()
            bad_depth[4] = 60.0
            zp_bad_dval = td / "EN.4.2.2.analyses.g10.1987.zip"
            _write_en4_zip(zp_bad_dval, 1987, work, depth=bad_depth)
            with self.assertRaises(ValueError):
                pf.load_en4_salinity_year(zp_bad_dval, 1987, {pf.stamp(1987, 1)})

    def test_full_35_year_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            data_dir = td / "data"
            work_dir = td / "work"
            out_dir = td / "out"
            data_dir.mkdir()
            work_dir.mkdir()

            for year in range(pf.SOURCE_FIRST_YEAR, pf.SOURCE_LAST_YEAR + 1):
                w_path = data_dir / f"uwnd.10m.gauss.{year:04d}.nc"
                _write_uwnd_nc(
                    w_path,
                    year,
                    mask_outside=True,
                    poison_after_month=5 if year == 2017 else 0,
                )
                w_sha = pf.sha256_file(w_path)
                _write_sidecar(w_path, f"{w_sha} *{w_path.name}\n")

                e_path = data_dir / f"EN.4.2.2.analyses.g10.{year:04d}.zip"
                _write_en4_zip(
                    e_path,
                    year,
                    work_dir,
                    poison_after_month=4 if year == 2017 else 0,
                )
                e_sha = pf.sha256_file(e_path)
                _write_sidecar(e_path, f"{e_sha} *{e_path.name}\n")

            rc = pf.main(["--data", str(data_dir), "--out", str(out_dir)])
            self.assertEqual(rc, 0)

            fields = pf.load_physical(out_dir / "fields.npz")
            self.assertEqual(fields["wind"].shape, (410, 31, 8))
            self.assertEqual(int(fields["days"].sum()), 12480)
            self.assertEqual(fields["salt"].shape, (410, 2, 11, 31))
            self.assertEqual(fields["weight"].shape, (410, 2, 11, 31))
            self.assertEqual(fields["window"].shape, (408, 3))

            meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["schema_version"], "physical_fields_v1")
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(len(meta["sources"]), 70)
            self.assertEqual(meta["invalid_counts"]["wind_padding_nan_slots"], 1840)
            _assert_no_paths_in_outputs(self, out_dir, str(tmp))

            with (out_dir / "qc.csv").open("r", encoding="utf-8", newline="") as handle:
                qc_rows = list(csv.reader(handle))
            self.assertEqual(len(qc_rows) - 1, 9)

            for eval_year in (2000, 2017):
                fold = pf.make_physical_fold(fields, eval_year)
                self.assertTrue(np.all(np.isfinite(fold["wind"])))
                self.assertTrue(np.all(np.isfinite(fold["salt"])))
                self.assertEqual(fold["wind"].dtype, np.float32)
                self.assertEqual(fold["salt"].dtype, np.float32)

            with self.assertRaises(FileExistsError):
                pf.main(["--data", str(data_dir), "--out", str(out_dir)])


if __name__ == "__main__":
    unittest.main()
