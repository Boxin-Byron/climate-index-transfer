"""Unit and end-to-end tests for scripts/multimodal_fields.py."""

import csv
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import grid_aux as gaux  # noqa: E402
import multimodal_fields as mm  # noqa: E402
import nino_auxiliary as aux  # noqa: E402

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    from scipy.io import netcdf_file

    HAS_SCIPY = True
except ImportError:
    netcdf_file = None  # type: ignore[assignment]
    HAS_SCIPY = False

try:
    import netCDF4 as nc

    HAS_NETCDF4 = True
except ImportError:
    nc = None  # type: ignore[assignment]
    HAS_NETCDF4 = False

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_audit_csv(path: Path, mapping: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["source", "sha256", "missing_months_1983_2017"])
        for src, digest in mapping.items():
            missing = 6 if src == "olr.data" else 0
            writer.writerow([src, digest, missing])


def _write_hadslp2r_gz(
    path: Path,
    first_ym: tuple,
    last_ym: tuple,
    invalid_ym: tuple = (),
) -> None:
    invalid_set = set(invalid_ym)
    st_first = aux.stamp(first_ym[0], first_ym[1])
    st_last = aux.stamp(last_ym[0], last_ym[1])
    lat_vals = [90.0 - 5.0 * r for r in range(37)]
    lon_vals = [-180.0 + 5.0 * c for c in range(72)]
    with gzip.open(str(path), "wt", encoding="ascii", newline="\n") as handle:
        for st in range(st_first, st_last + 1):
            y = st // 12
            m = st % 12 + 1
            handle.write(f"{y:4d}{m:4d}\n")
            month_offset = (st - st_first) % 17 * 0.05
            for r, lat_v in enumerate(lat_vals):
                row_tokens = []
                for c, lon_v in enumerate(lon_vals):
                    if (y, m) in invalid_set and r == 0 and c == 0:
                        val_int = -99900
                    else:
                        lon_e = lon_v % 360.0
                        hpa = 1013.0 + month_offset + 0.1 * lat_v + 0.01 * (lon_e / 5.0)
                        val_int = int(round(hpa * 100.0))
                    row_tokens.append(f"{val_int:8d}")
                handle.write("".join(row_tokens) + "\n")


def _write_soi_file(
    path: Path,
    first_year: int,
    last_year: int,
    sentinel_ym: tuple = (),
) -> None:
    sentinel_set = set(sentinel_ym)
    with path.open("w", encoding="latin1", newline="\n") as handle:
        handle.write(f" {first_year:4d} {last_year:4d}\n")
        for yr in range(first_year, last_year + 1):
            tokens = [f"{yr:4d}"]
            for mo in range(1, 13):
                if (yr, mo) in sentinel_set:
                    val = -99.90
                else:
                    idx = aux.stamp(yr, mo)
                    val = ((idx * 17) % 19 - 9) * 0.35 + (mo - 6.5) * 0.1
                tokens.append(f"{val:7.2f}")
            handle.write("".join(tokens) + "\n")
        handle.write(" -99.90\n")


def _write_noaa_olr_nc(
    path: Path,
    first_ym: tuple,
    last_ym: tuple,
    masked_ym: tuple = (),
    out_of_range_ym: tuple = (),
    units: str = "W/m^2",
    dims: tuple = ("time", "lat", "lon"),
    flip_lat: bool = False,
) -> None:
    st_first = aux.stamp(first_ym[0], first_ym[1])
    st_last = aux.stamp(last_ym[0], last_ym[1])
    ym_list = [(st // 12, st % 12 + 1) for st in range(st_first, st_last + 1)]
    lat = np.arange(90.0, -90.1, -2.5, dtype=np.float64)
    if flip_lat:
        lat = lat[::-1].copy()
    lon = np.arange(0.0, 357.6, 2.5, dtype=np.float64)
    masked_set = set(masked_ym)
    oor_set = set(out_of_range_ym)

    with nc.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(ym_list))
        ds.createDimension("lat", lat.size)
        ds.createDimension("lon", lon.size)

        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = "days since 1900-01-01 00:00:00"
        t_var.calendar = "standard"
        dates = [datetime(y, m, 1) for y, m in ym_list]
        t_var[:] = nc.date2num(dates, units=t_var.units, calendar="standard")

        lat_var = ds.createVariable("lat", "f4", ("lat",))
        lat_var[:] = lat.astype(np.float32)
        lon_var = ds.createVariable("lon", "f4", ("lon",))
        lon_var[:] = lon.astype(np.float32)

        olr_var = ds.createVariable(
            "olr",
            "f4",
            dims,
            fill_value=np.float32(-9999.0),
        )
        olr_var.units = units

        for ti, (y, m) in enumerate(ym_list):
            if dims == ("time", "lat", "lon"):
                pattern = (
                    220.0
                    + 0.25 * lat[:, None]
                    + 0.05 * lon[None, :]
                    + (ti % 13) * 0.75
                ).astype(np.float32)
            else:
                pattern = np.full((lon.size, lat.size), 225.0, dtype=np.float32)
            if (y, m) in masked_set:
                pattern = np.ma.array(pattern, mask=np.zeros_like(pattern, dtype=bool))
                pattern.mask[10, 10] = True
            elif (y, m) in oor_set:
                pattern[10, 10] = np.float32(550.0)
            olr_var[ti] = pattern


def _make_valid_synthetic_fields() -> dict:
    year, month, stamps, window = mm.build_calendar_and_window()
    rng = np.random.RandomState(12345)
    ocean = rng.normal(0.0, 0.5, size=mm.OCEAN_SHAPE).astype(np.float32)
    truth = rng.normal(0.0, 0.8, size=(mm.N_SAMPLES,)).astype(np.float32)
    slp = (1013.0 + rng.normal(0.0, 3.0, size=(mm.N_ATM_MONTHS,) + mm.SLP_SHAPE)).astype(
        np.float64
    )
    olr = (230.0 + rng.normal(0.0, 15.0, size=(mm.N_ATM_MONTHS,) + mm.OLR_SHAPE)).astype(
        np.float64
    )
    olr5 = (230.0 + rng.normal(0.0, 12.0, size=(mm.N_ATM_MONTHS,) + mm.OLR5_SHAPE)).astype(
        np.float64
    )
    soi = np.clip(rng.normal(0.0, 1.5, size=(mm.N_ATM_MONTHS,)), -10.0, 10.0).astype(
        np.float64
    )
    return {
        "ocean": ocean,
        "truth": truth,
        "year": year,
        "month": month,
        "stamps": stamps,
        "window": window,
        "slp": slp,
        "olr": olr,
        "olr5": olr5,
        "soi": soi,
    }


def _write_fields_bundle(out_dir: Path, fields: dict, meta_overrides: dict = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_bytes = mm._serialize_fields_npz(fields)
    npz_path = out_dir / "fields.npz"
    npz_path.write_bytes(npz_bytes)
    meta = {
        "schema_version": mm.SCHEMA_VERSION,
        "status": "completed",
        "fields_npz": "fields.npz",
        "fields_npz_sha256": sha256(npz_bytes).hexdigest(),
        "shapes": {k: list(v.shape) for k, v in fields.items()},
    }
    if meta_overrides:
        meta.update(meta_overrides)
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path


def _write_synthetic_godas(data_dir: Path) -> tuple:
    import train_grid as tgrid

    lay = tgrid.SOURCES["GODAS"]
    n_rows = int(lay["rows"])
    skip_rows = int(tgrid.djf.GODAS_SKIP_ROWS)
    channels = list(lay["channels"])
    input_name = str(lay["input"])
    label_name = str(lay["label"])

    in_path = data_dir / input_name
    lbl_path = data_dir / label_name
    rng = np.random.RandomState(2026)

    with netcdf_file(str(in_path), "w") as ds:
        ds.createDimension("time", n_rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        lev_v = ds.createVariable("lev", "f", ("lev",))
        lev_v[:] = np.arange(1, 37, dtype=np.float32)
        lat_v = ds.createVariable("lat", "f", ("lat",))
        lat_v[:] = np.arange(-55, 61, 5, dtype=np.float32)
        lon_v = ds.createVariable("lon", "f", ("lon",))
        lon_v[:] = np.arange(0, 360, 5, dtype=np.float32)
        input_data = {}
        for c_idx, ch in enumerate(channels):
            arr = rng.normal(c_idx * 0.1, 0.4, size=(n_rows, 36, 24, 72)).astype(
                np.float32
            )
            var = ds.createVariable(ch, "f", ("time", "lev", "lat", "lon"))
            var[:] = arr
            input_data[ch] = arr

    label_arr = rng.normal(0.0, 0.9, size=(n_rows, 12, 1, 1)).astype(np.float32)
    with netcdf_file(str(lbl_path), "w") as ds:
        ds.createDimension("time", n_rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        lev_v = ds.createVariable("lev", "f", ("lev",))
        lev_v[:] = np.arange(1, 13, dtype=np.float32)
        pr_v = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        pr_v[:] = label_arr

    return skip_rows, channels, input_data, label_arr


class TestPureStdlibContracts(unittest.TestCase):
    def test_cli_parser_defaults_and_flags(self) -> None:
        parser = mm.build_arg_parser()
        args = parser.parse_args(["--out", "runs/test-out"])
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.audit_csv, Path("results/nino34/source_audit.csv"))
        self.assertEqual(args.out, Path("runs/test-out"))

        args2 = parser.parse_args(
            [
                "--data",
                "custom_data",
                "--audit-csv",
                "custom/audit.csv",
                "--out",
                "custom/out",
            ]
        )
        self.assertEqual(args2.data, Path("custom_data"))
        self.assertEqual(args2.audit_csv, Path("custom/audit.csv"))
        self.assertEqual(args2.out, Path("custom/out"))

    def test_calendar_and_window_alignment_stdlib(self) -> None:
        self.assertEqual(mm.FIRST_ATM_STAMP, aux.stamp(1983, 4))
        self.assertEqual(mm.LAST_ATM_STAMP, aux.stamp(2017, 5))
        self.assertEqual(mm.LAST_ATM_STAMP - mm.FIRST_ATM_STAMP + 1, 410)
        self.assertEqual(mm.N_ATM_MONTHS, 410)
        self.assertEqual(gaux.month_label(mm.FIRST_ATM_STAMP), "1983-04")
        self.assertEqual(gaux.month_label(mm.LAST_ATM_STAMP), "2017-05")

        cases = [
            (0, 1984, 1, ("1983-04", "1983-05", "1983-06"), [0, 1, 2]),
            (11, 1984, 12, ("1984-03", "1984-04", "1984-05"), [11, 12, 13]),
            (19, 1985, 8, ("1984-11", "1984-12", "1985-01"), [19, 20, 21]),
            (20, 1985, 9, ("1984-12", "1985-01", "1985-02"), [20, 21, 22]),
            (23, 1985, 12, ("1985-03", "1985-04", "1985-05"), [23, 24, 25]),
            (407, 2017, 12, ("2017-03", "2017-04", "2017-05"), [407, 408, 409]),
        ]
        for idx, yr, mo, exp_labels, exp_win in cases:
            self.assertEqual((yr - mm.FIRST_YEAR) * 12 + (mo - 1), idx)
            t = aux.stamp(yr, mo)
            o = t - mm.OCEAN_LAG
            win_stamps = (o - 3, o - 2, o - 1)
            self.assertEqual(tuple(gaux.month_label(s) for s in win_stamps), exp_labels)
            self.assertEqual([s - mm.FIRST_ATM_STAMP for s in win_stamps], exp_win)
            self.assertLessEqual(max(win_stamps), mm.LAST_ATM_STAMP)

    def test_load_required_audit_hashes(self) -> None:
        h1 = "a" * 64
        h2 = "b" * 64
        h3 = "c" * 64
        h4 = "d" * 64
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "source_audit.csv"
            _write_audit_csv(
                audit_path,
                {
                    "hadslp2r.asc.gz": h1,
                    "noaa-olr.mon.mean.nc": h2,
                    "soi.long.data": h3,
                    "olr.data": h4,
                },
            )
            got = mm.load_required_audit_hashes(audit_path)
            self.assertEqual(
                got,
                {
                    "hadslp2r.asc.gz": h1,
                    "noaa-olr.mon.mean.nc": h2,
                    "soi.long.data": h3,
                },
            )
            self.assertNotIn("olr.data", got)

            # Duplicate source rejected.
            dup_path = Path(tmp) / "dup.csv"
            with dup_path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("source,sha256\n")
                handle.write(f"hadslp2r.asc.gz,{h1}\n")
                handle.write(f"hadslp2r.asc.gz,{h1}\n")
                handle.write(f"noaa-olr.mon.mean.nc,{h2}\n")
                handle.write(f"soi.long.data,{h3}\n")
            with self.assertRaises(ValueError):
                mm.load_required_audit_hashes(dup_path)

            # Malformed SHA256 rejected.
            bad_sha = Path(tmp) / "bad_sha.csv"
            _write_audit_csv(
                bad_sha,
                {
                    "hadslp2r.asc.gz": "not_a_sha",
                    "noaa-olr.mon.mean.nc": h2,
                    "soi.long.data": h3,
                },
            )
            with self.assertRaises(ValueError):
                mm.load_required_audit_hashes(bad_sha)

            # Missing required source rejected.
            missing_src = Path(tmp) / "missing.csv"
            _write_audit_csv(
                missing_src,
                {
                    "hadslp2r.asc.gz": h1,
                    "noaa-olr.mon.mean.nc": h2,
                },
            )
            with self.assertRaises(ValueError):
                mm.load_required_audit_hashes(missing_src)

    def test_build_refuses_existing_out_dir_and_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing_dir = root / "out_dir"
            existing_dir.mkdir()
            with self.assertRaises(FileExistsError):
                mm.build_multimodal_fields(
                    root / "data", root / "audit.csv", existing_dir
                )

            existing_file = root / "out_file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                mm.build_multimodal_fields(
                    root / "data", root / "audit.csv", existing_file
                )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestNumpyOperations(unittest.TestCase):
    def test_build_calendar_and_window_numpy(self) -> None:
        year, month, stamps, window = mm.build_calendar_and_window()
        self.assertEqual(year.shape, (408,))
        self.assertEqual(month.shape, (408,))
        self.assertEqual(stamps.shape, (410,))
        self.assertEqual(window.shape, (408, 3))
        self.assertEqual(int(stamps[0]), mm.FIRST_ATM_STAMP)
        self.assertEqual(int(stamps[-1]), mm.LAST_ATM_STAMP)
        self.assertTrue(np.array_equal(window[0], np.array([0, 1, 2], dtype=np.int64)))
        self.assertTrue(
            np.array_equal(window[407], np.array([407, 408, 409], dtype=np.int64))
        )
        self.assertEqual(int(stamps[window].max()), aux.stamp(2017, 5))

    def test_extract_region_field_orientation_and_dateline(self) -> None:
        lat_slp = np.arange(90.0, -90.1, -5.0, dtype=np.float64)
        lon_slp = np.arange(-180.0, 175.1, 5.0, dtype=np.float64)
        field_slp = (
            1000.0 + lat_slp[:, None] * 0.1 + (lon_slp[None, :] % 360.0) * 0.01
        )
        out = mm.extract_region_field(field_slp, lat_slp, lon_slp, step_lat=5.0, step_lon=5.0)
        self.assertEqual(out.shape, (9, 39))
        self.assertEqual(out.dtype, np.float64)
        # Top-left is (20N, 90E), bottom-right is (20S, 280E).
        self.assertAlmostEqual(out[0, 0], 1000.0 + 2.0 + 0.90, places=10)
        self.assertAlmostEqual(out[-1, -1], 1000.0 - 2.0 + 2.80, places=10)
        # Dateline column (lon=180E) sits at index 18.
        self.assertAlmostEqual(out[4, 18], 1000.0 + 0.0 + 1.80, places=10)

        # Reversed latitude and reversed shifted longitude give identical output.
        lat_rev = lat_slp[::-1]
        lon_shift = (lon_slp % 360.0)[::-1]
        field_rev = field_slp[::-1, ::-1]
        out_rev = mm.extract_region_field(
            field_rev, lat_rev, lon_shift, step_lat=5.0, step_lon=5.0
        )
        self.assertTrue(np.allclose(out, out_rev, atol=1e-12, rtol=0.0))

        # 2.5 deg OLR region shape [17, 77].
        lat_olr = np.arange(90.0, -90.1, -2.5, dtype=np.float64)
        lon_olr = np.arange(0.0, 357.6, 2.5, dtype=np.float64)
        field_olr = 200.0 + lat_olr[:, None] * 0.2 + lon_olr[None, :] * 0.01
        out_olr = mm.extract_region_field(
            field_olr, lat_olr, lon_olr, step_lat=2.5, step_lon=2.5
        )
        self.assertEqual(out_olr.shape, (17, 77))
        self.assertAlmostEqual(out_olr[0, 0], 200.0 + 4.0 + 0.90, places=10)
        self.assertAlmostEqual(out_olr[-1, -1], 200.0 - 4.0 + 2.80, places=10)

        # Dropping only polar rows leaves the full target region intact.
        out_no_poles = mm.extract_region_field(
            field_slp[2:, :], lat_slp[2:], lon_slp, step_lat=5.0, step_lon=5.0
        )
        self.assertTrue(np.allclose(out, out_no_poles, atol=1e-12, rtol=0.0))

        # Missing target coordinate (starting at 15N, omitting 20N) raises ValueError.
        self.assertEqual(float(lat_slp[15]), 15.0)
        with self.assertRaises(ValueError):
            mm.extract_region_field(
                field_slp[15:, :], lat_slp[15:], lon_slp, step_lat=5.0, step_lon=5.0
            )

    def test_spherical_regrid_weights_and_invariance(self) -> None:
        from indices.climate_indices import area_weights

        src_lat = np.arange(90.0, -90.1, -2.5, dtype=np.float64)
        src_lon = np.arange(0.0, 357.6, 2.5, dtype=np.float64)
        dst_lat = np.arange(20.0, -20.1, -5.0, dtype=np.float64)
        dst_lon = np.arange(90.0, 280.1, 5.0, dtype=np.float64)

        w_lat, w_lon = mm.compute_spherical_regrid_weights(
            src_lat, src_lon, dst_lat, dst_lon, dst_dlat=5.0, dst_dlon=5.0
        )
        self.assertEqual(w_lat.shape, (9, 73))
        self.assertEqual(w_lon.shape, (39, 144))
        self.assertTrue(np.allclose(w_lat.sum(axis=1), 1.0, atol=1e-12, rtol=0.0))
        self.assertTrue(np.allclose(w_lon.sum(axis=1), 1.0, atol=1e-12, rtol=0.0))

        # Constant field is preserved exactly.
        const = np.full((3, 73, 144), 243.75, dtype=np.float64)
        regridded_const = mm.regrid_spherical_area(const, w_lat, w_lon)
        self.assertTrue(np.allclose(regridded_const, 243.75, atol=1e-12, rtol=0.0))

        # Hand-calculated weights at (20N, 90E) -> index (0, 0).
        s_top = np.sin(np.deg2rad(22.5)) - np.sin(np.deg2rad(21.25))
        s_mid = np.sin(np.deg2rad(21.25)) - np.sin(np.deg2rad(18.75))
        s_bot = np.sin(np.deg2rad(18.75)) - np.sin(np.deg2rad(17.5))
        s_tot = np.sin(np.deg2rad(22.5)) - np.sin(np.deg2rad(17.5))
        exp_lat_20n = np.array([s_top / s_tot, s_mid / s_tot, s_bot / s_tot])
        self.assertTrue(np.allclose(w_lat[0, 27:30], exp_lat_20n, atol=1e-12, rtol=0.0))
        self.assertTrue(np.all(w_lat[0, :27] == 0.0))
        self.assertTrue(np.all(w_lat[0, 30:] == 0.0))
        self.assertAlmostEqual(float(np.sum(w_lat[0, 27:30])), 1.0, delta=1e-12)
        self.assertTrue(
            np.allclose(w_lon[0, 35:38], np.array([0.25, 0.5, 0.25]), atol=1e-12, rtol=0.0)
        )
        self.assertTrue(np.all(w_lon[0, :35] == 0.0))
        self.assertTrue(np.all(w_lon[0, 38:] == 0.0))
        self.assertAlmostEqual(float(np.sum(w_lon[0, 35:38])), 1.0, delta=1e-12)

        # Hand-calculated symmetric weights at (0, 180E) -> index (4, 18).
        e_edge = np.sin(np.deg2rad(2.5)) - np.sin(np.deg2rad(1.25))
        e_mid = 2.0 * np.sin(np.deg2rad(1.25))
        e_tot = 2.0 * np.sin(np.deg2rad(2.5))
        exp_lat_0 = np.array([e_edge / e_tot, e_mid / e_tot, e_edge / e_tot])
        self.assertTrue(np.allclose(w_lat[4, 35:38], exp_lat_0, atol=1e-12, rtol=0.0))
        self.assertTrue(np.all(w_lat[4, :35] == 0.0))
        self.assertTrue(np.all(w_lat[4, 38:] == 0.0))
        self.assertAlmostEqual(float(np.sum(w_lat[4, 35:38])), 1.0, delta=1e-12)
        self.assertTrue(
            np.allclose(w_lon[18, 71:74], np.array([0.25, 0.5, 0.25]), atol=1e-12, rtol=0.0)
        )
        self.assertTrue(np.all(w_lon[18, :71] == 0.0))
        self.assertTrue(np.all(w_lon[18, 74:] == 0.0))
        self.assertAlmostEqual(float(np.sum(w_lon[18, 71:74])), 1.0, delta=1e-12)

        # Cross-check against indices.climate_indices.area_weights.
        ref_20n90e = area_weights(src_lat, src_lon, (17.5, 22.5, 87.5, 92.5))
        self.assertTrue(
            np.allclose(
                np.outer(w_lat[0], w_lon[0]),
                ref_20n90e / ref_20n90e.sum(),
                atol=1e-12,
                rtol=1e-12,
            )
        )
        ref_eq180 = area_weights(src_lat, src_lon, (-2.5, 2.5, 177.5, 182.5))
        self.assertTrue(
            np.allclose(
                np.outer(w_lat[4], w_lon[18]),
                ref_eq180 / ref_eq180.sum(),
                atol=1e-12,
                rtol=1e-12,
            )
        )

        # Reversed latitude and -180..177.5 longitude invariance.
        rng = np.random.RandomState(7)
        field = rng.uniform(180.0, 290.0, size=(2, 73, 144))
        out_std = mm.regrid_spherical_area(field, w_lat, w_lon)

        shifted_lon = ((src_lon + 180.0) % 360.0) - 180.0
        order = np.argsort(shifted_lon)
        lat_rev = src_lat[::-1]
        lon_shift = shifted_lon[order]
        field_alt = field[:, ::-1, :][:, :, order]
        w_lat_alt, w_lon_alt = mm.compute_spherical_regrid_weights(
            lat_rev, lon_shift, dst_lat, dst_lon, dst_dlat=5.0, dst_dlon=5.0
        )
        out_alt = mm.regrid_spherical_area(field_alt, w_lat_alt, w_lon_alt)
        self.assertTrue(np.allclose(out_std, out_alt, atol=1e-12, rtol=1e-12))

        # Pre-cropped grid missing outer half-cell must raise ValueError.
        crop_lat = src_lat[(src_lat <= 20.0) & (src_lat >= -20.0)]
        crop_lon = src_lon[(src_lon >= 90.0) & (src_lon <= 280.0)]
        with self.assertRaises(ValueError):
            mm.compute_spherical_regrid_weights(
                crop_lat, crop_lon, dst_lat, dst_lon, dst_dlat=5.0, dst_dlon=5.0
            )

    def test_load_hadslp2r_fields_validation(self) -> None:
        req = list(range(mm.FIRST_ATM_STAMP, mm.LAST_ATM_STAMP + 1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_path = root / "hadslp2r.asc.gz"
            _write_hadslp2r_gz(good_path, (1982, 1), (2017, 5), invalid_ym=((1982, 6),))
            slp, check = mm.load_hadslp2r_fields(good_path, req)
            self.assertEqual(slp.shape, (410, 9, 39))
            self.assertEqual(slp.dtype, np.float64)
            self.assertEqual(check["outside_required_invalid_count"], 1)
            self.assertEqual(check["required_invalid_count"], 0)
            self.assertTrue(check["contiguous"])
            # Check unit conversion (/100) and regional extraction at (20N, 90E).
            # 1983-04 is index 15 from 1982-01 -> offset = (15 % 17)*0.05 = 0.75.
            exp_00 = 1013.0 + 0.75 + 0.1 * 20.0 + 0.01 * (90.0 / 5.0)
            self.assertAlmostEqual(slp[0, 0, 0], exp_00, places=2)

            bad_req_path = root / "hadslp2r_bad.asc.gz"
            _write_hadslp2r_gz(bad_req_path, (1983, 4), (2017, 5), invalid_ym=((1990, 5),))
            with self.assertRaises(ValueError):
                mm.load_hadslp2r_fields(bad_req_path, req)

            short_path = root / "hadslp2r_short.asc.gz"
            _write_hadslp2r_gz(short_path, (1983, 5), (2017, 5))
            with self.assertRaises(ValueError):
                mm.load_hadslp2r_fields(short_path, req)

    def test_load_soi_series_validation(self) -> None:
        req = list(range(mm.FIRST_ATM_STAMP, mm.LAST_ATM_STAMP + 1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_path = root / "soi.long.data"
            _write_soi_file(good_path, 1982, 2017, sentinel_ym=((1982, 2),))
            soi, check = mm.load_soi_series(good_path, req)
            self.assertEqual(soi.shape, (410,))
            self.assertEqual(soi.dtype, np.float64)
            self.assertEqual(check["outside_required_invalid_count"], 1)
            self.assertTrue(check["contiguous"])

            bad_path = root / "soi_bad.data"
            _write_soi_file(bad_path, 1983, 2017, sentinel_ym=((2005, 8),))
            with self.assertRaises(ValueError):
                mm.load_soi_series(bad_path, req)

            short_path = root / "soi_short.data"
            _write_soi_file(short_path, 1984, 2017)
            with self.assertRaises(ValueError):
                mm.load_soi_series(short_path, req)

    def test_make_fold_splits_dedup_and_causality(self) -> None:
        fields = _make_valid_synthetic_fields()

        # Invalid year inputs.
        for bad_year in (1999, 2018, True, False, 2000.0):
            with self.assertRaises(ValueError):
                mm.make_fold(fields, bad_year)  # type: ignore[arg-type]

        fold_2000 = mm.make_fold(fields, 2000)
        self.assertEqual(
            set(fold_2000.keys()),
            {"train", "test", "slp", "olr", "olr5", "soi"},
        )
        self.assertEqual(fold_2000["train"].shape, (180,))
        self.assertEqual(fold_2000["test"].shape, (12,))
        self.assertTrue(
            np.array_equal(fold_2000["train"], np.arange(0, 180, dtype=np.int64))
        )
        self.assertTrue(
            np.array_equal(fold_2000["test"], np.arange(192, 204, dtype=np.int64))
        )
        self.assertEqual(fold_2000["slp"].shape, (408, 3, 9, 39))
        self.assertEqual(fold_2000["olr"].shape, (408, 3, 17, 77))
        self.assertEqual(fold_2000["olr5"].shape, (408, 3, 9, 39))
        self.assertEqual(fold_2000["soi"].shape, (408, 3, 1))
        for key in ("slp", "olr", "olr5", "soi"):
            self.assertEqual(fold_2000[key].dtype, np.float32)

        fold_2017 = mm.make_fold(fields, 2017)
        self.assertEqual(fold_2017["train"].shape, (384,))
        self.assertEqual(fold_2017["test"].shape, (12,))
        self.assertTrue(
            np.array_equal(fold_2017["train"], np.arange(0, 384, dtype=np.int64))
        )
        self.assertTrue(
            np.array_equal(fold_2017["test"], np.arange(396, 408, dtype=np.int64))
        )

        # Deduplication test on April (stamps % 12 == 3):
        # 1983-04 (idx 0) appears 1x in windows; 1984-04 (idx 12) appears 3x.
        dedup_fields = _make_valid_synthetic_fields()
        apr_vals = np.array([0.1 * k for k in range(16)], dtype=np.float64)
        apr_vals[0] = 10.0
        apr_vals[1] = -10.0
        apr_indices = np.array([12 * k for k in range(16)], dtype=np.int64)
        dedup_fields["soi"][apr_indices] = apr_vals
        dedup_fields["slp"][apr_indices, 0, 0] = 1013.0 + apr_vals
        dedup_fields["olr"][apr_indices, 0, 0] = 230.0 + apr_vals
        dedup_fields["olr5"][apr_indices, 0, 0] = 230.0 + apr_vals

        fold_d = mm.make_fold(dedup_fields, 2000)
        uniq_mean = float(np.mean(apr_vals, dtype=np.float64))
        uniq_std = float(np.std(apr_vals, ddof=0, dtype=np.float64))
        flat_win = dedup_fields["window"][fold_d["train"]].ravel()
        flat_apr = flat_win[dedup_fields["stamps"][flat_win] % 12 == 3]
        dup_vals = dedup_fields["soi"][flat_apr]
        dup_mean = float(np.mean(dup_vals, dtype=np.float64))
        dup_std = float(np.std(dup_vals, ddof=0, dtype=np.float64))

        expected_z = float((10.0 - uniq_mean) / uniq_std)
        dup_z = float((10.0 - dup_mean) / dup_std)
        self.assertGreater(abs(expected_z - dup_z), 0.1)
        self.assertAlmostEqual(float(fold_d["soi"][0, 0, 0]), expected_z, places=5)
        self.assertAlmostEqual(float(fold_d["slp"][0, 0, 0, 0]), expected_z, places=5)
        self.assertAlmostEqual(float(fold_d["olr"][0, 0, 0, 0]), expected_z, places=5)
        self.assertAlmostEqual(float(fold_d["olr5"][0, 0, 0, 0]), expected_z, places=5)

        # Future perturbation invariance.
        train_idx = fold_2000["train"]
        test_idx = fold_2000["test"]
        last_train_atm = int(fields["window"][train_idx].max())
        last_test_atm = int(fields["window"][test_idx].max())

        pert_after_train = {k: v.copy() for k, v in fields.items()}
        pert_after_train["slp"][last_train_atm + 1 :] = 1040.0
        pert_after_train["olr"][last_train_atm + 1 :] = 350.0
        pert_after_train["olr5"][last_train_atm + 1 :] = 340.0
        pert_after_train["soi"][last_train_atm + 1 :] = 8.0
        pert_after_train["truth"][180:] = 3.5
        pert_after_train["ocean"][180:] = 2.0
        fold_p1 = mm.make_fold(pert_after_train, 2000)
        for key in ("slp", "olr", "olr5", "soi"):
            self.assertTrue(np.array_equal(fold_2000[key][train_idx], fold_p1[key][train_idx]))
            self.assertFalse(np.allclose(fold_2000[key][test_idx], fold_p1[key][test_idx]))

        # Perturbing strictly after test year leaves both train and test identical.
        pert_after_test = {k: v.copy() for k, v in fields.items()}
        pert_after_test["slp"][last_test_atm + 1 :] = 990.0
        pert_after_test["olr"][last_test_atm + 1 :] = 120.0
        pert_after_test["olr5"][last_test_atm + 1 :] = 130.0
        pert_after_test["soi"][last_test_atm + 1 :] = -7.0
        fold_p2 = mm.make_fold(pert_after_test, 2000)
        for key in ("slp", "olr", "olr5", "soi"):
            self.assertTrue(np.array_equal(fold_2000[key][train_idx], fold_p2[key][train_idx]))
            self.assertTrue(np.array_equal(fold_2000[key][test_idx], fold_p2[key][test_idx]))

        # Perturbing truth everywhere leaves all returned tensors bit-for-bit identical.
        pert_truth = {k: v.copy() for k, v in fields.items()}
        pert_truth["truth"][:] = -1.25
        fold_p3 = mm.make_fold(pert_truth, 2000)
        for key in ("train", "test", "slp", "olr", "olr5", "soi"):
            self.assertTrue(np.array_equal(fold_2000[key], fold_p3[key]))

        # Zero-variance calendar month rejected.
        zero_var = {k: v.copy() for k, v in fields.items()}
        zero_var["slp"][zero_var["stamps"] % 12 == 0, 2, 5] = 1012.5
        with self.assertRaises(ValueError):
            mm.make_fold(zero_var, 2000)

        # Direct causal release-lag violation rejected.
        bad_train = np.arange(0, 192, dtype=np.int64)  # includes year 1999!
        with self.assertRaises(ValueError):
            mm._check_fold_causality(
                fields["year"],
                fields["month"],
                fields["stamps"],
                fields["window"],
                bad_train,
                test_idx,
            )

    def test_load_fields_validation_and_rejection(self) -> None:
        fields = _make_valid_synthetic_fields()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_dir = root / "good"
            npz_path = _write_fields_bundle(good_dir, fields)
            loaded = mm.load_fields(npz_path)
            self.assertEqual(set(loaded.keys()), set(mm.EXPECTED_NPZ_KEYS))
            for key in mm.EXPECTED_NPZ_KEYS:
                self.assertTrue(np.array_equal(loaded[key], fields[key]))

            # Missing run.json.
            no_run = root / "no_run"
            no_run.mkdir()
            (no_run / "fields.npz").write_bytes(npz_path.read_bytes())
            with self.assertRaises(ValueError):
                mm.load_fields(no_run / "fields.npz")

            # SHA256 mismatch.
            bad_sha = root / "bad_sha"
            p = _write_fields_bundle(bad_sha, fields, {"fields_npz_sha256": "0" * 64})
            with self.assertRaises(ValueError):
                mm.load_fields(p)

            # Bad status / schema_version / filename.
            bad_status = root / "bad_status"
            p = _write_fields_bundle(bad_status, fields, {"status": "failed"})
            with self.assertRaises(ValueError):
                mm.load_fields(p)

            bad_schema = root / "bad_schema"
            p = _write_fields_bundle(bad_schema, fields, {"schema_version": "other_v0"})
            with self.assertRaises(ValueError):
                mm.load_fields(p)

            bad_name = root / "bad_name"
            p = _write_fields_bundle(bad_name, fields, {"fields_npz": "other.npz"})
            with self.assertRaises(ValueError):
                mm.load_fields(p)

            # Pickled object NPZ (all 10 keys present) rejected by allow_pickle=False.
            pickled_dir = root / "pickled"
            pickled_dir.mkdir()
            pickled_payload = dict(fields)
            pickled_payload["ocean"] = np.array([{"a": 1}], dtype=object)
            p_obj = pickled_dir / "fields.npz"
            np.savez(str(p_obj), **pickled_payload)
            (pickled_dir / "run.json").write_text(
                json.dumps(
                    {
                        "schema_version": mm.SCHEMA_VERSION,
                        "status": "completed",
                        "fields_npz": "fields.npz",
                        "fields_npz_sha256": aux.sha256_file(p_obj),
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Object arrays cannot be loaded"):
                mm.load_fields(p_obj)

            # Non-NPZ .npy file matching SHA256 rejected cleanly.
            npy_dir = root / "not_npz"
            npy_dir.mkdir()
            p_npy = npy_dir / "fields.npz"
            with p_npy.open("wb") as handle:
                np.save(handle, np.zeros((2, 2), dtype=np.float32), allow_pickle=False)
            (npy_dir / "run.json").write_text(
                json.dumps(
                    {
                        "schema_version": mm.SCHEMA_VERSION,
                        "status": "completed",
                        "fields_npz": "fields.npz",
                        "fields_npz_sha256": aux.sha256_file(p_npy),
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Expected an NPZ archive"):
                mm.load_fields(p_npy)

            # Extra key rejected.
            extra = dict(fields)
            extra["extra"] = np.zeros(1, dtype=np.float32)
            extra_dir = root / "extra"
            extra_dir.mkdir()
            np.savez(str(extra_dir / "fields.npz"), **extra)
            (extra_dir / "run.json").write_text(
                json.dumps(
                    {
                        "schema_version": mm.SCHEMA_VERSION,
                        "status": "completed",
                        "fields_npz": "fields.npz",
                        "fields_npz_sha256": aux.sha256_file(extra_dir / "fields.npz"),
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                mm.load_fields(extra_dir / "fields.npz")

            # Wrong dtype, bad window, NaN, out-of-range rejected by validate_fields.
            bad_dtype = dict(fields)
            bad_dtype["slp"] = fields["slp"].astype(np.float32)
            with self.assertRaises(ValueError):
                mm.validate_fields(bad_dtype)

            bad_win = dict(fields)
            bad_win["window"] = fields["window"].copy()
            bad_win["window"][0, 0] = 1
            with self.assertRaises(ValueError):
                mm.validate_fields(bad_win)

            bad_nan = dict(fields)
            bad_nan["soi"] = fields["soi"].copy()
            bad_nan["soi"][5] = np.nan
            with self.assertRaises(ValueError):
                mm.validate_fields(bad_nan)

            bad_range = dict(fields)
            bad_range["olr"] = fields["olr"].copy()
            bad_range["olr"][0, 0, 0] = 500.1
            with self.assertRaises(ValueError):
                mm.validate_fields(bad_range)


@unittest.skipUnless(HAS_NUMPY and HAS_NETCDF4, "numpy and netCDF4 required")
class TestNetcdfOlrReader(unittest.TestCase):
    def test_noaa_olr_valid_and_failure_modes(self) -> None:
        req = list(range(mm.FIRST_ATM_STAMP, mm.LAST_ATM_STAMP + 1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_nc = root / "noaa-olr.mon.mean.nc"
            _write_noaa_olr_nc(good_nc, (1978, 1), (2017, 5), masked_ym=((1978, 6),))
            olr, olr5, check = mm.load_noaa_olr_fields(good_nc, req)
            self.assertEqual(olr.shape, (410, 17, 77))
            self.assertEqual(olr5.shape, (410, 9, 39))
            self.assertEqual(olr.dtype, np.float64)
            self.assertEqual(olr5.dtype, np.float64)
            self.assertGreaterEqual(check["outside_required_invalid_count"], 1)
            self.assertEqual(check["required_invalid_count"], 0)
            self.assertTrue(check["contiguous"])

            masked_req = root / "masked_req.nc"
            _write_noaa_olr_nc(masked_req, (1983, 4), (2017, 5), masked_ym=((1995, 4),))
            with self.assertRaises(ValueError):
                mm.load_noaa_olr_fields(masked_req, req)

            oor_req = root / "oor_req.nc"
            _write_noaa_olr_nc(oor_req, (1983, 4), (2017, 5), out_of_range_ym=((2001, 1),))
            with self.assertRaises(ValueError):
                mm.load_noaa_olr_fields(oor_req, req)

            bad_units = root / "bad_units.nc"
            _write_noaa_olr_nc(bad_units, (1983, 4), (2017, 5), units="K")
            with self.assertRaises(ValueError):
                mm.load_noaa_olr_fields(bad_units, req)

            bad_dims = root / "bad_dims.nc"
            _write_noaa_olr_nc(
                bad_dims, (1983, 4), (2017, 5), dims=("time", "lon", "lat")
            )
            with self.assertRaises(ValueError):
                mm.load_noaa_olr_fields(bad_dims, req)

            bad_lat = root / "bad_lat.nc"
            _write_noaa_olr_nc(bad_lat, (1983, 4), (2017, 5), flip_lat=True)
            with self.assertRaises(ValueError):
                mm.load_noaa_olr_fields(bad_lat, req)


@unittest.skipUnless(
    HAS_NUMPY and HAS_SCIPY and HAS_NETCDF4 and HAS_TORCH,
    "numpy, scipy, netCDF4, and torch required",
)
class TestEndToEndCLI(unittest.TestCase):
    def test_end_to_end_pipeline_and_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            ext_dir = data_dir / "external"
            ext_dir.mkdir(parents=True)

            skip_rows, channels, input_data, label_arr = _write_synthetic_godas(data_dir)
            slp_path = ext_dir / "hadslp2r.asc.gz"
            olr_path = ext_dir / "noaa-olr.mon.mean.nc"
            soi_path = ext_dir / "soi.long.data"

            _write_hadslp2r_gz(slp_path, (1982, 1), (2017, 5), invalid_ym=((1982, 1),))
            _write_noaa_olr_nc(olr_path, (1978, 1), (2017, 5), masked_ym=((1978, 6),))
            _write_soi_file(soi_path, 1982, 2017, sentinel_ym=((1982, 3),))
            # Deliberately omit olr.data on disk.
            audit_csv = root / "source_audit.csv"
            _write_audit_csv(
                audit_csv,
                {
                    "hadslp2r.asc.gz": aux.sha256_file(slp_path),
                    "noaa-olr.mon.mean.nc": aux.sha256_file(olr_path),
                    "soi.long.data": aux.sha256_file(soi_path),
                    "olr.data": "f" * 64,
                },
            )

            out_dir = root / "mm-fields-v1"
            rc = mm.main(
                [
                    "--data",
                    str(data_dir),
                    "--audit-csv",
                    str(audit_csv),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "fields.npz").is_file())
            self.assertTrue((out_dir / "run.json").is_file())

            # Validate loaded contents and exact GODAS year-major/month-minor flattening.
            fields = mm.load_fields(out_dir / "fields.npz")
            # Check JFM1984 (row 0, month 1) and DJF2017 (row 407, month 12).
            self.assertAlmostEqual(
                float(fields["truth"][0]), float(label_arr[skip_rows, 0, 0, 0]), places=6
            )
            self.assertAlmostEqual(
                float(fields["truth"][407]),
                float(label_arr[skip_rows + 33, 11, 0, 0]),
                places=6,
            )
            # For L=7, month 1 (k=0), input_slice is (16, 19); for month 12 (k=11), (27, 30).
            self.assertTrue(
                np.array_equal(
                    fields["ocean"][0, :, 0], input_data[channels[0]][skip_rows, 16:19]
                )
            )
            self.assertTrue(
                np.array_equal(
                    fields["ocean"][407, :, 1],
                    input_data[channels[1]][skip_rows + 33, 27:30],
                )
            )

            fold_2000 = mm.make_fold(fields, 2000)
            fold_2017 = mm.make_fold(fields, 2017)
            self.assertEqual(fold_2000["train"].size, 180)
            self.assertEqual(fold_2017["train"].size, 384)

            # Privacy checks on run.json.
            meta_text = (out_dir / "run.json").read_text(encoding="utf-8")
            self.assertNotIn(str(root), meta_text)
            self.assertNotIn(root.as_posix(), meta_text)
            meta = json.loads(meta_text)
            self.assertEqual(meta["schema_version"], mm.SCHEMA_VERSION)
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(meta["audit_csv_sha256"], aux.sha256_file(audit_csv))
            self.assertNotIn(audit_csv.name, meta["input_sha256"])
            self.assertIn("train_djf.py", meta["code_sha256"])
            self.assertFalse(meta["summary"]["olr_index_used"])
            self.assertEqual(meta["summary"]["anomalies_in_required_range"], 0)
            for forbidden in ("hostname", "username", "slurm", "python", "platform"):
                self.assertNotIn(forbidden, meta_text.lower())

            def _collect_keys(obj: object) -> set:
                found = set()
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        found.add(str(k).lower())
                        found.update(_collect_keys(v))
                elif isinstance(obj, list):
                    for item in obj:
                        found.update(_collect_keys(item))
                return found

            self.assertNotIn("os", _collect_keys(meta))

            # Re-running on existing out_dir raises FileExistsError.
            with self.assertRaises(FileExistsError):
                mm.main(
                    [
                        "--data",
                        str(data_dir),
                        "--audit-csv",
                        str(audit_csv),
                        "--out",
                        str(out_dir),
                    ]
                )

            # SHA mismatch fails before creating new out_dir.
            bad_audit = root / "bad_audit.csv"
            _write_audit_csv(
                bad_audit,
                {
                    "hadslp2r.asc.gz": "0" * 64,
                    "noaa-olr.mon.mean.nc": aux.sha256_file(olr_path),
                    "soi.long.data": aux.sha256_file(soi_path),
                },
            )
            bad_out = root / "should_not_exist"
            with self.assertRaises(ValueError):
                mm.main(
                    [
                        "--data",
                        str(data_dir),
                        "--audit-csv",
                        str(bad_audit),
                        "--out",
                        str(bad_out),
                    ]
                )
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
