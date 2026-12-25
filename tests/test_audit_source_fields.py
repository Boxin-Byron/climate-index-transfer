"""Unit tests for validation/audit_source_fields.py."""

import ast
import contextlib
import datetime
import gzip
from hashlib import sha256
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import audit_source_fields as audit  # noqa: E402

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

try:
    from scipy.io import netcdf_file

    HAS_SCIPY = True
except ImportError:
    netcdf_file = None  # type: ignore[assignment]
    HAS_SCIPY = False


def _make_gaussian_lats() -> "np.ndarray":
    nodes, _ = np.polynomial.legendre.leggauss(94)
    return np.rad2deg(np.arcsin(nodes))[::-1].astype(np.float64)


class TestPureStdlib(unittest.TestCase):
    """Tests requiring only the Python standard library (never skipped)."""

    def test_leap_years_and_days_in_month(self) -> None:
        self.assertFalse(audit.is_leap_year(1900))
        self.assertTrue(audit.is_leap_year(2000))
        self.assertTrue(audit.is_leap_year(2004))
        self.assertFalse(audit.is_leap_year(2017))
        self.assertEqual(audit.days_in_month(1900, 2), 28)
        self.assertEqual(audit.days_in_month(2000, 2), 29)
        self.assertEqual(audit.days_in_month(2004, 2), 29)
        self.assertEqual(audit.days_in_month(2017, 2), 28)
        self.assertEqual(audit.days_in_month(2017, 4), 30)
        self.assertEqual(audit.days_in_month(2017, 5), 31)
        with self.assertRaises(audit.AuditError):
            audit.days_in_month(2017, 13)

    def test_expected_calendar_and_causality(self) -> None:
        cal = audit.build_expected_calendar()
        self.assertEqual(len(cal["years"]), 408)
        self.assertEqual(len(cal["months"]), 408)
        self.assertEqual(len(cal["wind_stamps"]), 410)
        self.assertEqual(len(cal["salt_stamps"]), 410)
        self.assertEqual(cal["wind_stamps"][0], audit.ym_to_stamp(1983, 4))
        self.assertEqual(cal["wind_stamps"][-1], audit.ym_to_stamp(2017, 5))
        self.assertEqual(cal["salt_stamps"][0], audit.ym_to_stamp(1983, 3))
        self.assertEqual(cal["salt_stamps"][-1], audit.ym_to_stamp(2017, 4))
        self.assertEqual(cal["total_days"], 12480)
        span = (datetime.date(2017, 5, 31) - datetime.date(1983, 4, 1)).days + 1
        self.assertEqual(span, 12480)
        for i, t in enumerate(cal["target_stamps"]):
            o = t - 6
            w_slots = cal["window"][i]
            self.assertEqual(w_slots, (i, i + 1, i + 2))
            for s_idx, slot in enumerate(w_slots):
                self.assertEqual(cal["wind_stamps"][slot], o - 3 + s_idx)
                self.assertEqual(cal["salt_stamps"][slot], o - 4 + s_idx)
                self.assertLess(cal["salt_stamps"][slot], cal["wind_stamps"][slot])
                self.assertLess(cal["wind_stamps"][slot], o)
                self.assertLess(o, t)

    def test_sha256_sidecars_skip_partial_pass_and_failures(self) -> None:
        names = audit.expected_archive_filenames()
        self.assertEqual(len(names), 70)
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp)
            # 0 sidecars -> skipped
            res0 = audit.verify_sha256_sidecars(ext, names)
            self.assertEqual(res0, {"status": "skipped", "checked": 0, "total": 70})

            # Create all 70 mock files and sidecars (mix formats)
            for idx, name in enumerate(names):
                payload = ("mock-" + str(idx)).encode("ascii")
                (ext / name).write_bytes(payload)
                digest = sha256(payload).hexdigest()
                if idx % 3 == 0:
                    sc_text = f"{digest.upper()} *{name}\n"
                elif idx % 3 == 1:
                    sc_text = f"{digest}  subdir\\{name}\n"
                else:
                    sc_text = f"{digest}\n"
                (ext / (name + ".sha256")).write_text(sc_text, encoding="utf-8")

            res_ok = audit.verify_sha256_sidecars(ext, names)
            self.assertEqual(res_ok, {"status": "pass", "checked": 70, "total": 70})

            # Tamper one file
            first = ext / names[0]
            orig_bytes = first.read_bytes()
            first.write_bytes(orig_bytes + b"!")
            with self.assertRaises(audit.AuditError) as ctx:
                audit.verify_sha256_sidecars(ext, names)
            self.assertEqual(ctx.exception.tag, "sha256")
            self.assertEqual(ctx.exception.detail, "digest_mismatch")
            first.write_bytes(orig_bytes)

            # Filename mismatch in sidecar
            sc0 = ext / (names[0] + ".sha256")
            orig_sc0 = sc0.read_text(encoding="utf-8")
            sc0.write_text(f"{sha256(orig_bytes).hexdigest()}  other.nc\n", encoding="utf-8")
            with self.assertRaises(audit.AuditError) as ctx:
                audit.verify_sha256_sidecars(ext, names)
            self.assertEqual(ctx.exception.detail, "sidecar_filename_mismatch")

            # Malformed sidecar (2 lines)
            sc0.write_text(orig_sc0 + orig_sc0, encoding="utf-8")
            with self.assertRaises(audit.AuditError) as ctx:
                audit.verify_sha256_sidecars(ext, names)
            self.assertEqual(ctx.exception.detail, "sidecar_line_count")

            # Partial sidecar set (remove one)
            sc0.unlink()
            with self.assertRaises(audit.AuditError) as ctx:
                audit.verify_sha256_sidecars(ext, names)
            self.assertEqual(ctx.exception.detail, "incomplete_sidecar_set")

    def test_cli_defaults_explicit_and_no_repo_imports(self) -> None:
        parser = audit.build_arg_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.data, Path("data"))
        self.assertEqual(defaults.fields, Path("runs/mm-fields-v1/fields.npz"))
        self.assertEqual(defaults.physical_fields, Path("runs/physical-fields-v1/fields.npz"))

        explicit = parser.parse_args(
            ["--data", "d1", "--fields", "f1.npz", "--physical-fields", "p1.npz"]
        )
        self.assertEqual(explicit.data, Path("d1"))
        self.assertEqual(explicit.fields, Path("f1.npz"))
        self.assertEqual(explicit.physical_fields, Path("p1.npz"))

        src = (REPO_ROOT / "validation" / "audit_source_fields.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"scripts", "indices", "models", "validation"}
        stdlib = sys.stdlib_module_names if hasattr(sys, "stdlib_module_names") else None
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertNotIn(root, forbidden)
        if stdlib is not None:
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], stdlib)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split(".")[0], stdlib)

    def test_zero_leakage_error_output(self) -> None:
        marker = "SECRET_MARKER_PATH_987654"
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = audit.main(
                [
                    "--data",
                    marker,
                    "--fields",
                    marker + "/mm.npz",
                    "--physical-fields",
                    marker + "/phys.npz",
                ]
            )
        self.assertEqual(code, 1)
        self.assertNotIn(marker, out_buf.getvalue())
        self.assertNotIn(marker, err_buf.getvalue())
        self.assertIn("AUDIT_RESULT=FAIL", out_buf.getvalue())

        out_buf2 = io.StringIO()
        err_buf2 = io.StringIO()
        with contextlib.redirect_stdout(out_buf2), contextlib.redirect_stderr(err_buf2):
            code2 = audit.main(["--bad-flag", marker])
        self.assertEqual(code2, 1)
        self.assertNotIn(marker, out_buf2.getvalue())
        self.assertNotIn(marker, err_buf2.getvalue())
        self.assertIn("AUDIT_RESULT=FAIL", out_buf2.getvalue())


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestNumpyAlgorithms(unittest.TestCase):
    """Numerical tests for weights, slicing, aggregation, and validation."""

    def test_wind_lat_weights(self) -> None:
        lat = _make_gaussian_lats()
        w = audit.wind_lat_weights(lat)
        self.assertEqual(w.shape, (6,))
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertTrue(np.allclose(w, w[::-1], atol=1e-12, rtol=0.0))

        # Shifted latitudes breaking straddling at rows 44:50 must fail
        with self.assertRaises(audit.AuditError) as ctx:
            audit.wind_lat_weights(lat + 2.0)
        self.assertEqual(ctx.exception.detail, "lat_straddle_mismatch")

    def test_wind_lon_band_weights_and_80deg_equivalence(self) -> None:
        lon = np.arange(192, dtype=np.float64) * 1.875
        w_sub, w_80, starts = audit.wind_lon_band_weights(lon)
        self.assertEqual(starts, (69, 75, 80, 85, 91, 96, 101, 107))
        self.assertEqual(w_sub.shape, (8, 44))
        self.assertEqual(w_80.shape, (44,))

        p0 = np.array([1, 6, 6, 6, 6, 6, 1], dtype=np.float64) / 32.0
        p1 = np.array([5, 6, 6, 6, 6, 3], dtype=np.float64) / 32.0
        p2 = np.array([3, 6, 6, 6, 6, 5], dtype=np.float64) / 32.0
        pats = (p0, p1, p2)
        for b, st in enumerate(starts):
            pat = pats[b % 3]
            off = st - 69
            self.assertTrue(np.allclose(w_sub[b, off : off + pat.size], pat, atol=1e-14))
            self.assertAlmostEqual(float(w_sub[b].sum()), 1.0, places=14)

        self.assertAlmostEqual(float(w_80.sum()), 1.0, places=14)
        self.assertTrue(np.allclose(w_sub.mean(axis=0), w_80, atol=1e-14))

        # Non-uniform synthetic 3D field: mean of 8 bands == direct 80 deg mean
        rng = np.random.RandomState(0)
        lat = _make_gaussian_lats()
        w_lat = audit.wind_lat_weights(lat)
        field = rng.normal(loc=2.0, scale=5.0, size=(10, 6, 44))
        band_means = np.einsum("tij,i,bj->tb", field, w_lat, w_sub)
        direct_80 = np.einsum("tij,i,j->t", field, w_lat, w_80)
        self.assertLess(float(np.max(np.abs(band_means.mean(axis=1) - direct_80))), 1e-12)

    def test_hadslp2r_region_and_wrap_seam(self) -> None:
        grid_int = np.zeros((37, 72), dtype=np.int64)
        for r in range(37):
            for c in range(72):
                grid_int[r, c] = 100000 + r * 100 + c
        exp_region = (
            np.concatenate([grid_int[14:23, 54:72], grid_int[14:23, 0:21]], axis=1).astype(
                np.float64
            )
            / 100.0
        )
        # Check seam at lon=175E (col 71 -> index 17) and lon=-180 (col 0 -> index 18)
        self.assertAlmostEqual(exp_region[0, 17], (100000 + 14 * 100 + 71) / 100.0)
        self.assertAlmostEqual(exp_region[0, 18], (100000 + 14 * 100 + 0) / 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "hadslp2r.asc.gz"
            with gzip.open(str(gz_path), "wt", encoding="ascii") as fh:
                fh.write("1983 4\n")
                for r in range(37):
                    fh.write(" ".join(str(int(v)) for v in grid_int[r]) + "\n")
            cal = {"wind_stamps": [audit.ym_to_stamp(1983, 4)]}
            with mock.patch.object(audit, "N_SERIES_MONTHS", 1):
                res = audit.audit_hadslp2r(gz_path, exp_region[None, :, :], cal)
                self.assertEqual(res["months"], 1)
                self.assertEqual(res["max_abs_diff"], 0.0)

                bad = exp_region.copy()
                bad[0, 18] += 1e-6  # > 1e-8
                with self.assertRaises(audit.AuditError) as ctx:
                    audit.audit_hadslp2r(gz_path, bad[None, :, :], cal)
                self.assertEqual(ctx.exception.detail, "tolerance_exceeded")

    def test_soi_parser_and_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            soi_path = Path(tmp) / "soi.long.data"
            vals = [0.1 * (m - 6) for m in range(1, 13)]
            lines = [
                "1983 1983\n",
                "1983 " + " ".join(f"{v:.2f}" for v in vals) + "\n",
                "-99.99\n",
            ]
            soi_path.write_text("".join(lines), encoding="latin1")
            cal = {"wind_stamps": [audit.ym_to_stamp(1983, m) for m in range(1, 13)]}
            arr = np.asarray(vals, dtype=np.float64)
            res = audit.audit_soi(soi_path, arr, cal)
            self.assertEqual(res["months"], 12)
            self.assertLessEqual(res["max_abs_diff"], 1e-12)

            bad = arr.copy()
            bad[3] += 2e-8
            with self.assertRaises(audit.AuditError) as ctx:
                audit.audit_soi(soi_path, bad, cal)
            self.assertEqual(ctx.exception.detail, "tolerance_exceeded")

            # Sentinel value in required month
            vals_sent = list(vals)
            vals_sent[4] = -99.99
            soi_path.write_text(
                "1983 1983\n1983 " + " ".join(f"{v:.2f}" for v in vals_sent) + "\n-99.99\n",
                encoding="latin1",
            )
            with self.assertRaises(audit.AuditError) as ctx:
                audit.audit_soi(soi_path, arr, cal)
            self.assertEqual(ctx.exception.detail, "value_out_of_range")

    def test_olr_aggregation_invariance_boundaries_and_sin_asymmetry(self) -> None:
        # Constant field invariance
        const = np.full((19, 79), 234.5, dtype=np.float64)
        native, olr5 = audit.aggregate_olr_2p5_to_5(const)
        self.assertEqual(native.shape, (17, 77))
        self.assertEqual(olr5.shape, (9, 39))
        self.assertTrue(np.allclose(native, 234.5, atol=1e-12))
        self.assertTrue(np.allclose(olr5, 234.5, atol=1e-12))

        # Boundary-cell inclusion at 22.5N, -22.5S, 87.5E, 282.5E
        bpad = np.zeros((19, 79), dtype=np.float64)
        bpad[0, 1] = 100.0  # 22.5N, 90E (north edge of ty=20, tx=90)
        bpad[-1, -2] = 100.0  # -22.5S, 280E (south edge of ty=-20, tx=280)
        bpad[1, 0] = 100.0  # 20N, 87.5E (west edge of ty=20, tx=90)
        bpad[-2, -1] = 100.0  # -20S, 282.5E (east edge of ty=-20, tx=280)
        _, bolr5 = audit.aggregate_olr_2p5_to_5(bpad)
        self.assertGreater(bolr5[0, 0], 0.0)
        self.assertGreater(bolr5[-1, -1], 0.0)

        # Latitude sin-asymmetry check: poleward edge gets strictly smaller weight
        asym_n = np.zeros((19, 79), dtype=np.float64)
        asym_n[0, :] = 100.0  # 22.5N (poleward of 20N)
        asym_s = np.zeros((19, 79), dtype=np.float64)
        asym_s[2, :] = 100.0  # 17.5N (equatorward of 20N)
        _, on = audit.aggregate_olr_2p5_to_5(asym_n)
        _, os_ = audit.aggregate_olr_2p5_to_5(asym_s)
        self.assertLess(on[0, 0], os_[0, 0])  # at 20N, 22.5N weight < 17.5N weight

    def test_validation_rejects_masked_nan_padding_shape_dtype(self) -> None:
        masked = np.ma.array([1.0, 2.0], mask=[False, True])
        with self.assertRaises(audit.AuditError) as ctx:
            audit._as_unmasked_finite(masked, np.float64, "t")
        self.assertEqual(ctx.exception.detail, "masked_value")

        with self.assertRaises(audit.AuditError) as ctx:
            audit._as_unmasked_finite(np.array([1.0, np.nan]), np.float64, "t")
        self.assertEqual(ctx.exception.detail, "non_finite_value")

        with self.assertRaises(audit.AuditError) as ctx:
            audit._as_unmasked_finite(np.array([1.0, np.inf]), np.float64, "t")
        self.assertEqual(ctx.exception.detail, "non_finite_value")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.npz"
            np.savez(str(p), a=np.zeros((2, 3), dtype=np.float32))
            with self.assertRaises(audit.AuditError) as ctx:
                audit._load_npz_checked(p, {"a": ("float64", (2, 3))}, "t")
            self.assertEqual(ctx.exception.detail, "dtype_mismatch")
            with self.assertRaises(audit.AuditError) as ctx:
                audit._load_npz_checked(p, {"a": ("float32", (2, 4))}, "t")
            self.assertEqual(ctx.exception.detail, "shape_mismatch")
            with self.assertRaises(audit.AuditError) as ctx:
                audit._load_npz_checked(p, {"b": ("float32", (2, 3))}, "t")
            self.assertEqual(ctx.exception.detail, "unexpected_keys")

        # Full NPZ pair check with non-NaN trailing padding in wind
        cal = audit.build_expected_calendar()
        with tempfile.TemporaryDirectory() as tmp:
            mm_path = Path(tmp) / "mm.npz"
            phys_path = Path(tmp) / "phys.npz"
            np.savez_compressed(
                str(mm_path),
                ocean=np.zeros((408, 3, 2, 24, 72), dtype=np.float32),
                truth=np.zeros((408,), dtype=np.float32),
                year=np.asarray(cal["years"], dtype=np.int64),
                month=np.asarray(cal["months"], dtype=np.int64),
                stamps=np.asarray(cal["wind_stamps"], dtype=np.int64),
                window=np.asarray(cal["window"], dtype=np.int64),
                slp=np.full((410, 9, 39), 1010.0, dtype=np.float64),
                olr=np.full((410, 17, 77), 220.0, dtype=np.float64),
                olr5=np.full((410, 9, 39), 220.0, dtype=np.float64),
                soi=np.zeros((410,), dtype=np.float64),
            )
            wind = np.full((410, 31, 8), np.nan, dtype=np.float64)
            days = np.asarray(cal["days"], dtype=np.int64)
            for i, dlen in enumerate(days):
                wind[i, :dlen, :] = 1.0
            np.savez_compressed(
                str(phys_path),
                wind=wind,
                days=days,
                salt=np.full((410, 2, 11, 31), 34.0, dtype=np.float64),
                weight=np.full((410, 2, 11, 31), 0.5, dtype=np.float64),
                wind_stamps=np.asarray(cal["wind_stamps"], dtype=np.int64),
                salt_stamps=np.asarray(cal["salt_stamps"], dtype=np.int64),
                window=np.asarray(cal["window"], dtype=np.int64),
            )
            audit.load_and_validate_npz_pair(mm_path, phys_path, cal)

            # Corrupt one padding slot (1983-04 has 30 days -> slot 30 is padding)
            wind[0, 30, 0] = 0.0
            np.savez_compressed(
                str(phys_path),
                wind=wind,
                days=days,
                salt=np.full((410, 2, 11, 31), 34.0, dtype=np.float64),
                weight=np.full((410, 2, 11, 31), 0.5, dtype=np.float64),
                wind_stamps=np.asarray(cal["wind_stamps"], dtype=np.int64),
                salt_stamps=np.asarray(cal["salt_stamps"], dtype=np.int64),
                window=np.asarray(cal["window"], dtype=np.int64),
            )
            with self.assertRaises(audit.AuditError) as ctx:
                audit.load_and_validate_npz_pair(mm_path, phys_path, cal)
            self.assertEqual(ctx.exception.detail, "non_nan_wind_padding")


@unittest.skipUnless(HAS_NUMPY and HAS_NETCDF4, "numpy and netCDF4 required")
class TestNetCDF4AndZip(unittest.TestCase):
    """Tiny real NetCDF4 and in-memory ZIP integration tests."""

    def _build_en4_bytes(
        self,
        tmp_path: Path,
        year: int,
        month: int,
        mask_salt: bool = False,
    ) -> bytes:
        with nc.Dataset(str(tmp_path), "w") as ds:
            ds.createDimension("time", 1)
            ds.createDimension("depth", 42)
            ds.createDimension("lat", 173)
            ds.createDimension("lon", 360)
            vt = ds.createVariable("time", "f8", ("time",))
            vt.units = f"days since {year:04d}-{month:02d}-01 00:00:00"
            vt.calendar = "standard"
            vt[:] = [0.0]
            vd = ds.createVariable("depth", "f4", ("depth",))
            depths = np.arange(42, dtype=np.float32) * 10.0 + 5.02159
            depths[4] = 45.44776
            vd[:] = depths
            vlat = ds.createVariable("lat", "f4", ("lat",))
            vlat[:] = np.arange(-83.0, 89.1, 1.0, dtype=np.float32)
            vlon = ds.createVariable("lon", "f4", ("lon",))
            vlon[:] = np.arange(1.0, 360.1, 1.0, dtype=np.float32)

            vs = ds.createVariable("salinity", "f4", ("time", "depth", "lat", "lon"), fill_value=-9999.0)
            vs.units = "1"
            sal = np.full((1, 42, 173, 360), 34.0, dtype=np.float32)
            lat_ramp = np.arange(11, dtype=np.float32)[:, None] * 0.05
            lon_ramp = np.arange(31, dtype=np.float32)[None, :] * 0.01
            sal[0, 0, 78:89, 149:180] = 34.2 + lat_ramp + lon_ramp
            sal[0, 4, 78:89, 149:180] = 35.1 + lat_ramp + lon_ramp
            if mask_salt:
                sal[0, 0, 80, 160] = -9999.0
            vs[:] = sal

            vw = ds.createVariable(
                "salinity_observation_weights", "f4", ("time", "depth", "lat", "lon"), fill_value=-9999.0
            )
            w = np.full((1, 42, 173, 360), 0.25, dtype=np.float32)
            w[0, 4, 78:89, 149:180] = 0.75
            vw[:] = w
        return tmp_path.read_bytes()

    def test_en4_in_memory_zip_valid_mismatch_and_masked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._build_en4_bytes(Path(tmp) / "en4.nc", 1983, 3)
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as zf:
                zf.writestr("EN.4.2.2.f.analysis.g10.198303.nc", raw)
            zbuf.seek(0)
            with zipfile.ZipFile(zbuf, "r") as zf:
                mem_bytes = zf.read("EN.4.2.2.f.analysis.g10.198303.nc")

            s5, sdiff, w5, w45 = audit.extract_en4_member_arrays(mem_bytes, 1983, 3)
            self.assertEqual(s5.shape, (11, 31))
            # Check latitude reversal: row 0 is 5N (highest lat_ramp = 0.50), row 10 is -5S (0.0)
            self.assertGreater(s5[0, 0], s5[10, 0])
            # Check sign: S(45) - S(5) == +0.9
            self.assertTrue(np.allclose(sdiff, 0.9, atol=1e-5))
            self.assertTrue(np.allclose(w5, 0.25, atol=1e-6))
            self.assertTrue(np.allclose(w45, 0.75, atol=1e-6))

            # Filename-vs-time mismatch
            with self.assertRaises(audit.AuditError) as ctx:
                audit.extract_en4_member_arrays(mem_bytes, 1983, 4)
            self.assertEqual(ctx.exception.detail, "member_time_mismatch")

            # Masked salinity rejected
            raw_masked = self._build_en4_bytes(Path(tmp) / "en4m.nc", 1983, 3, mask_salt=True)
            with self.assertRaises(audit.AuditError) as ctx:
                audit.extract_en4_member_arrays(raw_masked, 1983, 3)
            self.assertEqual(ctx.exception.detail, "masked_value")

    def test_wind_year_dataset_leap_nonleap_tamper_and_mask(self) -> None:
        lat = _make_gaussian_lats()
        lon = np.arange(192, dtype=np.float64) * 1.875
        w_lat = audit.wind_lat_weights(lat)
        w_lon_sub, _, _ = audit.wind_lon_band_weights(lon)

        with tempfile.TemporaryDirectory() as tmp:
            for year, n_days in ((1984, 366), (1985, 365)):
                fpath = Path(tmp) / f"uwnd.{year}.nc"
                rng = np.random.RandomState(year)
                data = rng.uniform(-5.0, 5.0, size=(n_days, 94, 192)).astype(np.float32)
                with nc.Dataset(str(fpath), "w") as ds:
                    ds.createDimension("time", n_days)
                    ds.createDimension("lat", 94)
                    ds.createDimension("lon", 192)
                    vt = ds.createVariable("time", "f8", ("time",))
                    vt.units = f"hours since {year:04d}-01-01 00:00:00"
                    vt.calendar = "standard"
                    vt[:] = np.arange(n_days, dtype=np.float64) * 24.0
                    vlat = ds.createVariable("lat", "f8", ("lat",))
                    vlat[:] = lat
                    vlon = ds.createVariable("lon", "f8", ("lon",))
                    vlon[:] = lon
                    vu = ds.createVariable("uwnd", "f4", ("time", "lat", "lon"), fill_value=-9999.0)
                    vu.units = "m/s"
                    vu[:] = data

                phys_wind = np.full((12, 31, 8), np.nan, dtype=np.float64)
                st_map = {audit.ym_to_stamp(year, m): m - 1 for m in range(1, 13)}
                d_ptr = 0
                for m in range(1, 13):
                    mlen = audit.days_in_month(year, m)
                    sub = data[d_ptr : d_ptr + mlen, 44:50, 69:113].astype(np.float64)
                    phys_wind[m - 1, :mlen, :] = np.einsum("tij,i,bj->tb", sub, w_lat, w_lon_sub)
                    d_ptr += mlen

                with nc.Dataset(str(fpath), "r") as ds:
                    counts: dict = {}
                    d_band, d_80, cnt = audit.audit_wind_year_dataset(
                        ds, year, phys_wind, st_map, counts
                    )
                self.assertEqual(cnt, n_days)
                self.assertLessEqual(d_band, 1e-12)
                self.assertLessEqual(d_80, 1e-12)

                if year == 1984:
                    # Tamper value
                    bad_wind = phys_wind.copy()
                    bad_wind[1, 28, 0] += 1e-6  # Feb 29 leap day
                    with nc.Dataset(str(fpath), "r") as ds:
                        d_band_bad, _, _ = audit.audit_wind_year_dataset(
                            ds, year, bad_wind, st_map, {}
                        )
                    self.assertGreater(d_band_bad, audit.FLOAT64_TOL)

                    # Masked value inside equatorial band
                    mpath = Path(tmp) / "uwnd_masked.nc"
                    with nc.Dataset(str(mpath), "w") as ds:
                        ds.createDimension("time", n_days)
                        ds.createDimension("lat", 94)
                        ds.createDimension("lon", 192)
                        vt = ds.createVariable("time", "f8", ("time",))
                        vt.units = f"hours since {year:04d}-01-01 00:00:00"
                        vt.calendar = "standard"
                        vt[:] = np.arange(n_days, dtype=np.float64) * 24.0
                        ds.createVariable("lat", "f8", ("lat",))[:] = lat
                        ds.createVariable("lon", "f8", ("lon",))[:] = lon
                        vu = ds.createVariable(
                            "uwnd", "f4", ("time", "lat", "lon"), fill_value=-9999.0
                        )
                        vu.units = "m/s"
                        mdata = data.copy()
                        mdata[10, 46, 80] = -9999.0
                        vu[:] = mdata
                    with nc.Dataset(str(mpath), "r") as ds:
                        with self.assertRaises(audit.AuditError) as ctx:
                            audit.audit_wind_year_dataset(ds, year, phys_wind, st_map, {})
                    self.assertEqual(ctx.exception.detail, "masked_value")

    def test_olr_dataset_valid_and_tampered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "olr.nc"
            rng = np.random.RandomState(7)
            data = rng.uniform(180.0, 290.0, size=(2, 73, 144)).astype(np.float32)
            with nc.Dataset(str(fpath), "w") as ds:
                ds.createDimension("time", 2)
                ds.createDimension("lat", 73)
                ds.createDimension("lon", 144)
                vt = ds.createVariable("time", "f8", ("time",))
                vt.units = "days since 1983-04-01 00:00:00"
                vt.calendar = "standard"
                vt[:] = [0.0, 30.0]
                ds.createVariable("lat", "f8", ("lat",))[:] = np.arange(90.0, -90.1, -2.5)
                ds.createVariable("lon", "f8", ("lon",))[:] = np.arange(0.0, 357.6, 2.5)
                vo = ds.createVariable("olr", "f4", ("time", "lat", "lon"))
                vo.units = "W/m^2"
                vo[:] = data

            mm_olr = np.empty((2, 17, 77), dtype=np.float64)
            mm_olr5 = np.empty((2, 9, 39), dtype=np.float64)
            for t in range(2):
                mm_olr[t], mm_olr5[t] = audit.aggregate_olr_2p5_to_5(
                    data[t, 27:46, 35:114].astype(np.float64)
                )
            cal = {"wind_stamps": [audit.ym_to_stamp(1983, 4), audit.ym_to_stamp(1983, 5)]}
            with nc.Dataset(str(fpath), "r") as ds:
                res = audit.audit_olr_dataset(ds, mm_olr, mm_olr5, cal)
            self.assertEqual(res["months"], 2)
            self.assertLessEqual(res["olr_max_abs_diff"], 1e-12)
            self.assertLessEqual(res["olr5_max_abs_diff"], 1e-12)

            bad_olr5 = mm_olr5.copy()
            bad_olr5[1, 4, 20] += 5e-8
            with nc.Dataset(str(fpath), "r") as ds:
                with self.assertRaises(audit.AuditError) as ctx:
                    audit.audit_olr_dataset(ds, mm_olr, bad_olr5, cal)
            self.assertEqual(ctx.exception.detail, "tolerance_exceeded")


@unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required")
class TestSciPyNetCDF3(unittest.TestCase):
    """Tiny synthetic GODAS NetCDF3 tests."""

    def test_godas_lead7_slice_and_tamper(self) -> None:
        n_rows = 3
        rng = np.random.RandomState(11)
        sst = rng.normal(size=(n_rows, 36, 24, 72)).astype(np.float32)
        t300 = rng.normal(size=(n_rows, 36, 24, 72)).astype(np.float32)
        pr = rng.normal(size=(n_rows, 12, 1, 1)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "in.nc"
            lbl_path = Path(tmp) / "lbl.nc"
            with netcdf_file(str(in_path), "w") as ds:
                ds.createDimension("row", n_rows)
                ds.createDimension("lev", 36)
                ds.createDimension("lat", 24)
                ds.createDimension("lon", 72)
                ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
                ds.createVariable("lat", "f", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.float32)
                ds.createVariable("lon", "f", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.float32)
                ds.createVariable("sst", "f", ("row", "lev", "lat", "lon"))[:] = sst
                ds.createVariable("t300", "f", ("row", "lev", "lat", "lon"))[:] = t300

            with netcdf_file(str(lbl_path), "w") as ds:
                ds.createDimension("row", n_rows)
                ds.createDimension("lev", 12)
                ds.createDimension("lat", 1)
                ds.createDimension("lon", 1)
                ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
                ds.createVariable("pr", "f", ("row", "lev", "lat", "lon"))[:] = pr

            mm_ocean = np.empty((12, 3, 2, 24, 72), dtype=np.float32)
            mm_truth = np.empty((12,), dtype=np.float32)
            for k in range(12):
                sl = slice(16 + k, 19 + k)
                mm_ocean[k] = np.stack([sst[2, sl], t300[2, sl]], axis=1)
                mm_truth[k] = pr[2, k, 0, 0]

            with netcdf_file(str(in_path), "r", mmap=False) as in_ds:
                with netcdf_file(str(lbl_path), "r", mmap=False) as lbl_ds:
                    res = audit.audit_godas_datasets(
                        in_ds,
                        lbl_ds,
                        mm_ocean,
                        mm_truth,
                        n_rows=n_rows,
                        first_target_year=1984,
                        last_target_year=1984,
                        skip_rows=2,
                    )
            self.assertEqual(res["samples"], 12)
            self.assertEqual(res["ocean_max_abs_diff"], 0.0)
            self.assertEqual(res["truth_max_abs_diff"], 0.0)

            bad_ocean = mm_ocean.copy()
            bad_ocean[0, 0, 0, 0, 0] += np.float32(5e-6)  # > FLOAT32_TOL (1e-6)
            with netcdf_file(str(in_path), "r", mmap=False) as in_ds:
                with netcdf_file(str(lbl_path), "r", mmap=False) as lbl_ds:
                    with self.assertRaises(audit.AuditError) as ctx:
                        audit.audit_godas_datasets(
                            in_ds,
                            lbl_ds,
                            bad_ocean,
                            mm_truth,
                            n_rows=n_rows,
                            first_target_year=1984,
                            last_target_year=1984,
                            skip_rows=2,
                        )
            self.assertEqual(ctx.exception.detail, "tolerance_exceeded")

            bad_truth = mm_truth.copy()
            bad_truth[11] += np.float32(5e-6)  # > FLOAT32_TOL (1e-6)
            with netcdf_file(str(in_path), "r", mmap=False) as in_ds:
                with netcdf_file(str(lbl_path), "r", mmap=False) as lbl_ds:
                    with self.assertRaises(audit.AuditError) as ctx:
                        audit.audit_godas_datasets(
                            in_ds,
                            lbl_ds,
                            mm_ocean,
                            bad_truth,
                            n_rows=n_rows,
                            first_target_year=1984,
                            last_target_year=1984,
                            skip_rows=2,
                        )
            self.assertEqual(ctx.exception.detail, "tolerance_exceeded")


if __name__ == "__main__":
    unittest.main()
