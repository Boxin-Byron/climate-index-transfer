"""Synthetic unit tests for ocean.data (CPU-only, fast, Python 3.9 compatible)."""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Tuple
import unittest
from unittest import mock
import warnings

try:
    import numpy as np
    from scipy.io import netcdf_file
    from ocean import data as ocean_data

    HAS_SCIENTIFIC_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    netcdf_file = None  # type: ignore[assignment]
    ocean_data = None  # type: ignore[assignment]
    HAS_SCIENTIFIC_DEPS = False


def _timeline_to_blocks(timeline: "np.ndarray", rows: int) -> Tuple["np.ndarray", "np.ndarray"]:
    members = timeline.shape[0]
    ch0 = np.empty((members * rows, 36, 24, 72), dtype=np.float32)
    ch1 = np.empty((members * rows, 36, 24, 72), dtype=np.float32)
    for m in range(members):
        for r in range(rows):
            idx = m * rows + r
            ch0[idx] = timeline[m, 12 * r : 12 * r + 36, 0]
            ch1[idx] = timeline[m, 12 * r : 12 * r + 36, 1]
    return ch0, ch1


def _write_input_nc(
    path: Path,
    channels: Tuple[str, str],
    data_ch0: "np.ndarray",
    data_ch1: "np.ndarray",
    lat: Optional["np.ndarray"] = None,
    lon: Optional["np.ndarray"] = None,
    lev: Optional["np.ndarray"] = None,
    include_ch1: bool = True,
    scale_factor: Optional[float] = None,
    add_offset: Optional[float] = None,
) -> None:
    n_rec = data_ch0.shape[0]
    lat_arr = (
        np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
        if lat is None
        else np.asarray(lat, dtype=np.float32)
    )
    lon_arr = (
        np.arange(0.0, 360.0, 5.0, dtype=np.float32)
        if lon is None
        else np.asarray(lon, dtype=np.float32)
    )
    lev_arr = (
        np.arange(1.0, 37.0, 1.0, dtype=np.float32)
        if lev is None
        else np.asarray(lev, dtype=np.float32)
    )

    nc = netcdf_file(str(path), "w")
    try:
        nc.createDimension("time", n_rec)
        nc.createDimension("lev", lev_arr.shape[0])
        nc.createDimension("lat", lat_arr.shape[0])
        nc.createDimension("lon", lon_arr.shape[0])

        v_time = nc.createVariable("time", "d", ("time",))
        v_time[:] = np.arange(n_rec, dtype=np.float64)
        v_lev = nc.createVariable("lev", "f", ("lev",))
        v_lev[:] = lev_arr
        v_lat = nc.createVariable("lat", "f", ("lat",))
        v_lat[:] = lat_arr
        v_lon = nc.createVariable("lon", "f", ("lon",))
        v_lon[:] = lon_arr

        v0 = nc.createVariable(channels[0], "f", ("time", "lev", "lat", "lon"))
        v0[:] = np.asarray(data_ch0, dtype=np.float32)
        if scale_factor is not None:
            v0.scale_factor = float(scale_factor)
        if add_offset is not None:
            v0.add_offset = float(add_offset)
        if include_ch1:
            v1 = nc.createVariable(channels[1], "f", ("time", "lev", "lat", "lon"))
            v1[:] = np.asarray(data_ch1, dtype=np.float32)
    finally:
        nc.close()


def _write_label_nc(
    path: Path,
    labels: "np.ndarray",
    var_name: str = "pr",
    lev: Optional["np.ndarray"] = None,
    four_d: bool = True,
    scale_factor: Optional[float] = None,
    add_offset: Optional[float] = None,
) -> None:
    flat = np.asarray(labels, dtype=np.float32).reshape(-1, labels.shape[-1])
    n_rec = flat.shape[0]
    lev_arr = (
        np.arange(1.0, 13.0, 1.0, dtype=np.float32)
        if lev is None
        else np.asarray(lev, dtype=np.float32)
    )

    nc = netcdf_file(str(path), "w")
    try:
        nc.createDimension("time", n_rec)
        nc.createDimension("lev", lev_arr.shape[0])
        v_time = nc.createVariable("time", "d", ("time",))
        v_time[:] = np.arange(n_rec, dtype=np.float64)
        v_lev = nc.createVariable("lev", "f", ("lev",))
        v_lev[:] = lev_arr

        if four_d:
            nc.createDimension("lat", 1)
            nc.createDimension("lon", 1)
            v_lat = nc.createVariable("lat", "f", ("lat",))
            v_lat[:] = np.array([0.0], dtype=np.float32)
            v_lon = nc.createVariable("lon", "f", ("lon",))
            v_lon[:] = np.array([0.0], dtype=np.float32)
            v_pr = nc.createVariable(var_name, "f", ("time", "lev", "lat", "lon"))
            v_pr[:] = flat[:, :, None, None]
        else:
            v_pr = nc.createVariable(var_name, "f", ("time", "lev"))
            v_pr[:] = flat
        if scale_factor is not None:
            v_pr.scale_factor = float(scale_factor)
        if add_offset is not None:
            v_pr.add_offset = float(add_offset)
    finally:
        nc.close()


def _file_hashes(path: Path) -> Tuple[int, str, str]:
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest(), hashlib.md5(raw).hexdigest()


def _make_synthetic_archive(
    members: int = 1,
    rows: int = 6,
    name: str = "SYNTH",
    seed: int = 7,
) -> "ocean_data.Archive":
    rng = np.random.default_rng(seed)
    n_months = 12 * rows + 24
    fields = rng.normal(0.0, 0.5, size=(members, n_months, 2, 24, 72)).astype(np.float32)
    # Set deterministic land mask (dry cells = 0 across all months).
    fields[:, :, 0, 0, :5] = 0.0
    fields[:, :, 1, 23, :10] = 0.0
    labels = rng.normal(0.0, 1.0, size=(members, rows, 12)).astype(np.float32)
    wet = np.ascontiguousarray(np.any(fields[:, :12] != 0.0, axis=1), dtype=bool)
    lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
    lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
    return ocean_data.Archive(
        name=name,
        fields=np.ascontiguousarray(fields, dtype=np.float32),
        labels=np.ascontiguousarray(labels, dtype=np.float32),
        wet=wet,
        lat=lat,
        lon=lon,
    )


@unittest.skipUnless(HAS_SCIENTIFIC_DEPS, "numpy and scipy are required for ocean.data tests")
class TestLoadArchive(unittest.TestCase):
    def test_load_multimember_cmip5_and_single_member_soda(self) -> None:
        cmip5_spec = ocean_data.ArchiveSpec(
            name="CMIP5",
            input_file="CMIP5.input.36mon.1861_2001.nc",
            label_file="CMIP5.label.12mon.1863_2003.nc",
            channels=("sst1", "t300"),
            label_var="pr",
            members=2,
            rows=4,
            origin_year=1861,
        )
        soda_spec = ocean_data.ArchiveSpec(
            name="SODA",
            input_file="SODA.input.36mon.1871_1970.nc",
            label_file="SODA.label.12mon.1873_1972.nc",
            channels=("sst", "t300"),
            label_var="pr",
            members=1,
            rows=4,
            origin_year=1871,
        )

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            # Build 2 completely distinct members so cross-member values differ sharply.
            n_m = 12 * 4 + 24
            cmip_tl = np.zeros((2, n_m, 2, 24, 72), dtype=np.float32)
            # Member 0: channel 0 wet at (1, 1), channel 1 wet at (2, 2).
            cmip_tl[0, :, 0, 1, 1] = np.linspace(0.5, 2.5, n_m, dtype=np.float32)
            cmip_tl[0, :, 1, 2, 2] = np.linspace(-1.5, -0.5, n_m, dtype=np.float32)
            # Cell (3, 3) is zero during first 12 months, non-zero later -> must remain dry in static mask!
            cmip_tl[0, 15, 0, 3, 3] = 0.75
            # Member 1: different wet cells and opposite sign values.
            cmip_tl[1, :, 0, 4, 4] = np.linspace(-3.0, -1.0, n_m, dtype=np.float32)
            cmip_tl[1, :12, 1, 5, 5] = 0.25  # wet in first 12, zero after -> must stay wet in static mask!

            ch0, ch1 = _timeline_to_blocks(cmip_tl, rows=4)
            cmip_lbl = np.arange(2 * 4 * 12, dtype=np.float32).reshape(2, 4, 12) * 0.05 - 1.0

            _write_input_nc(data_dir / cmip5_spec.input_file, ("sst1", "t300"), ch0, ch1)
            _write_label_nc(data_dir / cmip5_spec.label_file, cmip_lbl, var_name="pr", four_d=True)

            soda_tl = np.zeros((1, n_m, 2, 24, 72), dtype=np.float32)
            soda_tl[0, :, 0, 10, 20] = 1.25
            soda_tl[0, :, 1, 11, 21] = -0.75
            s_ch0, s_ch1 = _timeline_to_blocks(soda_tl, rows=4)
            soda_lbl = np.linspace(-2.0, 2.0, 4 * 12, dtype=np.float32).reshape(1, 4, 12)
            _write_input_nc(data_dir / soda_spec.input_file, ("sst", "t300"), s_ch0, s_ch1)
            _write_label_nc(data_dir / soda_spec.label_file, soda_lbl, var_name="pr", four_d=False)

            patched = {"CMIP5": cmip5_spec, "SODA": soda_spec}
            with mock.patch.dict(ocean_data.SOURCES, patched, clear=False):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    cmip = ocean_data.load_archive(data_dir, "CMIP5")
                    soda = ocean_data.load_archive(data_dir, "SODA")

            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warns, [], f"Unexpected mmap close warnings: {runtime_warns}")

            self.assertEqual(cmip.name, "CMIP5")
            self.assertEqual(cmip.fields.shape, (2, n_m, 2, 24, 72))
            self.assertEqual(cmip.labels.shape, (2, 4, 12))
            self.assertEqual(cmip.wet.shape, (2, 2, 24, 72))
            self.assertEqual(cmip.lat.shape, (24,))
            self.assertEqual(cmip.lon.shape, (72,))

            for arr, expected_dt in (
                (cmip.fields, np.float32),
                (cmip.labels, np.float32),
                (cmip.wet, np.bool_),
                (cmip.lat, np.float32),
                (cmip.lon, np.float32),
            ):
                self.assertEqual(arr.dtype, expected_dt)
                self.assertTrue(arr.flags["C_CONTIGUOUS"])

            np.testing.assert_array_equal(cmip.fields, cmip_tl)
            np.testing.assert_array_equal(cmip.labels, cmip_lbl)

            # Static first-12-month mask per member and per channel.
            self.assertTrue(cmip.wet[0, 0, 1, 1])
            self.assertFalse(cmip.wet[0, 1, 1, 1])
            self.assertTrue(cmip.wet[0, 1, 2, 2])
            self.assertFalse(cmip.wet[0, 0, 3, 3])  # non-zero only at month 15
            self.assertTrue(cmip.wet[1, 0, 4, 4])
            self.assertFalse(cmip.wet[0, 0, 4, 4])  # member isolation
            self.assertTrue(cmip.wet[1, 1, 5, 5])  # wet in first 12, zero after

            self.assertEqual(soda.name, "SODA")
            np.testing.assert_array_equal(soda.fields, soda_tl)
            np.testing.assert_array_equal(soda.labels, soda_lbl)

    def test_load_archive_rejects_overlap_axis_shape_nan_range_and_unknown(self) -> None:
        spec = ocean_data.ArchiveSpec(
            name="SODA",
            input_file="SODA.input.36mon.1871_1970.nc",
            label_file="SODA.label.12mon.1873_1972.nc",
            channels=("sst", "t300"),
            label_var="pr",
            members=1,
            rows=3,
            origin_year=1871,
        )
        n_m = 12 * 3 + 24
        base_tl = np.zeros((1, n_m, 2, 24, 72), dtype=np.float32)
        base_tl[0, :, 0, 12, 30] = np.linspace(-1.0, 1.0, n_m, dtype=np.float32)
        base_tl[0, :, 1, 12, 30] = np.linspace(0.5, 1.5, n_m, dtype=np.float32)
        base_lbl = np.zeros((1, 3, 12), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with mock.patch.dict(ocean_data.SOURCES, {"SODA": spec}, clear=False):
                # Unknown archive name
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "UNKNOWN")

                # Missing files
                with self.assertRaises(FileNotFoundError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Overlap mismatch within member
                ch0, ch1 = _timeline_to_blocks(base_tl, rows=3)
                ch0[1, 5, 12, 30] += 0.1
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1)
                _write_label_nc(data_dir / spec.label_file, base_lbl)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Bad latitude axis
                ch0, ch1 = _timeline_to_blocks(base_tl, rows=3)
                bad_lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
                bad_lat[0] = -60.0
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1, lat=bad_lat)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Bad longitude axis
                bad_lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
                bad_lon[-1] = 360.0
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1, lon=bad_lon)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Bad input lev axis
                bad_lev = np.arange(0.0, 36.0, 1.0, dtype=np.float32)
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1, lev=bad_lev)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Bad shape (fewer records)
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0[:2], ch1[:2])
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Missing channel variable
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1, include_ch1=False)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Non-finite input field
                nan_tl = base_tl.copy()
                nan_tl[0, 10, 0, 5, 5] = np.nan
                ch0_nan, ch1_nan = _timeline_to_blocks(nan_tl, rows=3)
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0_nan, ch1_nan)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Out-of-range anomaly input field (e.g., NetCDF fill sentinel)
                hi_tl = base_tl.copy()
                hi_tl[0, 10, 1, 5, 5] = 100.5
                ch0_hi, ch1_hi = _timeline_to_blocks(hi_tl, rows=3)
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0_hi, ch1_hi)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                # Valid input, bad label lev / NaN / out-of-range
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1)
                _write_label_nc(
                    data_dir / spec.label_file,
                    base_lbl,
                    lev=np.arange(0.0, 12.0, 1.0, dtype=np.float32),
                )
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                bad_lbl = base_lbl.copy()
                bad_lbl[0, 1, 3] = np.inf
                _write_label_nc(data_dir / spec.label_file, bad_lbl)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

                bad_lbl = base_lbl.copy()
                bad_lbl[0, 1, 3] = -150.0
                _write_label_nc(data_dir / spec.label_file, bad_lbl)
                with self.assertRaises(ValueError):
                    ocean_data.load_archive(data_dir, "SODA")

    def test_load_archive_rejects_packed_vars_without_mmap_warning(self) -> None:
        spec = ocean_data.ArchiveSpec(
            name="SODA",
            input_file="SODA.input.36mon.1871_1970.nc",
            label_file="SODA.label.12mon.1873_1972.nc",
            channels=("sst", "t300"),
            label_var="pr",
            members=1,
            rows=2,
            origin_year=1871,
        )
        n_m = 12 * 2 + 24
        base_tl = np.zeros((1, n_m, 2, 24, 72), dtype=np.float32)
        base_tl[0, :, 0, 12, 30] = 0.5
        base_lbl = np.zeros((1, 2, 12), dtype=np.float32)
        ch0, ch1 = _timeline_to_blocks(base_tl, rows=2)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with mock.patch.dict(ocean_data.SOURCES, {"SODA": spec}, clear=False):
                # 1. Input variable with scale_factor != 1.0
                _write_input_nc(
                    data_dir / spec.input_file, ("sst", "t300"), ch0, ch1, scale_factor=0.5
                )
                _write_label_nc(data_dir / spec.label_file, base_lbl)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with self.assertRaises(ValueError):
                        ocean_data.load_archive(data_dir, "SODA")
                runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
                self.assertEqual(runtime_warns, [], f"Unexpected mmap close warnings: {runtime_warns}")

                # 2. Label variable with add_offset != 0.0
                _write_input_nc(data_dir / spec.input_file, ("sst", "t300"), ch0, ch1)
                _write_label_nc(data_dir / spec.label_file, base_lbl, add_offset=1.0)
                with warnings.catch_warnings(record=True) as caught_lbl:
                    warnings.simplefilter("always")
                    with self.assertRaises(ValueError):
                        ocean_data.load_archive(data_dir, "SODA")
                runtime_warns_lbl = [w for w in caught_lbl if issubclass(w.category, RuntimeWarning)]
                self.assertEqual(
                    runtime_warns_lbl, [], f"Unexpected mmap close warnings: {runtime_warns_lbl}"
                )


@unittest.skipUnless(HAS_SCIENTIFIC_DEPS, "numpy and scipy are required for ocean.data tests")
class TestMakeIssuesBatchCube(unittest.TestCase):
    def test_make_issues_boundaries_windows_sentinels_and_ordering(self) -> None:
        arch = _make_synthetic_archive(members=2, rows=6, seed=11)
        # Ensure labels outside [2, 5) are clearly non-zero to verify 0.0 sentinel off support.
        arch.labels[:, :2, :] = 9.0
        arch.labels[:, 5:, :] = -9.0

        # first=0 works for months=3, fails for months=4.
        iss0 = ocean_data.make_issues(arch, first=0, stop=6, months=3)
        self.assertEqual(iss0.origin.min(), 2)  # earliest input month = 2 - 3 + 1 = 0
        self.assertEqual(iss0.origin.max(), 12 * 6 + 22)  # 94 < 96 = 12*6+24
        self.assertEqual(int(np.count_nonzero(iss0.valid)), 2 * 6 * 12 * 22)
        with self.assertRaises(ValueError):
            ocean_data.make_issues(arch, first=0, stop=6, months=4)

        # first=2 works for months in (3, 6, 12, 24, 27) and fails for 28.
        for win in (3, 6, 12, 24, 27):
            iss = ocean_data.make_issues(arch, first=2, stop=5, months=win)
            self.assertEqual(iss.months, win)
            self.assertEqual(iss.first, 2)
            self.assertEqual(iss.stop, 5)
            n_o = 12 * (5 - 2) + 21
            self.assertEqual(iss.member.shape, (2 * n_o,))
            self.assertEqual(int(np.count_nonzero(iss.valid)), 2 * 3 * 12 * 22)

            # Check member-then-chronological ordering and uniqueness.
            np.testing.assert_array_equal(iss.member[:n_o], np.zeros(n_o, dtype=np.int64))
            np.testing.assert_array_equal(iss.member[n_o:], np.ones(n_o, dtype=np.int64))
            self.assertTrue(np.all(np.diff(iss.origin[:n_o]) == 1))
            self.assertTrue(np.all(np.diff(iss.origin[n_o:]) == 1))

            # Check exact off-support sentinels.
            off = ~iss.valid
            self.assertTrue(np.all(iss.row[off] == -1))
            self.assertTrue(np.all(iss.season[off] == -1))
            self.assertTrue(np.all(iss.y[off] == 0.0))

            # Check exact o = t + 1 - L and label values on support.
            v_i, v_l = np.nonzero(iss.valid)
            t = 24 + 12 * iss.row[v_i, v_l] + iss.season[v_i, v_l]
            lead = v_l + 2
            np.testing.assert_array_equal(iss.origin[v_i], t + 1 - lead)
            expected_y = arch.labels[iss.member[v_i], iss.row[v_i, v_l], iss.season[v_i, v_l]]
            np.testing.assert_array_equal(iss.y[v_i, v_l], expected_y)

            # All arrays C-contiguous with exact dtypes.
            for arr, dt in (
                (iss.member, np.int64),
                (iss.origin, np.int64),
                (iss.row, np.int64),
                (iss.season, np.int64),
                (iss.valid, np.bool_),
                (iss.y, np.float32),
            ):
                self.assertEqual(arr.dtype, dt)
                self.assertTrue(arr.flags["C_CONTIGUOUS"])

        with self.assertRaises(ValueError):
            ocean_data.make_issues(arch, first=2, stop=5, months=28)

        # Invalid arguments rejected.
        with self.assertRaises(TypeError):
            ocean_data.make_issues(arch, first=True, stop=5, months=3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ocean_data.make_issues(arch, first=2, stop=5.0, months=3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ocean_data.make_issues(arch, first=3, stop=3, months=3)
        with self.assertRaises(ValueError):
            ocean_data.make_issues(arch, first=2, stop=7, months=3)
        with self.assertRaises(ValueError):
            ocean_data.make_issues(arch, first=2, stop=5, months=0)

    def test_calendar_mapping_and_1997_djf_lead7(self) -> None:
        # GODAS origin_year = 1980, label row 0 = Jan 1982.
        # Target 1997 DJF = Dec 1997..Feb 1998 -> row r = 1997 - 1982 = 15, season k = 11 (Dec).
        # Lead L = 7 (lead_idx = 5) -> last input month = Jun 1997, 3-month input = Apr..Jun 1997.
        arch = _make_synthetic_archive(members=1, rows=36, name="GODAS", seed=19)
        arch.labels[0, 15, 11] = 2.45
        issues = ocean_data.make_issues(arch, first=2, stop=36, months=3)

        lead_idx = 7 - 2  # L = 7
        matches = np.nonzero(
            issues.valid[:, lead_idx]
            & (issues.row[:, lead_idx] == 15)
            & (issues.season[:, lead_idx] == 11)
        )[0]
        self.assertEqual(matches.size, 1)
        idx = int(matches[0])
        origin = int(issues.origin[idx])

        # Verify timeline month index and calendar conversion.
        self.assertEqual(origin, 209)
        origin_year = ocean_data.SOURCES["GODAS"].origin_year
        self.assertEqual(origin_year + origin // 12, 1997)
        self.assertEqual(origin % 12 + 1, 6)  # June 1997

        # Verify 3-month input window is Apr, May, Jun 1997 (months 207, 208, 209).
        window_months = [origin - 2, origin - 1, origin]
        window_cal = [(origin_year + m // 12, m % 12 + 1) for m in window_months]
        self.assertEqual(window_cal, [(1997, 4), (1997, 5), (1997, 6)])

        # Verify batch output month = 5 (0-based June) and oldest-first frames.
        bx, bmonth, _, by, bvalid = ocean_data.batch(arch, issues, np.array([idx], dtype=np.int64))
        self.assertEqual(int(bmonth[0]), 5)
        self.assertTrue(bool(bvalid[0, lead_idx]))
        self.assertAlmostEqual(float(by[0, lead_idx]), 2.45, places=6)
        np.testing.assert_array_equal(bx[0, 0], arch.fields[0, 207])
        np.testing.assert_array_equal(bx[0, 1], arch.fields[0, 208])
        np.testing.assert_array_equal(bx[0, 2], arch.fields[0, 209])

        # Verify year rollover for target 1998 JFM (r=16, k=0) at L=2 -> origin = Dec 1997 (215).
        lead2_idx = 0
        m_jfm = np.nonzero(
            issues.valid[:, lead2_idx]
            & (issues.row[:, lead2_idx] == 16)
            & (issues.season[:, lead2_idx] == 0)
        )[0]
        self.assertEqual(m_jfm.size, 1)
        o_jfm = int(issues.origin[int(m_jfm[0])])
        self.assertEqual((origin_year + o_jfm // 12, o_jfm % 12 + 1), (1997, 12))

    def test_batch_vectorized_empty_and_invalid_indices(self) -> None:
        arch = _make_synthetic_archive(members=2, rows=5, seed=23)
        issues = ocean_data.make_issues(arch, first=2, stop=5, months=6)

        sel = np.array([issues.member.shape[0] - 1, 0, 17, 0], dtype=np.int64)
        x, month, wet, y, valid = ocean_data.batch(arch, issues, sel)

        self.assertEqual(x.shape, (4, 6, 2, 24, 72))
        self.assertEqual(month.shape, (4,))
        self.assertEqual(wet.shape, (4, 2, 24, 72))
        self.assertEqual(y.shape, (4, 22))
        self.assertEqual(valid.shape, (4, 22))

        for arr, dt in (
            (x, np.float32),
            (month, np.int64),
            (wet, np.bool_),
            (y, np.float32),
            (valid, np.bool_),
        ):
            self.assertEqual(arr.dtype, dt)
            self.assertTrue(arr.flags["C_CONTIGUOUS"])

        for pos, i in enumerate(sel):
            m = int(issues.member[i])
            o = int(issues.origin[i])
            self.assertEqual(int(month[pos]), o % 12)
            np.testing.assert_array_equal(x[pos], arch.fields[m, o - 5 : o + 1])
            np.testing.assert_array_equal(wet[pos], arch.wet[m])
            np.testing.assert_array_equal(y[pos], issues.y[i])
            np.testing.assert_array_equal(valid[pos], issues.valid[i])

        # Empty indices (both ndarray and list)
        for empty_idx in (np.empty(0, dtype=np.int64), []):
            ex, em, ewet, ey, ev = ocean_data.batch(arch, issues, empty_idx)
            self.assertEqual(ex.shape, (0, 6, 2, 24, 72))
            self.assertEqual(em.shape, (0,))
            self.assertEqual(ewet.shape, (0, 2, 24, 72))
            self.assertEqual(ey.shape, (0, 22))
            self.assertEqual(ev.shape, (0, 22))
            self.assertTrue(all(a.flags["C_CONTIGUOUS"] for a in (ex, em, ewet, ey, ev)))

        # Reject bool, float, non-1D, negative, out-of-bounds.
        with self.assertRaises(TypeError):
            ocean_data.batch(arch, issues, np.array([True, False], dtype=bool))
        with self.assertRaises(TypeError):
            ocean_data.batch(arch, issues, [0, True])
        with self.assertRaises(TypeError):
            ocean_data.batch(arch, issues, np.array([0.0, 1.0], dtype=np.float64))
        with self.assertRaises(TypeError):
            ocean_data.batch(arch, issues, np.array([], dtype=np.float32))
        with self.assertRaises(ValueError):
            ocean_data.batch(arch, issues, np.array([[0, 1]], dtype=np.int64))
        with self.assertRaises(ValueError):
            ocean_data.batch(arch, issues, 0)
        with self.assertRaises(IndexError):
            ocean_data.batch(arch, issues, np.array([-1], dtype=np.int64))
        with self.assertRaises(IndexError):
            ocean_data.batch(arch, issues, np.array([issues.member.shape[0]], dtype=np.int64))

    def test_cube_roundtrip_dtypes_and_error_cases(self) -> None:
        arch = _make_synthetic_archive(members=1, rows=6, seed=31)
        issues = ocean_data.make_issues(arch, first=2, stop=6, months=3)
        n_years = 4

        # Exact round-trip on archive labels.
        y_cube = ocean_data.cube(issues, issues.y)
        self.assertEqual(y_cube.shape, (n_years, 12, 22))
        self.assertEqual(y_cube.dtype, np.float32)
        self.assertTrue(y_cube.flags["C_CONTIGUOUS"])
        expected_y_cube = np.broadcast_to(arch.labels[0, 2:6, :, None], (n_years, 12, 22))
        np.testing.assert_array_equal(y_cube, expected_y_cube)

        # Unique value per (year, season, lead) verifies exact [year, season, lead] layout.
        n_issues = issues.member.shape[0]
        encoded = np.zeros((n_issues, 22), dtype=np.int64)
        v_i, v_l = np.nonzero(issues.valid)
        yr = issues.row[v_i, v_l] - issues.first
        se = issues.season[v_i, v_l]
        encoded[v_i, v_l] = yr * 1000 + se * 100 + v_l
        expected_enc = (
            np.arange(n_years, dtype=np.int64)[:, None, None] * 1000
            + np.arange(12, dtype=np.int64)[None, :, None] * 100
            + np.arange(22, dtype=np.int64)[None, None, :]
        )
        enc_cube = ocean_data.cube(issues, encoded)
        np.testing.assert_array_equal(enc_cube, expected_enc)

        # Multi-dtype compatibility, exact dtype preservation, and exact value equality.
        for dt in (
            np.float16,
            np.float32,
            np.float64,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.bool_,
        ):
            if dt is np.bool_:
                vals = (encoded % 2 == 0).astype(dt)
                expected_vals = (expected_enc % 2 == 0).astype(dt)
            elif dt in (np.int8, np.uint8):
                vals = (encoded % 100).astype(dt)
                expected_vals = (expected_enc % 100).astype(dt)
            elif dt is np.float16:
                vals = (encoded % 512).astype(dt)
                expected_vals = (expected_enc % 512).astype(dt)
            else:
                vals = encoded.astype(dt)
                expected_vals = expected_enc.astype(dt)
            out = ocean_data.cube(issues, vals)
            self.assertEqual(out.dtype, np.dtype(dt))
            self.assertEqual(out.shape, (n_years, 12, 22))
            self.assertTrue(out.flags["C_CONTIGUOUS"])
            np.testing.assert_array_equal(out, expected_vals)

        # Reject non-integer row/season dtypes in Issues.
        for bad_row, bad_season in (
            (issues.row.astype(np.float32), issues.season),
            (issues.row.astype(bool), issues.season),
            (issues.row, issues.season.astype(np.float64)),
            (issues.row, issues.season.astype(bool)),
        ):
            bad_iss = ocean_data.Issues(
                member=issues.member,
                origin=issues.origin,
                row=bad_row,
                season=bad_season,
                valid=issues.valid,
                y=issues.y,
                first=issues.first,
                stop=issues.stop,
                months=issues.months,
            )
            with self.assertRaises(ValueError):
                ocean_data.cube(bad_iss, issues.y)

        # Reject multi-member issues.
        multi_arch = _make_synthetic_archive(members=2, rows=6, seed=37)
        multi_issues = ocean_data.make_issues(multi_arch, first=2, stop=6, months=3)
        with self.assertRaises(ValueError):
            ocean_data.cube(multi_issues, multi_issues.y)

        # Reject empty issues.
        empty_issues = ocean_data.Issues(
            member=np.empty(0, dtype=np.int64),
            origin=np.empty(0, dtype=np.int64),
            row=np.empty((0, 22), dtype=np.int64),
            season=np.empty((0, 22), dtype=np.int64),
            valid=np.empty((0, 22), dtype=bool),
            y=np.empty((0, 22), dtype=np.float32),
            first=2,
            stop=6,
            months=3,
        )
        with self.assertRaises(ValueError):
            ocean_data.cube(empty_issues, np.empty((0, 22), dtype=np.float32))

        # Reject missing target.
        missing_valid = issues.valid.copy()
        first_true = tuple(int(x[0]) for x in np.nonzero(missing_valid))
        missing_valid[first_true] = False
        missing_issues = ocean_data.Issues(
            member=issues.member,
            origin=issues.origin,
            row=issues.row,
            season=issues.season,
            valid=missing_valid,
            y=issues.y,
            first=issues.first,
            stop=issues.stop,
            months=issues.months,
        )
        with self.assertRaises(ValueError):
            ocean_data.cube(missing_issues, issues.y)

        # Reject duplicate target (duplicate row 0).
        dup_issues = ocean_data.Issues(
            member=np.concatenate([issues.member, issues.member[:1]]),
            origin=np.concatenate([issues.origin, issues.origin[:1]]),
            row=np.concatenate([issues.row, issues.row[:1]], axis=0),
            season=np.concatenate([issues.season, issues.season[:1]], axis=0),
            valid=np.concatenate([issues.valid, issues.valid[:1]], axis=0),
            y=np.concatenate([issues.y, issues.y[:1]], axis=0),
            first=issues.first,
            stop=issues.stop,
            months=issues.months,
        )
        with self.assertRaises(ValueError):
            ocean_data.cube(dup_issues, dup_issues.y)

        # Reject wrong shape.
        with self.assertRaises(ValueError):
            ocean_data.cube(issues, issues.y[:, :21])

        # Reject non-numeric/object/string dtypes.
        with self.assertRaises(TypeError):
            ocean_data.cube(issues, np.full((n_issues, 22), "x", dtype="<U1"))
        with self.assertRaises(TypeError):
            ocean_data.cube(issues, np.empty((n_issues, 22), dtype=object))


@unittest.skipUnless(HAS_SCIENTIFIC_DEPS, "numpy and scipy are required for ocean.data tests")
class TestDevChecksAndCLI(unittest.TestCase):
    def _build_synthetic_dev_env(
        self, root: Path
    ) -> Tuple[Path, Path, Path, Dict[str, "ocean_data.ArchiveSpec"], Dict[str, Tuple[str, int, int, int]]]:
        data_dir = root / "data"
        out_dir = root / "run" / "checks"
        data_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "manifest.json"

        cmip5_spec = ocean_data.ArchiveSpec(
            name="CMIP5",
            input_file="CMIP5.input.36mon.1861_2001.nc",
            label_file="CMIP5.label.12mon.1863_2003.nc",
            channels=("sst1", "t300"),
            label_var="pr",
            members=2,
            rows=6,
            origin_year=1861,
        )
        soda_spec = ocean_data.ArchiveSpec(
            name="SODA",
            input_file="SODA.input.36mon.1871_1970.nc",
            label_file="SODA.label.12mon.1873_1972.nc",
            channels=("sst", "t300"),
            label_var="pr",
            members=1,
            rows=12,
            origin_year=1871,
        )
        godas_spec = ocean_data.SOURCES["GODAS"]

        # Synthetic CMIP5 (2 members x 6 rows -> 96 months).
        cmip_n_m = 12 * cmip5_spec.rows + 24
        cmip_tl = np.zeros((2, cmip_n_m, 2, 24, 72), dtype=np.float32)
        cmip_tl[0, :, 0, 10:14, 20:25] = 0.5
        cmip_tl[0, :, 1, 10:14, 20:25] = -0.3
        cmip_tl[1, :, 0, 10:14, 20:25] = -0.4
        cmip_tl[1, :, 1, 10:14, 20:25] = 0.2
        # Deliberate later non-zero outside first-12 mask on CMIP5 member 0 sst1 at (0, 0) in 2 months.
        cmip_tl[0, 15, 0, 0, 0] = 0.75
        cmip_tl[0, 20, 0, 0, 0] = -1.25
        # Deliberate wet cell in first-12 that stays zero after month 12 on member 1 t300 at (2, 2).
        cmip_tl[1, 3, 1, 2, 2] = 0.4
        c_ch0, c_ch1 = _timeline_to_blocks(cmip_tl, rows=cmip5_spec.rows)
        cmip_lbl = np.linspace(-1.2, 1.2, 2 * 6 * 12, dtype=np.float32).reshape(2, 6, 12)
        _write_input_nc(data_dir / cmip5_spec.input_file, cmip5_spec.channels, c_ch0, c_ch1)
        _write_label_nc(data_dir / cmip5_spec.label_file, cmip_lbl, var_name="pr", four_d=True)

        # Synthetic SODA (1 member x 12 rows -> 168 months).
        soda_n_m = 12 * soda_spec.rows + 24
        soda_tl = np.zeros((1, soda_n_m, 2, 24, 72), dtype=np.float32)
        soda_tl[0, :, 0, 8:16, 30:40] = 0.6
        soda_tl[0, :, 1, 8:16, 30:40] = -0.5
        # Later non-zero outside first-12 mask on SODA t300 at (1, 1).
        soda_tl[0, 24, 1, 1, 1] = 0.9
        s_ch0, s_ch1 = _timeline_to_blocks(soda_tl, rows=soda_spec.rows)
        soda_lbl = np.linspace(-1.5, 1.5, 12 * 12, dtype=np.float32).reshape(1, 12, 12)
        _write_input_nc(data_dir / soda_spec.input_file, soda_spec.channels, s_ch0, s_ch1)
        _write_label_nc(data_dir / soda_spec.label_file, soda_lbl, var_name="pr", four_d=True)

        # Place corrupt GODAS sentinel files that MUST NEVER be opened, stat'd, or hashed.
        (data_dir / godas_spec.input_file).write_bytes(b"CORRUPT_GODAS_INPUT_DO_NOT_READ")
        (data_dir / godas_spec.label_file).write_bytes(b"CORRUPT_GODAS_LABEL_DO_NOT_READ")

        # Write verified.sha256 with mixed path prefixes (data/xxx, *data/xxx, bare) + bogus GODAS lines.
        dev_files = [
            cmip5_spec.input_file,
            cmip5_spec.label_file,
            soda_spec.input_file,
            soda_spec.label_file,
        ]
        sha_lines: List[str] = ["# Synthetic checksum manifest"]
        manifest_entries: List[Dict[str, object]] = []
        prefixes = ["data/", "*data/", "", "./data/"]
        for fname, pref in zip(dev_files, prefixes):
            size, sha_hex, md5_hex = _file_hashes(data_dir / fname)
            sha_lines.append(f"{sha_hex}  {pref}{fname}")
            manifest_entries.append({"key": fname, "size": size, "checksum": f"md5:{md5_hex}"})

        # Add bogus GODAS lines to verified.sha256 and manifest.json; dev QC must ignore them.
        sha_lines.append(f"{'0' * 64}  data/{godas_spec.input_file}")
        sha_lines.append(f"{'f' * 64} *data/{godas_spec.label_file}")
        manifest_entries.append(
            {"key": godas_spec.input_file, "size": 999999, "checksum": f"md5:{'0' * 32}"}
        )
        manifest_entries.append(
            {"key": godas_spec.label_file, "size": 999999, "checksum": f"md5:{'f' * 32}"}
        )

        (data_dir / "verified.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
        manifest_path.write_text(json.dumps({"files": manifest_entries}), encoding="utf-8")

        patched_sources = {"CMIP5": cmip5_spec, "SODA": soda_spec, "GODAS": godas_spec}
        patched_splits = {
            "CMIP5_train": ("CMIP5", 2, 6, 3),
            "SODA_dev_train": ("SODA", 2, 5, 3),
            "SODA_dev_val": ("SODA", 10, 12, 3),
            "SODA_refit": ("SODA", 2, 12, 3),
        }
        return data_dir, out_dir, manifest_path, patched_sources, patched_splits

    def test_cli_end_to_end_qc_and_zero_godas_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, out_dir, manifest_path, patched_sources, patched_splits = (
                self._build_synthetic_dev_env(root)
            )

            godas_touches: List[str] = []
            orig_open = builtins.open
            orig_path_open = Path.open
            orig_path_stat = Path.stat
            orig_nc = ocean_data.netcdf_file

            def spy_open(file: object, *args: object, **kwargs: object) -> object:
                if "godas" in str(file).lower():
                    godas_touches.append(f"builtins.open:{file}")
                return orig_open(file, *args, **kwargs)  # type: ignore[arg-type]

            def spy_path_open(self_path: Path, *args: object, **kwargs: object) -> object:
                if "godas" in str(self_path).lower():
                    godas_touches.append(f"Path.open:{self_path}")
                return orig_path_open(self_path, *args, **kwargs)

            def spy_path_stat(self_path: Path, *args: object, **kwargs: object) -> object:
                if "godas" in str(self_path).lower():
                    godas_touches.append(f"Path.stat:{self_path}")
                return orig_path_stat(self_path, *args, **kwargs)

            def spy_nc(filename: object, *args: object, **kwargs: object) -> object:
                if "godas" in str(filename).lower():
                    godas_touches.append(f"netcdf_file:{filename}")
                return orig_nc(filename, *args, **kwargs)

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(ocean_data.SOURCES, patched_sources, clear=False))
                stack.enter_context(mock.patch.dict(ocean_data.DEV_SPLITS, patched_splits, clear=True))
                stack.enter_context(mock.patch.object(builtins, "open", new=spy_open))
                stack.enter_context(mock.patch.object(Path, "open", new=spy_path_open))
                stack.enter_context(mock.patch.object(Path, "stat", new=spy_path_stat))
                stack.enter_context(mock.patch.object(ocean_data, "netcdf_file", new=spy_nc))
                rc = ocean_data.main(
                    [
                        "--data",
                        str(data_dir),
                        "--out",
                        str(out_dir),
                        "--manifest",
                        str(manifest_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(godas_touches, [], f"GODAS file was accessed: {godas_touches}")

            checks_path = out_dir / "checks.json"
            self.assertTrue(checks_path.is_file())
            raw_text = checks_path.read_text(encoding="utf-8")
            self.assertNotIn(str(root), raw_text)  # No local/personal paths leaked.
            checks = json.loads(raw_text)

            self.assertEqual(checks["status"], "ok")
            self.assertEqual(checks["checked_archives"], ["CMIP5", "SODA"])
            self.assertFalse(checks["isolation"]["godas_accessed"])
            self.assertFalse(checks["isolation"]["cross_member_stitching"])
            self.assertTrue(checks["isolation"]["strict_causality"])
            self.assertTrue(checks["isolation"]["soda_dev_train_val"]["all_windows_isolated"])
            for win in ("3", "6", "12", "24"):
                self.assertTrue(
                    checks["isolation"]["soda_dev_train_val"]["by_window_months"][win]["isolated"]
                )

            # Verify exact checksums block has ONLY the 4 dev files.
            self.assertEqual(len(checks["checksums"]), 4)
            for fname, info in checks["checksums"].items():
                self.assertNotIn("GODAS", fname)
                self.assertTrue(info["sha256_ok"])
                self.assertTrue(info["md5_ok"])
                self.assertTrue(info["size_ok"])

            # Verify 2-channel wet mask and later non-zero discrepancy summaries.
            cmip_sst = checks["archives"]["CMIP5"]["masks"]["sst"]
            self.assertEqual(cmip_sst["var"], "sst1")
            self.assertEqual(cmip_sst["later_nonzero_outside_first12_cells"], 1)
            self.assertEqual(cmip_sst["later_nonzero_outside_first12_entries"], 2)
            self.assertAlmostEqual(cmip_sst["later_nonzero_outside_first12_max_abs"], 1.25, places=6)
            self.assertEqual(cmip_sst["diff_vs_all_months_cells"], 1)

            cmip_t300 = checks["archives"]["CMIP5"]["masks"]["t300"]
            self.assertEqual(cmip_t300["var"], "t300")
            self.assertEqual(cmip_t300["first12_wet_later_all_zero_cells"], 1)
            self.assertEqual(cmip_t300["later_nonzero_outside_first12_cells"], 0)

            soda_t300 = checks["archives"]["SODA"]["masks"]["t300"]
            self.assertEqual(soda_t300["later_nonzero_outside_first12_cells"], 1)
            self.assertEqual(soda_t300["later_nonzero_outside_first12_entries"], 1)
            self.assertAlmostEqual(soda_t300["later_nonzero_outside_first12_max_abs"], 0.9, places=6)

            # Verify split counts and cube round-trip flags.
            self.assertEqual(checks["splits"]["CMIP5_train"]["valid_labels"], 2 * 4 * 12 * 22)
            self.assertIsNone(checks["splits"]["CMIP5_train"]["cube_roundtrip_ok"])
            self.assertEqual(checks["splits"]["SODA_dev_train"]["valid_labels"], 1 * 3 * 12 * 22)
            self.assertTrue(checks["splits"]["SODA_dev_train"]["cube_roundtrip_ok"])
            self.assertEqual(checks["splits"]["SODA_dev_val"]["valid_labels"], 1 * 2 * 12 * 22)
            self.assertTrue(checks["splits"]["SODA_dev_val"]["cube_roundtrip_ok"])
            self.assertEqual(checks["splits"]["SODA_refit"]["valid_labels"], 1 * 10 * 12 * 22)
            self.assertTrue(checks["splits"]["SODA_refit"]["cube_roundtrip_ok"])

    def test_checksum_and_cli_failure_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, out_dir, manifest_path, patched_sources, patched_splits = (
                self._build_synthetic_dev_env(root)
            )
            sha_path = data_dir / "verified.sha256"
            orig_sha_text = sha_path.read_text(encoding="utf-8")

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(ocean_data.SOURCES, patched_sources, clear=False))
                stack.enter_context(mock.patch.dict(ocean_data.DEV_SPLITS, patched_splits, clear=True))
                # 1. Conflicting duplicate basename in verified.sha256.
                soda_name = patched_sources["SODA"].label_file
                sha_path.write_text(
                    orig_sha_text + f"{'a' * 64}  other/{soda_name}\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    ocean_data.verify_dev_checksums(data_dir, manifest=manifest_path)

                # 2. SHA-256 mismatch -> CLI exits non-zero without writing checks.json.
                corrupted_lines = []
                for line in orig_sha_text.splitlines():
                    if soda_name in line:
                        corrupted_lines.append(f"{'b' * 64}  data/{soda_name}")
                    else:
                        corrupted_lines.append(line)
                sha_path.write_text("\n".join(corrupted_lines) + "\n", encoding="utf-8")

                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = ocean_data.main(
                        [
                            "--data",
                            str(data_dir),
                            "--out",
                            str(out_dir),
                            "--manifest",
                            str(manifest_path),
                        ]
                    )
                self.assertNotEqual(rc, 0)
                self.assertFalse((out_dir / "checks.json").exists())
                self.assertNotIn(str(root), err_buf.getvalue())

                # 3. Restore SHA-256, corrupt MD5 in manifest -> fails verify_dev_checksums.
                sha_path.write_text(orig_sha_text, encoding="utf-8")
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                for entry in manifest_data["files"]:
                    if entry["key"] == soda_name:
                        entry["checksum"] = f"md5:{'c' * 32}"
                manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    ocean_data.verify_dev_checksums(data_dir, manifest=manifest_path)

    def test_soda_isolation_leakage_and_godas_split_rejection(self) -> None:
        soda_spec = ocean_data.SOURCES["SODA"]
        # Overlapping train [2, 72) and val [73, 100) leaks for months=3..24.
        with self.assertRaises(ValueError):
            ocean_data._check_soda_isolation(soda_spec, (2, 72), (73, 100), (3, 6, 12, 24))

        # Train [2, 72) vs val [75, 100): isolated for months=3, but leaks for months=24.
        res3 = ocean_data._check_soda_isolation(soda_spec, (2, 72), (75, 100), (3,))
        self.assertTrue(res3["all_windows_isolated"])
        with self.assertRaises(ValueError):
            ocean_data._check_soda_isolation(soda_spec, (2, 72), (75, 100), (3, 6, 12, 24))

        # Explicit GODAS split passed to run_dev_checks must be rejected immediately.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            data_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                ocean_data.run_dev_checks(
                    data_dir,
                    out_dir,
                    splits={"GODAS_eval": ("GODAS", 2, 10, 3)},
                )
            self.assertFalse((out_dir / "checks.json").exists())


if __name__ == "__main__":
    unittest.main()
