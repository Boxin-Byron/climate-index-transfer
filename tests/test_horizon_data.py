"""Unit tests for scripts.horizon_data using pure synthetic NetCDF files."""

import os
from pathlib import Path
import sys
import tempfile
from typing import Dict, Optional, Tuple
import unittest
from unittest import mock

for _mod_name in ("numpy", "scipy"):
    try:
        __import__(_mod_name)
    except ModuleNotFoundError as _exc:
        if _exc.name == _mod_name:
            raise unittest.SkipTest(f"{_mod_name} is required for test_horizon_data")
        raise

import numpy as np  # noqa: E402
from scipy.io import netcdf_file  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from indices import climate_indices as ci  # noqa: E402
from scripts import horizon_data, train_grid  # noqa: E402


LAT = np.arange(-55, 61, 5, dtype=np.float32)
LON = np.arange(0, 360, 5, dtype=np.float32)
INPUT_LEV = np.arange(1, 37, dtype=np.int32)
LABEL_LEV = np.arange(1, 13, dtype=np.int32)

# Independent reference definitions of all 13 boxes (south, north, west, east).
REF_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "NINO34": (-5.0, 5.0, 190.0, 240.0),
    "EQ_T300": (-5.0, 5.0, 120.0, 280.0),
    "NPMM": (10.0, 25.0, 200.0, 240.0),
    "SPMM": (-25.0, -15.0, 250.0, 270.0),
    "IOBW": (-20.0, 20.0, 40.0, 100.0),
    "IOD_W": (-10.0, 10.0, 50.0, 70.0),
    "IOD_E": (-10.0, 0.0, 90.0, 110.0),
    "SIOD_W": (-25.0, -10.0, 65.0, 85.0),
    "SIOD_E": (-30.0, -5.0, 90.0, 120.0),
    "NTA": (5.0, 25.0, 305.0, 345.0),
    "ATL3": (-3.0, 3.0, 340.0, 360.0),
    "SASD_W": (-40.0, -30.0, 330.0, 350.0),
    "SASD_E": (-25.0, -15.0, 340.0, 360.0),
}


def _windowize(monthly_fields: np.ndarray, segment: int) -> Tuple[np.ndarray, np.ndarray]:
    """Convert [M, 12*N+24, 2, 24, 72] into stacked [M*N, 36, 24, 72] SST and T300 windows."""
    n_members = monthly_fields.shape[0]
    sst_blocks = []
    t300_blocks = []
    for m in range(n_members):
        sst_blocks.append(
            np.stack(
                [monthly_fields[m, 12 * r : 12 * r + 36, 0] for r in range(segment)],
                axis=0,
            )
        )
        t300_blocks.append(
            np.stack(
                [monthly_fields[m, 12 * r : 12 * r + 36, 1] for r in range(segment)],
                axis=0,
            )
        )
    return (
        np.concatenate(sst_blocks, axis=0).astype(np.float32),
        np.concatenate(t300_blocks, axis=0).astype(np.float32),
    )


def _write_input_nc(
    path: Path,
    sst_windows: np.ndarray,
    t300_windows: np.ndarray,
    channels: Tuple[str, str] = ("sst", "t300"),
    lev: Optional[np.ndarray] = None,
    lat: Optional[np.ndarray] = None,
    lon: Optional[np.ndarray] = None,
    omit_channel: Optional[int] = None,
) -> None:
    lev_arr = INPUT_LEV if lev is None else np.asarray(lev)
    lat_arr = LAT if lat is None else np.asarray(lat)
    lon_arr = LON if lon is None else np.asarray(lon)
    sst_arr = np.asarray(sst_windows, dtype=np.float32)
    t300_arr = np.asarray(t300_windows, dtype=np.float32)

    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("lev", len(lev_arr))
        ds.createDimension("lat", len(lat_arr))
        ds.createDimension("lon", len(lon_arr))
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = lev_arr
        v_lat = ds.createVariable("lat", "f", ("lat",))
        v_lat[:] = lat_arr
        v_lon = ds.createVariable("lon", "f", ("lon",))
        v_lon[:] = lon_arr
        del v_lev, v_lat, v_lon

        for idx, (ch_name, arr) in enumerate(((channels[0], sst_arr), (channels[1], t300_arr))):
            if omit_channel == idx:
                continue
            dims = []
            for d_i, size in enumerate(arr.shape):
                dim_name = f"c{idx}_d{d_i}"
                ds.createDimension(dim_name, size)
                dims.append(dim_name)
            v_ch = ds.createVariable(ch_name, "f", tuple(dims))
            v_ch[:] = arr
            del v_ch


def _write_label_nc(
    path: Path,
    labels: np.ndarray,
    lev: Optional[np.ndarray] = None,
    var_name: str = "pr",
) -> None:
    lev_arr = LABEL_LEV if lev is None else np.asarray(lev)
    arr = np.asarray(labels, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None, None]

    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("lev", len(lev_arr))
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = lev_arr
        del v_lev

        dims = []
        for d_i, size in enumerate(arr.shape):
            dim_name = f"p_d{d_i}"
            ds.createDimension(dim_name, size)
            dims.append(dim_name)
        v_pr = ds.createVariable(var_name, "f", tuple(dims))
        v_pr[:] = arr
        del v_pr


def _make_patched_layout(source: str, n_members: int, segment: int) -> Dict[str, object]:
    base = dict(train_grid.SOURCES[source])
    base["rows"] = n_members * segment
    base["segment"] = segment
    return base


def _reference_states(monthly_fields: np.ndarray) -> np.ndarray:
    """Independent float64 reference computation of all 10 states."""
    n_members, n_months = monthly_fields.shape[0], monthly_fields.shape[1]
    weights = {name: ci.area_weights(LAT, LON, box) for name, box in REF_BOXES.items()}
    out = np.empty((n_members, n_months, 10), dtype=np.float32)

    def box_mean(series: np.ndarray, box_name: str, mask: np.ndarray) -> np.ndarray:
        w = weights[box_name]
        use = (w > 0) & mask
        return np.average(series[:, use].astype(np.float64), axis=-1, weights=w[use])

    for m in range(n_members):
        sst_mask = np.any(monthly_fields[m, :12, 0] != 0, axis=0)
        t300_mask = np.any(monthly_fields[m, :12, 1] != 0, axis=0)
        sst = monthly_fields[m, :, 0]
        t300 = monthly_fields[m, :, 1]
        out[m, :, 0] = box_mean(sst, "NINO34", sst_mask).astype(np.float32)
        out[m, :, 1] = box_mean(t300, "EQ_T300", t300_mask).astype(np.float32)
        out[m, :, 2] = box_mean(sst, "NPMM", sst_mask).astype(np.float32)
        out[m, :, 3] = box_mean(sst, "SPMM", sst_mask).astype(np.float32)
        out[m, :, 4] = box_mean(sst, "IOBW", sst_mask).astype(np.float32)
        out[m, :, 5] = (
            box_mean(sst, "IOD_W", sst_mask) - box_mean(sst, "IOD_E", sst_mask)
        ).astype(np.float32)
        out[m, :, 6] = (
            box_mean(sst, "SIOD_W", sst_mask) - box_mean(sst, "SIOD_E", sst_mask)
        ).astype(np.float32)
        out[m, :, 7] = box_mean(sst, "NTA", sst_mask).astype(np.float32)
        out[m, :, 8] = box_mean(sst, "ATL3", sst_mask).astype(np.float32)
        out[m, :, 9] = (
            box_mean(sst, "SASD_W", sst_mask) - box_mean(sst, "SASD_E", sst_mask)
        ).astype(np.float32)
    return out


class TestLoadSource(unittest.TestCase):
    def test_load_cmip5_multi_member_layout_and_reconstruction(self):
        rng = np.random.default_rng(101)
        n_members, segment = 2, 3
        n_months = 12 * segment + 24
        monthly = rng.normal(loc=1.5, scale=0.4, size=(n_members, n_months, 2, 24, 72)).astype(
            np.float32
        )
        # Keep SST positive-biased and T300 negative-biased to verify channel order.
        monthly[:, :, 0] = np.abs(monthly[:, :, 0]) + 0.5
        monthly[:, :, 1] = -(np.abs(monthly[:, :, 1]) + 2.0)

        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = rng.normal(size=(n_members * segment, 12)).astype(np.float32)
        lay = _make_patched_layout("CMIP5", n_members, segment)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
            _write_label_nc(tmp / lay["label"], raw_labels)
            with mock.patch.dict(train_grid.SOURCES, {"CMIP5": lay}):
                fields, labels, states = horizon_data.load_source(tmp, "CMIP5")

        self.assertEqual(fields.shape, (2, 60, 2, 24, 72))
        self.assertEqual(labels.shape, (2, 3, 12))
        self.assertEqual(states.shape, (2, 60, 10))
        for arr in (fields, labels, states):
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(arr.flags.c_contiguous)

        np.testing.assert_array_equal(fields, monthly)
        for m in range(n_members):
            for r in range(segment):
                np.testing.assert_array_equal(
                    fields[m, 12 * r : 12 * r + 36, 0], sst_w[m * segment + r]
                )
                np.testing.assert_array_equal(
                    fields[m, 12 * r : 12 * r + 36, 1], t300_w[m * segment + r]
                )
                np.testing.assert_array_equal(labels[m, r], raw_labels[m * segment + r])

        np.testing.assert_allclose(states, _reference_states(monthly), atol=1e-5, rtol=1e-5)

    def test_load_single_member_soda_and_godas_including_n1(self):
        rng = np.random.default_rng(202)
        for source, segment in (("SODA", 2), ("GODAS", 1)):
            n_months = 12 * segment + 24
            monthly = (rng.normal(size=(1, n_months, 2, 24, 72)) + 1.0).astype(np.float32)
            sst_w, t300_w = _windowize(monthly, segment)
            raw_labels = rng.normal(size=(segment, 12)).astype(np.float32)
            lay = _make_patched_layout(source, 1, segment)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
                _write_label_nc(tmp / lay["label"], raw_labels)
                with mock.patch.dict(train_grid.SOURCES, {source: lay}):
                    fields, labels, states = horizon_data.load_source(tmp, source)

            self.assertEqual(fields.shape, (1, n_months, 2, 24, 72))
            self.assertEqual(labels.shape, (1, segment, 12))
            self.assertEqual(states.shape, (1, n_months, 10))
            for arr in (fields, labels, states):
                self.assertEqual(arr.dtype, np.float32)
                self.assertTrue(arr.flags.c_contiguous)
            np.testing.assert_array_equal(fields, monthly)
            np.testing.assert_array_equal(labels, raw_labels.reshape(1, segment, 12))

    def test_corrupted_overlap_sst_and_t300_raise(self):
        rng = np.random.default_rng(303)
        n_members, segment = 2, 3
        monthly = (rng.normal(size=(n_members, 12 * segment + 24, 2, 24, 72)) + 1.0).astype(
            np.float32
        )
        sst_base, t300_base = _windowize(monthly, segment)
        raw_labels = np.zeros((n_members * segment, 12), dtype=np.float32)
        lay = _make_patched_layout("CMIP5", n_members, segment)

        for corrupt_ch in ("sst", "t300"):
            sst_w = sst_base.copy()
            t300_w = t300_base.copy()
            if corrupt_ch == "sst":
                # Row 1 month 5 overlaps row 0 month 17 in member 0.
                sst_w[1, 5, 10, 20] += 0.25
            else:
                # Row 4 month 10 overlaps row 3 month 22 in member 1.
                t300_w[4, 10, 11, 35] -= 0.5

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
                _write_label_nc(tmp / lay["label"], raw_labels)
                with mock.patch.dict(train_grid.SOURCES, {"CMIP5": lay}):
                    with self.assertRaises(ValueError):
                        horizon_data.load_source(tmp, "CMIP5")

    def test_forged_member_boundary_inside_nominal_segment_raises(self):
        # Build 2 discontinuous members (2 rows each), then claim segment=4 (1 member).
        monthly = np.empty((2, 12 * 2 + 24, 2, 24, 72), dtype=np.float32)
        monthly[0] = 1.5
        monthly[1] = -2.5
        sst_w, t300_w = _windowize(monthly, segment=2)
        raw_labels = np.zeros((4, 12), dtype=np.float32)
        forged_lay = _make_patched_layout("CMIP5", n_members=1, segment=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(
                tmp / forged_lay["input"], sst_w, t300_w, channels=forged_lay["channels"]
            )
            _write_label_nc(tmp / forged_lay["label"], raw_labels)
            with mock.patch.dict(train_grid.SOURCES, {"CMIP5": forged_lay}):
                with self.assertRaises(ValueError):
                    horizon_data.load_source(tmp, "CMIP5")

    def test_distinct_members_do_not_leak_across_boundary(self):
        segment = 2
        n_months = 12 * segment + 24
        monthly = np.empty((2, n_months, 2, 24, 72), dtype=np.float32)
        monthly[0, :, 0] = 2.0
        monthly[0, :, 1] = -1.5
        monthly[1, :, 0] = -3.0
        monthly[1, :, 1] = 4.0
        # Distinct dry cells per member inside Nino3.4 (lat=0 idx 11, lon=200/205 idx 40/41).
        monthly[0, :, 0, 11, 40] = 0.0
        monthly[1, :, 0, 11, 41] = 0.0
        # Make member 0's dry cell nonzero after month 11 and ensure member 1 stays unaffected.
        monthly[0, 12:, 0, 11, 40] = 50.0
        # Vary member 1 cell (11, 40) to confirm it IS wet in member 1.
        monthly[1, :, 0, 11, 40] = 10.0

        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = np.arange(4 * 12, dtype=np.float32).reshape(4, 12) * 0.1
        lay = _make_patched_layout("CMIP5", n_members=2, segment=segment)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
            _write_label_nc(tmp / lay["label"], raw_labels)
            with mock.patch.dict(train_grid.SOURCES, {"CMIP5": lay}):
                fields, labels, states = horizon_data.load_source(tmp, "CMIP5")

        np.testing.assert_array_equal(fields[0], monthly[0])
        np.testing.assert_array_equal(fields[1], monthly[1])
        np.testing.assert_allclose(states[0, :, 0], 2.0, atol=1e-6)
        np.testing.assert_allclose(states[0, :, 1], -1.5, atol=1e-6)
        np.testing.assert_allclose(states[1, :, 1], 4.0, atol=1e-6)
        np.testing.assert_allclose(states, _reference_states(monthly), atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(labels[0], raw_labels[:2])
        np.testing.assert_array_equal(labels[1], raw_labels[2:])

    def test_source_file_isolation_no_directory_scan_no_other_files(self):
        segment = 2
        monthly = np.ones((1, 12 * segment + 24, 2, 24, 72), dtype=np.float32)
        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = np.zeros((segment, 12), dtype=np.float32)
        soda_lay = _make_patched_layout("SODA", n_members=1, segment=segment)

        opened_paths = []
        real_nc = netcdf_file

        def tracking_netcdf(filename, mode="r", mmap=None, version=1):
            opened_paths.append(Path(filename).resolve())
            return real_nc(filename, mode=mode, mmap=mmap, version=version)

        def forbid(*args, **kwargs):
            raise AssertionError("Directory scanning is forbidden in load_source")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / soda_lay["input"], sst_w, t300_w, channels=soda_lay["channels"])
            _write_label_nc(tmp / soda_lay["label"], raw_labels)
            # Place corrupted files for other sources and alternate GODAS label.
            for other in (
                train_grid.SOURCES["GODAS"]["input"],
                train_grid.SOURCES["GODAS"]["label"],
                train_grid.SOURCES["GODAS"]["label_2mv"],
                train_grid.SOURCES["CMIP5"]["input"],
                train_grid.SOURCES["CMIP5"]["label"],
            ):
                (tmp / other).write_bytes(b"CORRUPTED_NOT_NETCDF")

            with mock.patch.dict(train_grid.SOURCES, {"SODA": soda_lay}), \
                 mock.patch.object(horizon_data, "netcdf_file", side_effect=tracking_netcdf), \
                 mock.patch.object(os, "listdir", side_effect=forbid), \
                 mock.patch.object(os, "scandir", side_effect=forbid), \
                 mock.patch.object(os, "walk", side_effect=forbid), \
                 mock.patch.object(Path, "iterdir", side_effect=forbid), \
                 mock.patch.object(Path, "glob", side_effect=forbid), \
                 mock.patch.object(Path, "rglob", side_effect=forbid):
                fields, labels, states = horizon_data.load_source(tmp, "SODA")

        self.assertEqual(fields.shape, (1, 48, 2, 24, 72))
        self.assertEqual(labels.shape, (1, 2, 12))
        self.assertEqual(states.shape, (1, 48, 10))
        self.assertEqual(
            opened_paths,
            [(tmp / soda_lay["input"]).resolve(), (tmp / soda_lay["label"]).resolve()],
        )

    def test_invalid_axes_and_shapes_raise(self):
        segment = 2
        monthly = np.ones((1, 12 * segment + 24, 2, 24, 72), dtype=np.float32)
        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = np.zeros((segment, 12), dtype=np.float32)
        lay = _make_patched_layout("SODA", n_members=1, segment=segment)

        cases = [
            ("bad_lat", dict(lat=LAT + 1.0), {}),
            ("bad_lon", dict(lon=np.arange(0, 365, 5, dtype=np.float32)), {}),
            ("bad_input_lev", dict(lev=np.arange(0, 36, dtype=np.int32)), {}),
            ("missing_sst", dict(omit_channel=0), {}),
            ("missing_t300", dict(omit_channel=1), {}),
            ("bad_sst_rows", dict(sst_windows=sst_w[:1]), {}),
            ("bad_t300_shape", dict(t300_windows=t300_w[:, :35]), {}),
            ("bad_label_lev", {}, dict(lev=np.arange(1, 12, dtype=np.int32))),
            ("missing_pr", {}, dict(var_name="nino34")),
            ("bad_label_rows", {}, dict(labels=np.zeros((segment + 1, 12), dtype=np.float32))),
            ("bad_label_seasons", {}, dict(labels=np.zeros((segment, 11, 1, 1), dtype=np.float32))),
            ("bad_label_trailing", {}, dict(labels=np.zeros((segment, 12, 2, 1), dtype=np.float32))),
        ]

        for name, in_kw, lab_kw in cases:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    in_args = dict(
                        sst_windows=sst_w,
                        t300_windows=t300_w,
                        channels=lay["channels"],
                    )
                    in_args.update(in_kw)
                    lab_args = dict(labels=raw_labels)
                    lab_args.update(lab_kw)
                    _write_input_nc(tmp / lay["input"], **in_args)
                    _write_label_nc(tmp / lay["label"], **lab_args)
                    with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                        with self.assertRaises(ValueError):
                            horizon_data.load_source(tmp, "SODA")

    def test_nonfinite_and_out_of_range_values_raise(self):
        segment = 2
        monthly_base = np.ones((1, 12 * segment + 24, 2, 24, 72), dtype=np.float32)
        lay = _make_patched_layout("SODA", n_members=1, segment=segment)

        # Boundary |val| == 100.0 must succeed.
        monthly_ok = monthly_base.copy()
        monthly_ok[0, 0, 0, 11, 40] = 100.0
        monthly_ok[0, 0, 1, 11, 40] = -100.0
        sst_ok, t300_ok = _windowize(monthly_ok, segment)
        lab_ok = np.full((segment, 12), -100.0, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / lay["input"], sst_ok, t300_ok, channels=lay["channels"])
            _write_label_nc(tmp / lay["label"], lab_ok)
            with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                horizon_data.load_source(tmp, "SODA")

        bad_cases = [
            ("nan_sst", 0, np.nan, None),
            ("inf_t300", 1, np.inf, None),
            ("gt100_sst", 0, 100.25, None),
            ("lt_neg100_t300", 1, -100.25, None),
            ("nan_label", None, None, np.nan),
            ("neginf_label", None, None, -np.inf),
            ("gt100_label", None, None, 100.5),
        ]
        for name, ch, field_val, lab_val in bad_cases:
            with self.subTest(case=name):
                monthly = monthly_base.copy()
                if ch is not None:
                    monthly[0, 3, ch, 11, 40] = field_val
                sst_w, t300_w = _windowize(monthly, segment)
                labels = np.zeros((segment, 12), dtype=np.float32)
                if lab_val is not None:
                    labels[0, 5] = lab_val
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
                    _write_label_nc(tmp / lay["label"], labels)
                    with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                        with self.assertRaises(ValueError):
                            horizon_data.load_source(tmp, "SODA")

    def test_invalid_source_and_layout_raise(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(ValueError):
                horizon_data.load_source(tmp, "UNKNOWN")
            with self.assertRaises(ValueError):
                horizon_data.load_source(tmp, 123)  # type: ignore[arg-type]

            base = dict(train_grid.SOURCES["SODA"])
            bad_layouts = [
                dict(base, rows=5, segment=2),
                dict(base, rows=0, segment=2),
                dict(base, rows=4, segment=0),
                dict(base, rows=-4, segment=2),
                dict(base, rows=True, segment=1),
                dict(base, rows=2, segment=True),
                dict(base, channels=("sst",)),
                dict(base, channels=("sst", "t300", "extra")),
                dict(base, channels="sst"),
            ]
            for bad in bad_layouts:
                with mock.patch.dict(train_grid.SOURCES, {"SODA": bad}):
                    with self.assertRaises(ValueError):
                        horizon_data.load_source(tmp, "SODA")

    def test_all_10_states_area_weights_dipoles_and_channel_separation(self):
        segment = 1
        n_months = 36
        lat_grid = LAT[:, None].astype(np.float64)
        lon_grid = LON[None, :].astype(np.float64)
        t_axis = np.arange(n_months, dtype=np.float64)[:, None, None]

        # Spatially varying non-zero fields with latitude gradient and curvature
        # so spherical area weights differ measurably from unweighted arithmetic means.
        sst = (
            1.5
            + 0.08 * lat_grid
            + 0.01 * (lat_grid ** 2)
            + 2.0 * np.cos(np.deg2rad(lon_grid))
            + 0.05 * t_axis
        ).astype(np.float32)
        t300 = (
            -1.0
            + 0.05 * lat_grid
            + 0.6 * np.sin(np.deg2rad(lon_grid))
            - 0.03 * t_axis
        ).astype(np.float32)

        monthly = np.stack([sst, t300], axis=1)[None, ...]  # [1, 36, 2, 24, 72]
        lay = _make_patched_layout("SODA", 1, segment)
        raw_labels = np.zeros((1, 12), dtype=np.float32)

        def run_load(arr: np.ndarray) -> np.ndarray:
            sst_w, t300_w = _windowize(arr, segment)
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
                _write_label_nc(tmp / lay["label"], raw_labels)
                with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                    _, _, st = horizon_data.load_source(tmp, "SODA")
            return st

        states = run_load(monthly)
        ref = _reference_states(monthly)
        np.testing.assert_allclose(states, ref, atol=1e-5, rtol=1e-5)

        # Verify spherical area weighting differs clearly from unweighted mean on IOBW (-20..20).
        iobw_w = ci.area_weights(LAT, LON, REF_BOXES["IOBW"])
        unweighted_iobw = sst[0, iobw_w > 0].mean()
        self.assertGreater(abs(float(states[0, 0, 4]) - float(unweighted_iobw)), 0.2)

        # Verify Greenwich-wrapping cells (lon=0, index 0) enter ATL3 (+sign) and SASD_E (-sign).
        monthly_gw = monthly.copy()
        monthly_gw[0, :, 0, 11, 0] += 10.0  # lat=0, lon=0 -> ATL3
        monthly_gw[0, :, 0, 7, 0] += 10.0   # lat=-20, lon=0 -> SASD_E
        states_gw = run_load(monthly_gw)
        w_atl3 = ci.area_weights(LAT, LON, REF_BOXES["ATL3"])
        w_sasd_e = ci.area_weights(LAT, LON, REF_BOXES["SASD_E"])
        np.testing.assert_allclose(
            states_gw[0, :, 8] - states[0, :, 8],
            10.0 * w_atl3[11, 0] / w_atl3.sum(),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            states_gw[0, :, 9] - states[0, :, 9],
            -10.0 * w_sasd_e[7, 0] / w_sasd_e.sum(),
            atol=1e-5,
        )

        # Verify dipole signs explicitly (West=+3, East=+1 => West - East = +2).
        for idx, w_key, e_key in (
            (5, "IOD_W", "IOD_E"),
            (6, "SIOD_W", "SIOD_E"),
            (9, "SASD_W", "SASD_E"),
        ):
            dip = np.ones_like(monthly)
            dip[0, :, 0, ci.area_weights(LAT, LON, REF_BOXES[w_key]) > 0] = 3.0
            dip[0, :, 0, ci.area_weights(LAT, LON, REF_BOXES[e_key]) > 0] = 1.0
            st_dip = run_load(dip)
            np.testing.assert_allclose(st_dip[0, :, idx], 2.0, atol=1e-5)

        # Verify strict channel separation: T300 affects ONLY index 1; SST affects ONLY 0 and 2..9.
        monthly_t300 = monthly.copy()
        monthly_t300[:, :, 1] += 5.0
        st_t300 = run_load(monthly_t300)
        np.testing.assert_allclose(st_t300[:, :, 1] - states[:, :, 1], 5.0, atol=1e-5)
        for idx in (0, 2, 3, 4, 5, 6, 7, 8, 9):
            np.testing.assert_array_equal(st_t300[:, :, idx], states[:, :, idx])

        monthly_sst = monthly.copy()
        monthly_sst[:, :, 0] *= 2.0
        st_sst = run_load(monthly_sst)
        np.testing.assert_array_equal(st_sst[:, :, 1], states[:, :, 1])
        for idx in (0, 2, 3, 4, 5, 6, 7, 8, 9):
            np.testing.assert_allclose(st_sst[:, :, idx], 2.0 * states[:, :, idx], atol=1e-5)
            self.assertGreater(float(np.max(np.abs(st_sst[:, :, idx] - states[:, :, idx]))), 0.1)

    def test_static_wet_mask_keeps_zero_months_and_excludes_dry_cells(self):
        segment = 2
        n_months = 12 * segment + 24
        monthly = np.full((1, n_months, 2, 24, 72), 2.0, dtype=np.float32)

        # Inside both NINO34 and EQ_T300: lat=0 (idx 11), lon=200 (idx 40), lon=205 (idx 41).
        # Cell A (11, 40): non-zero ONLY in month 5 (within first 12 months) -> wet everywhere.
        monthly[0, :, :, 11, 40] = 0.0
        monthly[0, 5, :, 11, 40] = 2.0
        # Cell B (11, 41): 0.0 in all months -> dry everywhere.
        monthly[0, :, :, 11, 41] = 0.0

        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = np.zeros((segment, 12), dtype=np.float32)
        lay = _make_patched_layout("SODA", 1, segment)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
            _write_label_nc(tmp / lay["label"], raw_labels)
            with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                _, _, states = horizon_data.load_source(tmp, "SODA")

        for state_idx, box_key in ((0, "NINO34"), (1, "EQ_T300")):
            w = ci.area_weights(LAT, LON, REF_BOXES[box_key])
            mask = np.ones((24, 72), dtype=bool)
            mask[11, 41] = False  # Cell B excluded, Cell A kept
            wet_sum = w[mask & (w > 0)].sum()
            expected_zero_month = 2.0 * (wet_sum - w[11, 40]) / wet_sum

            # Month 5: every wet cell is 2.0 (dry cell B must NOT dilute the mean).
            np.testing.assert_allclose(states[0, 5, state_idx], 2.0, atol=1e-6)
            # Months != 5: wet cell A is 0.0 and MUST remain included in the average.
            np.testing.assert_allclose(states[0, 0, state_idx], expected_zero_month, atol=1e-6)
            np.testing.assert_allclose(states[0, 20, state_idx], expected_zero_month, atol=1e-6)
            self.assertLess(float(states[0, 20, state_idx]), 2.0)

    def test_independent_masks_per_member_and_per_channel(self):
        segment = 1
        n_months = 36
        monthly = np.full((2, n_months, 2, 24, 72), 2.0, dtype=np.float32)
        # Member 0: cell (11, 40) dry in SST, wet-but-0-after-m0 in T300.
        monthly[0, :, 0, 11, 40] = 0.0
        monthly[0, 1:, 1, 11, 40] = 0.0
        # Member 1: cell (11, 40) wet-but-0-after-m0 in SST, dry in T300.
        monthly[1, 1:, 0, 11, 40] = 0.0
        monthly[1, :, 1, 11, 40] = 0.0

        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = np.zeros((2 * segment, 12), dtype=np.float32)
        lay = _make_patched_layout("CMIP5", 2, segment)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
            _write_label_nc(tmp / lay["label"], raw_labels)
            with mock.patch.dict(train_grid.SOURCES, {"CMIP5": lay}):
                _, _, states = horizon_data.load_source(tmp, "CMIP5")

        # Member 0 SST dry -> 2.0; Member 0 T300 wet with 0 -> < 2.0.
        np.testing.assert_allclose(states[0, 10, 0], 2.0, atol=1e-6)
        self.assertLess(float(states[0, 10, 1]), 2.0)
        # Member 1 SST wet with 0 -> < 2.0; Member 1 T300 dry -> 2.0.
        self.assertLess(float(states[1, 10, 0]), 2.0)
        np.testing.assert_allclose(states[1, 10, 1], 2.0, atol=1e-6)

    def test_empty_wet_box_raises_for_every_box(self):
        segment = 1
        n_months = 36
        lay = _make_patched_layout("SODA", 1, segment)
        raw_labels = np.zeros((1, 12), dtype=np.float32)

        for box_name, box in REF_BOXES.items():
            with self.subTest(box=box_name):
                monthly = np.ones((1, n_months, 2, 24, 72), dtype=np.float32)
                ch = 1 if box_name == "EQ_T300" else 0
                in_box = ci.area_weights(LAT, LON, box) > 0
                # Dry throughout months 0..11; non-zero in months 12..35 must NOT rescue it.
                monthly[0, :12, ch, in_box] = 0.0
                monthly[0, 12:, ch, in_box] = 5.0
                sst_w, t300_w = _windowize(monthly, segment)

                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
                    _write_label_nc(tmp / lay["label"], raw_labels)
                    with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                        with self.assertRaises(ValueError):
                            horizon_data.load_source(tmp, "SODA")

    def test_causal_12_month_mask_no_future_leakage(self):
        segment = 2
        n_months = 12 * segment + 24
        base = np.full((1, n_months, 2, 24, 72), 1.5, dtype=np.float32)
        # Dry cell inside SST NINO34 (11, 40) and dry cell inside T300 EQ_T300 (11, 30).
        base[0, :, 0, 11, 40] = 0.0
        base[0, :, 1, 11, 30] = 0.0

        future_nonzero = base.copy()
        future_nonzero[0, 12:, 0, 11, 40] = 25.0
        future_nonzero[0, 12:, 1, 11, 30] = -25.0

        lay = _make_patched_layout("SODA", 1, segment)
        raw_labels = np.zeros((segment, 12), dtype=np.float32)

        def load_states(arr: np.ndarray) -> np.ndarray:
            sst_w, t300_w = _windowize(arr, segment)
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
                _write_label_nc(tmp / lay["label"], raw_labels)
                with mock.patch.dict(train_grid.SOURCES, {"SODA": lay}):
                    _, _, st = horizon_data.load_source(tmp, "SODA")
            return st

        states_base = load_states(base)
        states_future = load_states(future_nonzero)
        np.testing.assert_array_equal(states_future, states_base)


class TestIssueIndex(unittest.TestCase):
    def test_dtypes_contiguity_ordering_and_dedup(self):
        member, origin, row, month, valid = horizon_data.issue_index(3, 5, 1, 4)
        n_expected = 3 * (12 * (4 - 1) + 21)
        self.assertEqual(member.shape, (n_expected,))
        self.assertEqual(origin.shape, (n_expected,))
        self.assertEqual(row.shape, (n_expected, 22))
        self.assertEqual(month.shape, (n_expected, 22))
        self.assertEqual(valid.shape, (n_expected, 22))

        for arr in (member, origin, row, month):
            self.assertEqual(arr.dtype, np.int64)
            self.assertTrue(arr.flags.c_contiguous)
        self.assertEqual(valid.dtype, np.bool_)
        self.assertTrue(valid.flags.c_contiguous)

        pairs = list(zip(member.tolist(), origin.tolist()))
        self.assertEqual(pairs, sorted(pairs))
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_lead_endpoints_and_oob_zero_fill(self):
        member, origin, row, month, valid = horizon_data.issue_index(2, 3, 0, 2)
        n_per_member = 12 * 2 + 21  # 45
        self.assertEqual(len(member), 2 * n_per_member)

        # Member 0 earliest origin == 2: only j=21 (L=23) valid -> (row=0, month=0).
        self.assertEqual(int(member[0]), 0)
        self.assertEqual(int(origin[0]), 2)
        self.assertFalse(bool(valid[0, :21].any()))
        self.assertTrue(bool(valid[0, 21]))
        self.assertEqual((int(row[0, 21]), int(month[0, 21])), (0, 0))
        self.assertTrue(bool((row[0, :21] == 0).all()))
        self.assertTrue(bool((month[0, :21] == 0).all()))

        # Member 0 latest origin == 12*2 + 22 = 46: only j=0 (L=2) valid -> (row=1, month=11).
        last_m0 = n_per_member - 1
        self.assertEqual(int(member[last_m0]), 0)
        self.assertEqual(int(origin[last_m0]), 46)
        self.assertTrue(bool(valid[last_m0, 0]))
        self.assertFalse(bool(valid[last_m0, 1:].any()))
        self.assertEqual((int(row[last_m0, 0]), int(month[last_m0, 0])), (1, 11))
        self.assertTrue(bool((row[last_m0, 1:] == 0).all()))
        self.assertTrue(bool((month[last_m0, 1:] == 0).all()))

        # Every out-of-bounds cell across the entire table must be zero-filled.
        self.assertTrue(bool((row[~valid] == 0).all()))
        self.assertTrue(bool((month[~valid] == 0).all()))

        # Non-zero first and strict stop < n_rows: verify both lower (<first) and upper (>=stop) OOB.
        _, origin2, row2, month2, valid2 = horizon_data.issue_index(1, 4, 1, 3)
        self.assertEqual(int(origin2[0]), 14)
        self.assertEqual(int(origin2[-1]), 58)
        self.assertEqual(int(row2[valid2].min()), 1)
        self.assertEqual(int(row2[valid2].max()), 2)
        self.assertTrue(bool((row2[~valid2] == 0).all()))
        self.assertTrue(bool((month2[~valid2] == 0).all()))

    def test_issue_index_never_crosses_members(self):
        n_members, n_rows = 3, 4
        member, origin, row, month, valid = horizon_data.issue_index(n_members, n_rows, 0, n_rows)
        self.assertGreaterEqual(int(origin.min()), 2)
        self.assertLess(int(origin.max()), 12 * n_rows + 24)
        for m in range(n_members):
            sel = member == m
            self.assertEqual(int(valid[sel].sum()), n_rows * 12 * 22)
            self.assertGreaterEqual(int(row[sel][valid[sel]].min()), 0)
            self.assertLess(int(row[sel][valid[sel]].max()), n_rows)
            self.assertGreaterEqual(int(month[sel][valid[sel]].min()), 0)
            self.assertLess(int(month[sel][valid[sel]].max()), 12)

    def test_bijection_with_train_grid_window_spec(self):
        rng = np.random.default_rng(404)
        n_members, segment = 2, 3
        n_months = 12 * segment + 24
        monthly = (rng.normal(size=(n_members, n_months, 2, 24, 72)) + 1.0).astype(np.float32)
        sst_w, t300_w = _windowize(monthly, segment)
        raw_labels = rng.normal(size=(n_members * segment, 12)).astype(np.float32)
        lay = _make_patched_layout("CMIP5", n_members, segment)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_input_nc(tmp / lay["input"], sst_w, t300_w, channels=lay["channels"])
            _write_label_nc(tmp / lay["label"], raw_labels)
            with mock.patch.dict(train_grid.SOURCES, {"CMIP5": lay}):
                fields, labels, _ = horizon_data.load_source(tmp, "CMIP5")

        for first, stop in ((0, segment), (1, segment)):
            with self.subTest(first=first, stop=stop):
                member, origin, row, month, valid = horizon_data.issue_index(
                    n_members, segment, first, stop
                )
                expected_count = n_members * (stop - first) * 12 * 22
                self.assertEqual(int(valid.sum()), expected_count)

                seen = set()
                for i in range(len(member)):
                    m = int(member[i])
                    o = int(origin[i])
                    self.assertGreaterEqual(o, 2)
                    self.assertLess(o, n_months)
                    for j in range(22):
                        if not valid[i, j]:
                            self.assertEqual(int(row[i, j]), 0)
                            self.assertEqual(int(month[i, j]), 0)
                            continue
                        r = int(row[i, j])
                        k = int(month[i, j])
                        lead = j + 2
                        key = (m, r, k, lead)
                        self.assertNotIn(key, seen)
                        seen.add(key)

                        spec = train_grid.window_spec(lead, k + 1)
                        s0, s1 = spec["input_slice"]
                        self.assertEqual(o - 2, 12 * r + s0)
                        self.assertEqual(o + 1, 12 * r + s1)
                        np.testing.assert_array_equal(
                            fields[m, o - 2 : o + 1, 0],
                            sst_w[m * segment + r, s0:s1],
                        )
                        np.testing.assert_array_equal(
                            fields[m, o - 2 : o + 1, 1],
                            t300_w[m * segment + r, s0:s1],
                        )
                        self.assertEqual(
                            float(labels[m, r, k]),
                            float(raw_labels[m * segment + r, spec["label_column"]]),
                        )

                expected_keys = {
                    (m, r, k, lead)
                    for m in range(n_members)
                    for r in range(first, stop)
                    for k in range(12)
                    for lead in range(2, 24)
                }
                self.assertEqual(seen, expected_keys)

    def test_godas_canonical_issue_index(self):
        member, origin, row, month, valid = horizon_data.issue_index(1, 36, 2, 36)
        self.assertEqual(member.shape, (429,))
        self.assertEqual(origin.shape, (429,))
        self.assertEqual(row.shape, (429, 22))
        self.assertEqual(month.shape, (429, 22))
        self.assertEqual(valid.shape, (429, 22))
        self.assertTrue(bool((member == 0).all()))
        self.assertEqual(int(origin[0]), 26)
        self.assertEqual(int(origin[-1]), 454)
        self.assertGreaterEqual(int(origin.min()), 12)
        self.assertEqual(int(valid.sum()), 8976)
        self.assertEqual(int(row[valid].min()), 2)
        self.assertEqual(int(row[valid].max()), 35)
        self.assertTrue(bool((row[~valid] == 0).all()))
        self.assertTrue(bool((month[~valid] == 0).all()))

    def test_invalid_arguments_raise(self):
        bad_calls = [
            (0, 10, 0, 10),
            (-1, 10, 0, 10),
            (1, 0, 0, 0),
            (1, -5, 0, 1),
            (1, 10, -1, 5),
            (1, 10, 5, 5),
            (1, 10, 6, 5),
            (1, 10, 0, 11),
            (True, 10, 0, 5),
            (1, True, 0, 1),
            (1, 10, False, 5),
            (1, 10, 0, True),
            (1.0, 10, 0, 5),
            (1, 10.0, 0, 5),
            (1, 10, 0.0, 5),
            (1, 10, 0, 5.0),
        ]
        for args in bad_calls:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    horizon_data.issue_index(*args)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
