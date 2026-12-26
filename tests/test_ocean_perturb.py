"""Synthetic unit tests for ocean.perturb (no real data, no network)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    if torch is not None:
        import ocean.models as ocean_models
    else:
        ocean_models = None  # type: ignore[assignment]
except ImportError:
    ocean_models = None  # type: ignore[assignment]

import ocean.perturb as perturb


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


if np is not None:

    @dataclass(frozen=True)
    class _SyntheticArchive:
        name: str
        fields: np.ndarray
        labels: np.ndarray
        wet: np.ndarray
        lat: np.ndarray
        lon: np.ndarray

    @dataclass(frozen=True)
    class _SyntheticIssues:
        member: np.ndarray
        origin: np.ndarray
        row: np.ndarray
        season: np.ndarray
        valid: np.ndarray
        y: np.ndarray
        first: int
        stop: int
        months: int

    def _make_synthetic_grid() -> Tuple[np.ndarray, np.ndarray]:
        lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
        lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
        return lat, lon

    def _make_synthetic_wet(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        wet = np.ones((1, 2, lat.size, lon.size), dtype=bool)
        # Put realistic land/dry blocks including inside H, S0, Indian, Atlantic,
        # plus channel-specific wet differences (wet in SSTa, dry in T300a and vice versa).
        wet[0, :, 0, :] = False  # southern edge dry
        wet[0, :, -1, :10] = False
        # Dry cells inside H box (lat -5..5 -> indices 10,11,12; lon 120..280 -> 24..56)
        wet[0, :, 10, 24] = False  # 5S, 120E dry in both
        wet[0, 1, 12, 30] = False  # 5N, 150E dry in T300a only
        wet[0, 0, 11, 42] = False  # 0N, 210E dry in SSTa only (inside S0)
        wet[0, :, 11, 56] = False  # 0N, 280E dry in both
        # Dry cells inside Indian box (lat -20..20 -> 7..15; lon 40..110 -> 8..22)
        wet[0, :, 7, 8] = False
        wet[0, 1, 13, 15] = False
        # Dry cells inside Atlantic box (lat -20..20 -> 7..15; lon 305..345 -> 61..69)
        wet[0, :, 8, 62] = False
        wet[0, 0, 14, 68] = False
        return wet

    def _make_synthetic_issues(
        archive: _SyntheticArchive,
        first: int = 2,
        stop: int = 36,
        months: int = 3,
    ) -> _SyntheticIssues:
        leads = np.arange(2, 24, dtype=np.int64)
        o_min = 12 * first + 2
        o_max = 12 * stop + 22
        origins = np.arange(o_min, o_max + 1, dtype=np.int64)
        n_o = origins.shape[0]

        t_grid = origins[:, None] + leads[None, :] - 1
        offset = t_grid - 24
        r_raw = offset // 12
        k_raw = offset % 12
        valid = (r_raw >= first) & (r_raw < stop)
        row = np.where(valid, r_raw, -1).astype(np.int64)
        season = np.where(valid, k_raw, -1).astype(np.int64)
        member = np.zeros((n_o,), dtype=np.int64)

        y = np.zeros((n_o, 22), dtype=np.float32)
        y[valid] = archive.labels[0, row[valid], season[valid]]
        return _SyntheticIssues(
            member=member,
            origin=origins,
            row=row,
            season=season,
            valid=valid,
            y=y,
            first=first,
            stop=stop,
            months=months,
        )

    def _synthetic_batch(
        archive: _SyntheticArchive,
        issues: _SyntheticIssues,
        indices: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = np.ascontiguousarray(indices, dtype=np.int64)
        m = issues.member[idx]
        o = issues.origin[idx]
        offsets = np.arange(-issues.months + 1, 1, dtype=np.int64)
        t_idx = o[:, None] + offsets[None, :]
        x = np.ascontiguousarray(archive.fields[m[:, None], t_idx], dtype=np.float32)
        month = np.ascontiguousarray(o % 12, dtype=np.int64)
        wet = np.ascontiguousarray(archive.wet[m], dtype=bool)
        y = np.ascontiguousarray(issues.y[idx], dtype=np.float32)
        valid = np.ascontiguousarray(issues.valid[idx], dtype=bool)
        return x, month, wet, y, valid

    def _synthetic_cube(issues: _SyntheticIssues, values: Any) -> np.ndarray:
        arr = np.asarray(values)
        n_years = issues.stop - issues.first
        issue_idx, lead_idx = np.nonzero(issues.valid)
        years = issues.row[issue_idx, lead_idx] - issues.first
        seasons = issues.season[issue_idx, lead_idx]
        out = np.empty((n_years, 12, 22), dtype=arr.dtype, order="C")
        out[years, seasons, lead_idx] = arr[issue_idx, lead_idx]
        return out

    def _make_synthetic_archive(seed: int = 1234) -> _SyntheticArchive:
        rng = np.random.default_rng(seed)
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        fields = rng.normal(0.0, 0.8, size=(1, 456, 2, 24, 72)).astype(np.float32)
        fields = np.where(wet[:, None, :, :, :], fields, np.float32(0.0))
        labels = rng.normal(0.0, 1.0, size=(1, 36, 12)).astype(np.float32)
        return _SyntheticArchive(
            name="GODAS",
            fields=np.ascontiguousarray(fields, dtype=np.float32),
            labels=np.ascontiguousarray(labels, dtype=np.float32),
            wet=np.ascontiguousarray(wet, dtype=bool),
            lat=lat,
            lon=lon,
        )


if np is not None and torch is not None:

    class _BasinReadoutModel(nn.Module):
        """Diagnostic model reading only one specified basin (Indian or Atlantic) across all frames."""

        def __init__(self, basin_mask: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("mask", torch.from_numpy(basin_mask.astype(np.float32)))
            self.scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.register_buffer(
                "lead_bias", torch.arange(22, dtype=torch.float32) * 1e-4
            )

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            del month
            valid = wet.to(dtype=torch.float32) * self.mask[None, None, :, :]
            masked_x = x * valid[:, None, :, :, :]
            denom = valid.sum(dim=(1, 2, 3)).clamp(min=1.0) * float(x.shape[1])
            basin_mean = masked_x.sum(dim=(1, 2, 3, 4)) / denom
            return (self.scale * basin_mean[:, None] + self.lead_bias[None, :]).to(torch.float32)

    class _LinearT300ReadoutModel(nn.Module):
        """Diagnostic model with exact analytical sensitivities to heat, tilt, S0, and tendency."""

        def __init__(
            self,
            wn_h: np.ndarray,
            heat_unit: np.ndarray,
            tilt_unit: np.ndarray,
            wn_s0: np.ndarray,
        ) -> None:
            super().__init__()
            self.register_buffer("w_heat", torch.from_numpy((wn_h * heat_unit).astype(np.float32)))
            self.register_buffer("w_tilt", torch.from_numpy((wn_h * tilt_unit).astype(np.float32)))
            self.register_buffer("w_s0", torch.from_numpy(wn_s0.astype(np.float32)))
            self.a_heat = nn.Parameter(torch.linspace(0.5, 2.6, 22, dtype=torch.float32))
            self.b_tilt = nn.Parameter(torch.linspace(-1.5, 0.6, 22, dtype=torch.float32))
            self.c_s0 = nn.Parameter(torch.linspace(0.8, -0.2, 22, dtype=torch.float32))
            self.d_dx = nn.Parameter(torch.linspace(0.3, 0.9, 22, dtype=torch.float32))

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            del month, wet
            t300_mean_t = x[:, :, 1].mean(dim=1)  # [b, 24, 72]
            heat_proj = torch.einsum("bhw,hw->b", t300_mean_t, self.w_heat)
            tilt_proj = torch.einsum("bhw,hw->b", t300_mean_t, self.w_tilt)
            s0_val = torch.einsum("bhw,hw->b", x[:, -1, 0], self.w_s0)
            dx_val = torch.einsum("bhw,hw->b", x[:, -1, 1] - x[:, -2, 1], self.w_heat)
            return (
                heat_proj[:, None] * self.a_heat[None, :]
                + tilt_proj[:, None] * self.b_tilt[None, :]
                + s0_val[:, None] * self.c_s0[None, :]
                + dx_val[:, None] * self.d_dx[None, :]
            ).to(torch.float32)

    class _DummyRegionModel(nn.Module):
        """Lightweight synthetic B/S model exposing region_weights()."""

        def __init__(self, static: bool = False, n_groups: int = 8) -> None:
            super().__init__()
            self.static = static
            self.n_groups = n_groups
            self.weight = nn.Parameter(torch.linspace(0.05, 0.26, 22, dtype=torch.float32))
            lat_idx = torch.arange(24, dtype=torch.float32)[:, None].expand(24, 72)
            lon_idx = torch.arange(72, dtype=torch.float32)[None, :].expand(24, 72)
            static_logits = []
            for k in range(n_groups):
                ang = 2.0 * math.pi * k / float(n_groups)
                static_logits.append(
                    0.5 * torch.cos(lon_idx * math.pi / 36.0 - ang)
                    + 0.3 * torch.sin(lat_idx * math.pi / 12.0 + ang)
                )
            self.register_buffer("static_logits", torch.stack(static_logits, dim=0))

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            wet_f = wet.to(dtype=torch.float32)
            mean_val = (x * wet_f[:, None]).mean(dim=(1, 2, 3, 4))
            m_term = (month.to(dtype=torch.float32) - 5.5) * 0.01
            return (mean_val[:, None] * self.weight[None, :] + m_term[:, None]).to(torch.float32)

        def region_weights(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            del month
            b, t, _c, h, w = x.shape
            wet_any = (wet[:, 0] | wet[:, 1]).to(dtype=torch.bool)  # [b, H, W]
            wet_f = wet_any[:, None, None, :, :].to(dtype=torch.float32)
            base_logits = self.static_logits[None, None, :, :, :].expand(b, t, -1, -1, -1)
            if self.static:
                logits = base_logits
            else:
                # Modulate logits strongly by sample spatial anomalies so B is genuinely dynamic
                sig = x[:, :, 0:1, :, :] - 0.5 * x[:, :, 1:2, :, :]
                k_scale = torch.linspace(-2.5, 2.5, self.n_groups, dtype=torch.float32).view(
                    1, 1, self.n_groups, 1, 1
                )
                logits = base_logits + sig * k_scale

            write = torch.softmax(logits, dim=2) * wet_f
            masked_logits = logits.reshape(b, t, self.n_groups, h * w).masked_fill(
                ~wet_any.reshape(b, 1, 1, h * w), float("-inf")
            )
            gather = torch.softmax(masked_logits, dim=-1).reshape(b, t, self.n_groups, h, w) * wet_f
            return gather.to(torch.float32), write.to(torch.float32)


class TestPurePythonHelpers(unittest.TestCase):
    """Pure-Python checks that run even when numpy/torch are unavailable."""

    def test_cli_parser_validation(self) -> None:
        parser = perturb._build_parser()
        args = parser.parse_args(
            ["--root", "run_dir", "--data", "data_dir", "--model", "A", "--seed", "42", "--threads", "2"]
        )
        self.assertEqual(args.model, "A")
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.threads, 2)
        self.assertEqual(args.batch_size, 64)

        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["--root", "r", "--data", "d", "--model", "A", "--seed", "42", "--threads", "0"]
            )
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["--root", "r", "--data", "d", "--model", "X", "--seed", "42"]
            )

    def test_atomic_write_no_overwrite_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "sub" / "out.bin"
            digest = perturb.atomic_write_no_overwrite(dst, lambda fh: fh.write(b"payload-1"))
            self.assertEqual(digest, _sha256_bytes(b"payload-1"))
            self.assertEqual(dst.read_bytes(), b"payload-1")

            with self.assertRaises(FileExistsError):
                perturb.atomic_write_no_overwrite(dst, lambda fh: fh.write(b"overwrite"))
            self.assertEqual(dst.read_bytes(), b"payload-1")

            # Test fallback path when os.link is unsupported (raises non-FileExistsError OSError)
            dst2 = Path(tmp) / "sub" / "out2.bin"
            with mock.patch("ocean.perturb.os.link", side_effect=OSError("hardlink unsupported")):
                digest2 = perturb.atomic_write_no_overwrite(dst2, lambda fh: fh.write(b"payload-2"))
            self.assertEqual(digest2, _sha256_bytes(b"payload-2"))
            self.assertEqual(dst2.read_bytes(), b"payload-2")

            # Fallback must still refuse overwrite without modifying existing bytes
            with mock.patch("ocean.perturb.os.link", side_effect=OSError("hardlink unsupported")):
                with self.assertRaises(FileExistsError):
                    perturb.atomic_write_no_overwrite(dst2, lambda fh: fh.write(b"overwrite2"))
            self.assertEqual(dst2.read_bytes(), b"payload-2")


@unittest.skipUnless(np is not None, "numpy is required")
class TestDonorPairing(unittest.TestCase):
    """Verify exact 34-year donor pairing, calendar phase preservation, and boundary split."""

    def test_godas_34yr_pairing_and_midpoint_boundary_origins(self) -> None:
        archive = _make_synthetic_archive()
        issues = _make_synthetic_issues(archive, first=2, stop=36, months=3)
        self.assertEqual(issues.origin.shape, (429,))

        issue_table, donor_table, unique_pairs, inverse_cube = perturb.build_donor_pairs(
            issues, year_shift=17
        )
        self.assertEqual(issue_table.shape, (34, 12, 22))
        self.assertEqual(donor_table.shape, (34, 12, 22))
        self.assertEqual(inverse_cube.shape, (34, 12, 22))

        # Exact (i + 17) % 34 target-year pairing at identical season k and lead l
        expected_donor = issue_table[(np.arange(34) + 17) % 34]
        np.testing.assert_array_equal(donor_table, expected_donor)
        self.assertTrue(np.all(issue_table != donor_table))

        # Calendar phase preserved for every cell
        src_months = issues.origin[issue_table] % 12
        don_months = issues.origin[donor_table] % 12
        np.testing.assert_array_equal(src_months, don_months)

        # Exact deduplicated pair count: 429 origins + 21 midpoint boundary origins = 450
        self.assertEqual(unique_pairs.shape, (450, 2))
        reconstructed_src = unique_pairs[inverse_cube, 0]
        reconstructed_don = unique_pairs[inverse_cube, 1]
        np.testing.assert_array_equal(reconstructed_src, issue_table)
        np.testing.assert_array_equal(reconstructed_don, donor_table)

        # Verify the exact 21 midpoint boundary origins appear with BOTH +17 (+204m) and -17 (-204m) donors
        src_ids, counts = np.unique(unique_pairs[:, 0], return_counts=True)
        boundary_src_ids = src_ids[counts == 2]
        self.assertEqual(boundary_src_ids.size, 21)
        self.assertTrue(np.all((counts == 1) | (counts == 2)))

        expected_boundary_origins = np.arange(230, 251, dtype=np.int64)
        np.testing.assert_array_equal(issues.origin[boundary_src_ids], expected_boundary_origins)
        for src_id in boundary_src_ids:
            donors_for_src = unique_pairs[unique_pairs[:, 0] == src_id, 1]
            deltas = sorted((issues.origin[donors_for_src] - issues.origin[src_id]).tolist())
            self.assertEqual(deltas, [-204, 204])

        # Demonstrate why naive issue-axis rolling fails:
        # 1) Rolling by 204 on length 429 breaks calendar month (429 % 12 = 9 != 0)
        # 2) It can assign only ONE donor per origin, failing on the 21 boundary origins
        naive_rolled = np.roll(np.arange(429, dtype=np.int64), -204)
        naive_donor_table = naive_rolled[issue_table]
        self.assertFalse(np.array_equal(naive_donor_table, donor_table))
        self.assertFalse(
            np.all((issues.origin[issue_table] % 12) == (issues.origin[naive_donor_table] % 12))
        )

    def test_pairing_validation_errors(self) -> None:
        archive = _make_synthetic_archive()
        issues = _make_synthetic_issues(archive, first=2, stop=36, months=3)
        with self.assertRaises(ValueError):
            perturb.build_donor_pairs(issues, year_shift=0)
        with self.assertRaises(ValueError):
            perturb.build_donor_pairs(issues, year_shift=34)
        with self.assertRaises(ValueError):
            perturb.build_donor_pairs(issues, year_shift=True)  # type: ignore[arg-type]

        # Multi-member issues must be rejected
        bad_member = np.zeros_like(issues.member)
        bad_member[-1] = 1
        multi_issues = _SyntheticIssues(
            member=bad_member,
            origin=issues.origin,
            row=issues.row,
            season=issues.season,
            valid=issues.valid,
            y=issues.y,
            first=issues.first,
            stop=issues.stop,
            months=issues.months,
        )
        with self.assertRaises(ValueError):
            perturb.build_issue_table(multi_issues)


@unittest.skipUnless(np is not None, "numpy is required")
class TestMasksAndPerturbations(unittest.TestCase):
    """Verify cos(lat) weighting, endpoint inclusion, pattern norms, dry masks, and proxies."""

    def test_longitude_normalization_and_inclusive_endpoints(self) -> None:
        lat, lon_360 = _make_synthetic_grid()
        lon_180 = np.where(lon_360 >= 180.0, lon_360 - 360.0, lon_360)
        wet = _make_synthetic_wet(lat, lon_360)

        masks_360 = perturb.build_spatial_masks(lat, lon_360, wet)
        masks_180 = perturb.build_spatial_masks(lat, lon_180, wet)
        for name in ("S0", "H", "indian", "atlantic"):
            np.testing.assert_array_equal(masks_360["boxes"][name], masks_180["boxes"][name])

        # Verify exact inclusive endpoints on 5-degree grid
        def _idx(lat_v: float, lon_v: float) -> Tuple[int, int]:
            return (int(np.where(lat == lat_v)[0][0]), int(np.where(lon_360 == lon_v)[0][0]))

        s0_box = masks_360["boxes"]["S0"]
        self.assertEqual(int(np.count_nonzero(s0_box)), 3 * 11)
        self.assertTrue(s0_box[_idx(-5.0, 190.0)])
        self.assertTrue(s0_box[_idx(5.0, 240.0)])
        self.assertFalse(s0_box[_idx(-10.0, 190.0)])
        self.assertFalse(s0_box[_idx(0.0, 185.0)])
        self.assertFalse(s0_box[_idx(0.0, 245.0)])

        h_box = masks_360["boxes"]["H"]
        self.assertEqual(int(np.count_nonzero(h_box)), 3 * 33)
        self.assertTrue(h_box[_idx(-5.0, 120.0)])
        self.assertTrue(h_box[_idx(0.0, 200.0)])
        self.assertTrue(h_box[_idx(5.0, 280.0)])
        self.assertFalse(h_box[_idx(0.0, 115.0)])
        self.assertFalse(h_box[_idx(0.0, 285.0)])

        ind_box = masks_360["boxes"]["indian"]
        self.assertEqual(int(np.count_nonzero(ind_box)), 9 * 15)
        self.assertTrue(ind_box[_idx(-20.0, 40.0)])
        self.assertTrue(ind_box[_idx(20.0, 110.0)])
        self.assertFalse(ind_box[_idx(-25.0, 40.0)])
        self.assertFalse(ind_box[_idx(0.0, 35.0)])
        self.assertFalse(ind_box[_idx(0.0, 115.0)])

        atl_box = masks_360["boxes"]["atlantic"]
        self.assertEqual(int(np.count_nonzero(atl_box)), 9 * 9)
        self.assertTrue(atl_box[_idx(-20.0, 305.0)])
        self.assertTrue(atl_box[_idx(20.0, 345.0)])
        self.assertFalse(atl_box[_idx(25.0, 320.0)])
        self.assertFalse(atl_box[_idx(0.0, 300.0)])
        self.assertFalse(atl_box[_idx(0.0, 350.0)])

    def test_heat_and_tilt_unit_patterns_and_applied_stats(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        wet_t300 = wet[0, 1]

        pat = perturb.build_perturbation_patterns(lat, lon, wet_t300, delta=0.2)
        wn = pat["weights"]
        h_wet = pat["h_wet"]
        heat_unit = pat["heat_unit"]
        tilt_unit = pat["tilt_unit"]

        # Exact cos(lat) weights summing to 1 over h_wet
        self.assertAlmostEqual(float(np.sum(wn)), 1.0, places=14)
        self.assertEqual(int(np.count_nonzero(wn[~h_wet])), 0)

        # Heat pattern: mean=1, RMS=1, strictly zero outside h_wet and on dry cells
        self.assertAlmostEqual(float(np.sum(wn * heat_unit)), 1.0, places=14)
        self.assertAlmostEqual(float(np.sqrt(np.sum(wn * heat_unit ** 2))), 1.0, places=14)
        self.assertEqual(int(np.count_nonzero(heat_unit[~h_wet])), 0)
        self.assertEqual(int(np.count_nonzero(heat_unit[~wet_t300])), 0)

        # Tilt pattern: weighted mean=0, weighted RMS=1, west < 200 positive, east >= 200 negative
        self.assertAlmostEqual(float(np.sum(wn * tilt_unit)), 0.0, places=12)
        self.assertAlmostEqual(float(np.sqrt(np.sum(wn * tilt_unit ** 2))), 1.0, places=12)
        self.assertEqual(int(np.count_nonzero(tilt_unit[~h_wet])), 0)
        self.assertEqual(int(np.count_nonzero(tilt_unit[~wet_t300])), 0)

        west_mask = h_wet & (lon[None, :] < 200.0)
        east_mask = h_wet & (lon[None, :] >= 200.0)
        self.assertTrue(np.all(tilt_unit[west_mask] > 0.0))
        self.assertTrue(np.all(tilt_unit[east_mask] < 0.0))
        # Boundary longitude 200E belongs to east (negative)
        idx_200 = int(np.where(lon == 200.0)[0][0])
        idx_eq = int(np.where(lat == 0.0)[0][0])
        self.assertLess(float(tilt_unit[idx_eq, idx_200]), 0.0)
        self.assertGreater(float(tilt_unit[idx_eq, idx_200 - 1]), 0.0)

        # Applied +/-0.2 float32 summary stats
        summary = pat["summary"]
        self.assertAlmostEqual(summary["heat"]["applied_plus_weighted_mean"], 0.2, places=6)
        self.assertAlmostEqual(summary["heat"]["applied_minus_weighted_mean"], -0.2, places=6)
        self.assertAlmostEqual(summary["heat"]["applied_plus_weighted_rms"], 0.2, places=6)
        self.assertAlmostEqual(summary["tilt"]["applied_plus_weighted_mean"], 0.0, places=6)
        self.assertAlmostEqual(summary["tilt"]["applied_plus_weighted_rms"], 0.2, places=6)
        self.assertAlmostEqual(summary["tilt"]["applied_minus_weighted_rms"], 0.2, places=6)
        self.assertEqual(summary["heat"]["outside_nonzero_count"], 0)
        self.assertEqual(summary["heat"]["dry_nonzero_count"], 0)
        self.assertEqual(summary["tilt"]["outside_nonzero_count"], 0)
        self.assertEqual(summary["tilt"]["dry_nonzero_count"], 0)

    def test_s0_and_h_proxies_use_final_frame_and_cos_lat_weighting(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        fields = np.zeros((1, 456, 2, 24, 72), dtype=np.float32)

        # Assign distinct values by time and latitude so cos(lat) weighting and final-frame selection are tested
        t_vals = np.arange(456, dtype=np.float32)[:, None, None]
        lat_pattern = (lat / 5.0).astype(np.float32)[None, :, None]  # -1 at 5S, 0 at 0N, +1 at 5N
        # Channel 0 (SSTa): 0.01 * t + 0.5 * (lat/5)^2 -> cos(5) != cos(0) distinguishes weighted vs unweighted!
        fields[0, :, 0, :, :] = 0.01 * t_vals + 0.5 * (lat_pattern ** 2)
        # Channel 1 (T300a): -0.02 * t + 0.7 * (lat/5)^2
        fields[0, :, 1, :, :] = -0.02 * t_vals + 0.7 * (lat_pattern ** 2)
        # Put large sentinel values on dry cells to verify wet masking excludes them completely
        fields = np.where(wet[:, None, :, :, :], fields, np.float32(999.0))

        labels = np.zeros((1, 36, 12), dtype=np.float32)
        archive = _SyntheticArchive("GODAS", fields, labels, wet, lat, lon)
        issues = _make_synthetic_issues(archive, first=2, stop=36, months=3)
        masks = perturb.build_spatial_masks(lat, lon, wet)

        s0_cube, h_cube = perturb.compute_hydrographic_proxies(
            archive,
            issues,
            _synthetic_batch,
            _synthetic_cube,
            masks["s0_weights"],
            masks["h_weights"],
            batch_size=37,
        )
        self.assertEqual(s0_cube.shape, (34, 12, 22))
        self.assertEqual(h_cube.shape, (34, 12, 22))
        self.assertEqual(s0_cube.dtype, np.float32)
        self.assertEqual(h_cube.dtype, np.float32)

        # Compare against exact manual formula at final input month o = issues.origin[issue_table]
        issue_table = perturb.build_issue_table(issues)
        origins_cube = issues.origin[issue_table]
        cos_lat = np.cos(np.deg2rad(lat.astype(np.float64)))
        lat_sq = (lat.astype(np.float64) / 5.0) ** 2

        s0_w = np.where(masks["s0_wet"], cos_lat[:, None], 0.0)
        s0_spatial_const = float(np.sum(s0_w * (0.5 * lat_sq[:, None])) / np.sum(s0_w))
        h_w = np.where(masks["h_wet"], cos_lat[:, None], 0.0)
        h_spatial_const = float(np.sum(h_w * (0.7 * lat_sq[:, None])) / np.sum(h_w))

        expected_s0 = (0.01 * origins_cube + s0_spatial_const).astype(np.float32)
        expected_h = (-0.02 * origins_cube + h_spatial_const).astype(np.float32)
        np.testing.assert_allclose(s0_cube, expected_s0, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(h_cube, expected_h, rtol=0.0, atol=1e-5)


@unittest.skipUnless(np is not None, "numpy is required")
class TestMonthlyDifferenceInvariance(unittest.TestCase):
    """Verify heat/tilt perturbations preserve backward monthly differences, SSTa, and dry cells."""

    def test_differences_ssta_and_dry_invariance(self) -> None:
        rng = np.random.default_rng(7)
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        pat = perturb.build_perturbation_patterns(lat, lon, wet[0, 1], delta=0.2)

        x = rng.normal(0.0, 1.5, size=(10, 3, 2, 24, 72)).astype(np.float32)
        x = np.where(wet[:, None, :, :, :], x, np.float32(0.0))

        dx_orig = x[:, 1:] - x[:, :-1]

        for name, unit_pat in (("heat", pat["heat_unit"]), ("tilt", pat["tilt_unit"])):
            for delta in (+0.2, -0.2):
                x_pert = perturb.apply_t300_perturbation(x, unit_pat, delta)
                self.assertEqual(x_pert.dtype, np.float32)

                # SSTa (channel 0) bit-for-bit unchanged
                np.testing.assert_array_equal(x_pert[:, :, 0], x[:, :, 0])

                # Dry cells and cells outside wet H bit-for-bit unchanged
                outside = ~pat["h_wet"]
                np.testing.assert_array_equal(x_pert[:, :, 1, outside], x[:, :, 1, outside])

                # Backward monthly differences invariant across all channels and cells
                dx_pert = x_pert[:, 1:] - x_pert[:, :-1]
                max_diff_err = float(np.max(np.abs(dx_pert.astype(np.float64) - dx_orig.astype(np.float64))))
                self.assertLess(max_diff_err, 1e-5, msg=f"{name} delta={delta}")

                # Exact shift across all 3 frames of channel 1
                expected_shift = (delta * unit_pat).astype(np.float32)
                for frame_t in range(3):
                    actual_shift = x_pert[:, frame_t, 1] - x[:, frame_t, 1]
                    np.testing.assert_allclose(
                        actual_shift,
                        np.broadcast_to(expected_shift, actual_shift.shape),
                        rtol=0.0,
                        atol=1e-5,
                    )


@unittest.skipUnless(np is not None, "numpy is required")
class TestRegionWeightsDiagnostics(unittest.TestCase):
    """Verify streaming aggregation collapse diagnostics for B/S region_weights."""

    def test_collapsed_vs_diverse_and_streaming_equivalence(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)  # [1, 2, 24, 72]
        wet_any = wet[0, 0] | wet[0, 1]
        valid_flat = np.flatnonzero(wet_any.ravel())
        n_valid = int(valid_flat.size)
        b, t, k, h, w = 6, 3, 8, 24, 72
        wet_b = np.repeat(wet, b, axis=0)

        # Case 1: Collapsed identical static groups
        g_col = np.zeros((b, t, k, h * w), dtype=np.float64)
        w_col = np.zeros((b, t, k, h * w), dtype=np.float64)
        g_col[:, :, :, valid_flat] = 1.0 / n_valid
        w_col[:, :, :, valid_flat] = 1.0 / k
        acc_col = perturb.RegionWeightsAccumulator()
        acc_col.update(g_col.reshape(b, t, k, h, w), w_col.reshape(b, t, k, h, w), wet_b)
        res_col = acc_col.finalize()

        self.assertAlmostEqual(res_col["gather_pairwise_cosine_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["gather_pairwise_cosine_max_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["write_pairwise_cosine_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["gather_sample_to_mean_cosine_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["gather_spatial_entropy_norm_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["gather_effective_cells_ratio_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["write_group_entropy_norm_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["write_coverage_entropy_norm_mean"], 1.0, places=10)
        self.assertAlmostEqual(res_col["write_effective_groups_mean"], float(k), places=10)
        self.assertLess(res_col["gather_sum_max_abs_err"], 1e-12)
        self.assertLess(res_col["write_sum_max_abs_err"], 1e-12)
        self.assertEqual(res_col["dry_max_abs"], 0.0)

        # Case 2: Single active group collapse
        w_single = np.zeros((b, t, k, h * w), dtype=np.float64)
        w_single[:, :, 0, valid_flat] = 1.0
        acc_single = perturb.RegionWeightsAccumulator()
        acc_single.update(g_col.reshape(b, t, k, h, w), w_single.reshape(b, t, k, h, w), wet_b)
        res_single = acc_single.finalize()
        self.assertAlmostEqual(res_single["write_group_entropy_mean"], 0.0, places=10)
        self.assertAlmostEqual(res_single["write_coverage_entropy_mean"], 0.0, places=10)
        self.assertAlmostEqual(res_single["write_effective_groups_mean"], 1.0, places=10)

        # Case 3: Diverse dynamic orthogonal groups (disjoint partitions shifted per sample)
        g_div = np.zeros((b, t, k, h * w), dtype=np.float64)
        w_div = np.zeros((b, t, k, h * w), dtype=np.float64)
        chunks = np.array_split(valid_flat, k)
        for i in range(b):
            for grp in range(k):
                target_chunk = chunks[(grp + i) % k]
                g_div[i, :, grp, target_chunk] = 1.0 / target_chunk.size
                w_div[i, :, grp, target_chunk] = 1.0
        g_div_5d = g_div.reshape(b, t, k, h, w)
        w_div_5d = w_div.reshape(b, t, k, h, w)

        acc_one = perturb.RegionWeightsAccumulator()
        acc_one.update(g_div_5d, w_div_5d, wet_b)
        res_one = acc_one.finalize()

        acc_stream = perturb.RegionWeightsAccumulator()
        for sl in (slice(0, 2), slice(2, 5), slice(5, 6)):
            acc_stream.update(g_div_5d[sl], w_div_5d[sl], wet_b[sl])
        res_stream = acc_stream.finalize()

        self.assertAlmostEqual(res_one["gather_pairwise_cosine_mean"], 0.0, places=10)
        self.assertAlmostEqual(res_one["gather_pairwise_cosine_max_mean"], 0.0, places=10)
        self.assertAlmostEqual(res_one["write_pairwise_cosine_mean"], 0.0, places=10)
        self.assertLess(res_one["gather_sample_to_mean_cosine_mean"], 0.7)
        self.assertAlmostEqual(res_one["gather_effective_cells_ratio_mean"], 1.0 / k, places=2)
        self.assertAlmostEqual(res_one["write_group_entropy_mean"], 0.0, places=10)
        self.assertAlmostEqual(res_one["write_effective_groups_mean"], float(k), places=1)

        # Streaming across mini-batches must match single-batch exactly
        for key in res_one:
            self.assertAlmostEqual(float(res_one[key]), float(res_stream[key]), places=12)

        # Reject negative or non-finite values, and detect dry/norm errors
        g_bad = g_col.reshape(b, t, k, h, w).copy()
        g_bad[0, 0, 0, 0, 0] = -0.01
        with self.assertRaises(ValueError):
            perturb.RegionWeightsAccumulator().update(g_bad, w_col.reshape(b, t, k, h, w), wet_b)

        g_dry = g_col.reshape(b, t, k, h, w).copy()
        dry_y, dry_x = np.argwhere(~wet_any)[0]
        g_dry[0, 0, 0, dry_y, dry_x] = 0.05
        acc_err = perturb.RegionWeightsAccumulator()
        acc_err.update(g_dry, w_col.reshape(b, t, k, h, w), wet_b)
        res_err = acc_err.finalize()
        self.assertAlmostEqual(res_err["dry_max_abs"], 0.05, places=12)
        self.assertAlmostEqual(res_err["gather_sum_max_abs_err"], 0.05, places=12)

    def test_float32_uniform_overshoot_1728_cells_and_write_groups(self) -> None:
        h, w = 24, 72
        n_cells = h * w
        self.assertEqual(n_cells, 1728)
        b, t = 2, 3
        wet_all = np.ones((b, 2, h, w), dtype=bool)
        g_val = np.float32(1.0 / float(n_cells))
        expected_g_err = abs(float(n_cells) * float(g_val) - 1.0)
        self.assertGreater(expected_g_err, 1e-9)

        write_cases = (
            (7, np.float32(1.0 / 7.0)),
            (8, np.nextafter(np.float32(1.0 / 8.0), np.float32(1.0))),
        )
        for k, w_val in write_cases:
            with self.subTest(k=k):
                expected_w_err = abs(float(k) * float(w_val) - 1.0)
                self.assertGreater(expected_w_err, 1e-8)

                g_f32 = np.full((b, t, k, h, w), g_val, dtype=np.float32)
                w_f32 = np.full((b, t, k, h, w), w_val, dtype=np.float32)
                acc = perturb.RegionWeightsAccumulator()
                acc.update(g_f32, w_f32, wet_all)
                res = acc.finalize()

                self.assertEqual(res["n_valid_cells"], 1728)
                self.assertEqual(res["n_groups"], k)
                self.assertEqual(res["dry_max_abs"], 0.0)
                self.assertGreater(res["gather_sum_max_abs_err"], 1e-9)
                self.assertAlmostEqual(res["gather_sum_max_abs_err"], expected_g_err, places=14)
                self.assertGreater(res["write_sum_max_abs_err"], 1e-8)
                self.assertAlmostEqual(res["write_sum_max_abs_err"], expected_w_err, places=14)

                log_n = math.log(float(n_cells))
                log_k = math.log(float(k))
                self.assertLessEqual(res["gather_spatial_entropy_mean"], log_n)
                self.assertGreaterEqual(res["gather_spatial_entropy_mean"], log_n - 1e-12)
                self.assertLessEqual(res["gather_spatial_entropy_norm_mean"], 1.0)
                self.assertGreaterEqual(res["gather_spatial_entropy_norm_mean"], 1.0 - 1e-12)
                self.assertLessEqual(res["gather_effective_cells_ratio_mean"], 1.0)
                self.assertGreaterEqual(res["gather_effective_cells_ratio_mean"], 1.0 - 1e-12)

                self.assertLessEqual(res["write_group_entropy_mean"], log_k)
                self.assertGreaterEqual(res["write_group_entropy_mean"], log_k - 1e-12)
                self.assertLessEqual(res["write_group_entropy_norm_mean"], 1.0)
                self.assertGreaterEqual(res["write_group_entropy_norm_mean"], 1.0 - 1e-12)
                self.assertLessEqual(res["write_coverage_entropy_mean"], log_k)
                self.assertGreaterEqual(res["write_coverage_entropy_mean"], log_k - 1e-12)
                self.assertLessEqual(res["write_coverage_entropy_norm_mean"], 1.0)
                self.assertGreaterEqual(res["write_coverage_entropy_norm_mean"], 1.0 - 1e-12)
                self.assertLessEqual(res["write_effective_groups_mean"], float(k))
                self.assertGreaterEqual(res["write_effective_groups_mean"], float(k) - 1e-12)

    def test_mixed_land_ocean_float32_bounds_and_raw_errors(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)  # [1, 2, 24, 72]
        wet_any = wet[0, 0] | wet[0, 1]
        valid_flat = np.flatnonzero(wet_any.ravel())
        dry_flat = np.flatnonzero((~wet_any).ravel())
        n_valid = int(valid_flat.size)
        self.assertGreater(dry_flat.size, 1)

        b, t, k, h, w = 2, 3, 7, 24, 72
        m = h * w
        wet_b = np.repeat(wet, b, axis=0)
        g_val = np.nextafter(np.float32(1.0 / float(n_valid)), np.float32(1.0))
        w_val = np.float32(1.0 / float(k))
        expected_g_err = abs(float(n_valid) * float(g_val) - 1.0)
        expected_w_err = abs(float(k) * float(w_val) - 1.0)
        self.assertGreater(expected_g_err, 0.0)
        self.assertGreater(expected_w_err, 1e-8)

        g_clean = np.zeros((b, t, k, m), dtype=np.float32)
        w_clean = np.zeros((b, t, k, m), dtype=np.float32)
        g_clean[:, :, :, valid_flat] = g_val
        w_clean[:, :, :, valid_flat] = w_val

        acc_clean = perturb.RegionWeightsAccumulator()
        acc_clean.update(g_clean.reshape(b, t, k, h, w), w_clean.reshape(b, t, k, h, w), wet_b)
        res_clean = acc_clean.finalize()

        self.assertEqual(res_clean["n_valid_cells"], n_valid)
        self.assertEqual(res_clean["dry_max_abs"], 0.0)
        self.assertAlmostEqual(res_clean["gather_sum_max_abs_err"], expected_g_err, places=14)
        self.assertAlmostEqual(res_clean["write_sum_max_abs_err"], expected_w_err, places=14)
        self.assertLessEqual(res_clean["gather_spatial_entropy_mean"], math.log(float(n_valid)))
        self.assertLessEqual(res_clean["gather_spatial_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res_clean["gather_spatial_entropy_norm_mean"], 1.0 - 1e-12)
        self.assertLessEqual(res_clean["gather_effective_cells_ratio_mean"], 1.0)
        self.assertGreaterEqual(res_clean["gather_effective_cells_ratio_mean"], 1.0 - 1e-12)
        self.assertLessEqual(res_clean["write_group_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res_clean["write_group_entropy_norm_mean"], 1.0 - 1e-12)
        self.assertLessEqual(res_clean["write_coverage_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res_clean["write_coverage_entropy_norm_mean"], 1.0 - 1e-12)
        self.assertLessEqual(res_clean["write_effective_groups_mean"], float(k))
        self.assertGreaterEqual(res_clean["write_effective_groups_mean"], float(k) - 1e-12)

        # Controlled dry-cell leakage in gather (0.05) and write (0.07) must be recorded raw
        # while excluded from re-normalized entropies, cosines, and write_sum_max_abs_err.
        g_leak = g_clean.copy()
        w_leak = w_clean.copy()
        g_leak_val = np.float32(0.05)
        w_leak_val = np.float32(0.07)
        g_leak[0, 0, 0, dry_flat[0]] = g_leak_val
        w_leak[0, 0, 1, dry_flat[1]] = w_leak_val

        acc_leak = perturb.RegionWeightsAccumulator()
        acc_leak.update(g_leak.reshape(b, t, k, h, w), w_leak.reshape(b, t, k, h, w), wet_b)
        res_leak = acc_leak.finalize()

        self.assertAlmostEqual(res_leak["dry_max_abs"], float(w_leak_val), places=12)
        expected_g_leak_err = abs(float(n_valid) * float(g_val) + float(g_leak_val) - 1.0)
        self.assertAlmostEqual(res_leak["gather_sum_max_abs_err"], expected_g_leak_err, places=12)
        self.assertAlmostEqual(res_leak["write_sum_max_abs_err"], expected_w_err, places=12)
        self.assertAlmostEqual(res_leak["gather_pairwise_cosine_mean"], 1.0, places=12)
        self.assertAlmostEqual(res_leak["write_pairwise_cosine_mean"], 1.0, places=12)
        self.assertAlmostEqual(res_leak["gather_sample_to_mean_cosine_mean"], 1.0, places=12)
        self.assertLessEqual(res_leak["gather_spatial_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res_leak["gather_spatial_entropy_norm_mean"], 1.0 - 1e-12)
        self.assertLessEqual(res_leak["gather_effective_cells_ratio_mean"], 1.0)
        self.assertGreaterEqual(res_leak["gather_effective_cells_ratio_mean"], 1.0 - 1e-12)
        self.assertLessEqual(res_leak["write_effective_groups_mean"], float(k))
        self.assertGreaterEqual(res_leak["write_effective_groups_mean"], float(k) - 1e-12)

    def test_nonuniform_float32_matches_renormalized_reference(self) -> None:
        b, t, k, h, w = 2, 2, 4, 4, 6
        m = h * w
        wet = np.ones((b, 2, h, w), dtype=bool)
        wet[:, :, 0, :4] = False
        wet_flat = wet[0, 0].ravel()
        valid_flat = np.flatnonzero(wet_flat)
        n_valid = int(valid_flat.size)
        self.assertEqual(n_valid, 20)

        g_raw = np.zeros((b, t, k, m), dtype=np.float32)
        w_raw = np.zeros((b, t, k, m), dtype=np.float32)
        base_profile = np.array(
            [math.pow(math.e, -0.35 * float(idx)) for idx in range(n_valid)],
            dtype=np.float64,
        )
        for i in range(b):
            for grp in range(k):
                rolled = np.roll(base_profile, i * 5 + grp * 3)
                vals = (rolled / np.sum(rolled) * (1.0 + 1e-6)).astype(np.float32)
                row = np.zeros((m,), dtype=np.float32)
                row[valid_flat] = vals
                g_raw[i, :, grp, :] = row[None, :]

        w_pat_a = (np.array([0.60, 0.25, 0.10, 0.05], dtype=np.float64) * (1.0 + 1e-6)).astype(
            np.float32
        )
        w_pat_b = (np.array([0.50, 0.30, 0.15, 0.05], dtype=np.float64) * (1.0 + 1e-6)).astype(
            np.float32
        )
        for i in range(b):
            for ft in range(t):
                for pos, cell_idx in enumerate(valid_flat):
                    w_raw[i, ft, :, cell_idx] = w_pat_a if (pos + i + ft) % 2 == 0 else w_pat_b

        acc = perturb.RegionWeightsAccumulator()
        acc.update(g_raw.reshape(b, t, k, h, w), w_raw.reshape(b, t, k, h, w), wet)
        res = acc.finalize()

        # Raw sum errors must reflect the float32 drift without being zeroed
        expected_g_sum_err = float(np.max(np.abs(np.sum(g_raw.astype(np.float64), axis=-1) - 1.0)))
        expected_w_sum_err = float(
            np.max(np.abs(np.sum(w_raw.astype(np.float64), axis=2)[:, :, valid_flat] - 1.0))
        )
        self.assertGreater(expected_g_sum_err, 5e-7)
        self.assertGreater(expected_w_sum_err, 5e-7)
        self.assertAlmostEqual(res["gather_sum_max_abs_err"], expected_g_sum_err, places=14)
        self.assertAlmostEqual(res["write_sum_max_abs_err"], expected_w_sum_err, places=14)
        self.assertEqual(res["dry_max_abs"], 0.0)

        # Peaked non-uniform distributions stay strictly below maximum normalized entropy
        self.assertLess(res["gather_spatial_entropy_norm_mean"], 1.0)
        self.assertLess(res["gather_effective_cells_ratio_mean"], 1.0)
        self.assertLess(res["write_group_entropy_norm_mean"], 1.0)
        self.assertLess(res["write_coverage_entropy_norm_mean"], 1.0)
        self.assertLess(res["write_effective_groups_mean"], float(k))

        # Independent float64 re-normalized analytical reference
        g_ref = g_raw.astype(np.float64)
        g_ref[:, :, :, ~wet_flat] = 0.0
        g_ref = g_ref / np.sum(g_ref, axis=-1, keepdims=True)
        w_ref = w_raw.astype(np.float64)
        w_ref[:, :, :, ~wet_flat] = 0.0
        w_ref_sum = np.sum(w_ref, axis=2, keepdims=True)
        w_ref = np.divide(w_ref, w_ref_sum, out=np.zeros_like(w_ref), where=w_ref_sum > 0.0)

        log_n = math.log(float(n_valid))
        log_k = math.log(float(k))
        g_safe = np.where(g_ref > 0.0, g_ref, 1.0)
        h_spatial_ref = -np.sum(np.where(g_ref > 0.0, g_ref * np.log(g_safe), 0.0), axis=-1)
        w_safe = np.where(w_ref > 0.0, w_ref, 1.0)
        h_cell_ref = -np.sum(np.where(w_ref > 0.0, w_ref * np.log(w_safe), 0.0), axis=2)
        p_k_ref = np.sum(w_ref, axis=-1)
        p_k_ref = p_k_ref / np.sum(p_k_ref, axis=-1, keepdims=True)
        h_cov_ref = -np.sum(p_k_ref * np.log(p_k_ref), axis=-1)

        iu, ju = np.triu_indices(k, k=1)
        g_u_ref = g_ref / np.linalg.norm(g_ref, axis=-1, keepdims=True)
        w_u_ref = w_ref / np.linalg.norm(w_ref, axis=-1, keepdims=True)
        g_off_ref = np.einsum("btkm,btlm->btkl", g_u_ref, g_u_ref)[:, :, iu, ju]
        w_off_ref = np.einsum("btkm,btlm->btkl", w_u_ref, w_u_ref)[:, :, iu, ju]
        mean_g_ref = np.mean(g_ref, axis=0)
        mean_gu_ref = np.mean(g_u_ref, axis=0)
        mu_u_ref = mean_g_ref / np.linalg.norm(mean_g_ref, axis=-1, keepdims=True)

        self.assertAlmostEqual(
            res["gather_pairwise_cosine_mean"], float(np.mean(np.mean(g_off_ref, axis=-1))), places=12
        )
        self.assertAlmostEqual(
            res["gather_pairwise_cosine_max_mean"],
            float(np.mean(np.max(g_off_ref, axis=-1))),
            places=12,
        )
        self.assertAlmostEqual(
            res["write_pairwise_cosine_mean"], float(np.mean(np.mean(w_off_ref, axis=-1))), places=12
        )
        self.assertAlmostEqual(
            res["gather_sample_to_mean_cosine_mean"],
            float(np.mean(np.sum(mean_gu_ref * mu_u_ref, axis=-1))),
            places=12,
        )
        self.assertAlmostEqual(
            res["gather_spatial_entropy_mean"], float(np.mean(h_spatial_ref)), places=12
        )
        self.assertAlmostEqual(
            res["gather_spatial_entropy_norm_mean"], float(np.mean(h_spatial_ref / log_n)), places=12
        )
        self.assertAlmostEqual(
            res["gather_effective_cells_ratio_mean"],
            float(
                np.mean(
                    np.fromiter(
                        (math.pow(math.e, float(v)) for v in h_spatial_ref.flat),
                        dtype=np.float64,
                        count=h_spatial_ref.size,
                    ).reshape(h_spatial_ref.shape)
                    / float(n_valid)
                )
            ),
            places=12,
        )
        self.assertAlmostEqual(
            res["write_group_entropy_mean"], float(np.mean(h_cell_ref[:, :, valid_flat])), places=12
        )
        self.assertAlmostEqual(
            res["write_group_entropy_norm_mean"],
            float(np.mean(h_cell_ref[:, :, valid_flat]) / log_k),
            places=12,
        )
        self.assertAlmostEqual(
            res["write_coverage_entropy_mean"], float(np.mean(h_cov_ref)), places=12
        )
        self.assertAlmostEqual(
            res["write_coverage_entropy_norm_mean"], float(np.mean(h_cov_ref) / log_k), places=12
        )
        self.assertAlmostEqual(
            res["write_effective_groups_mean"],
            float(
                np.mean(
                    np.fromiter(
                        (math.pow(math.e, float(v)) for v in h_cov_ref.flat),
                        dtype=np.float64,
                        count=h_cov_ref.size,
                    ).reshape(h_cov_ref.shape)
                )
            ),
            places=12,
        )

    def test_zero_sum_groups_and_cells_are_finite_and_bounded(self) -> None:
        b, t, k, h, w = 2, 2, 4, 4, 5
        m = h * w
        wet = np.ones((b, 2, h, w), dtype=bool)
        wet[:, :, 0, :2] = False
        valid_flat = np.flatnonzero(wet[0, 0].ravel())
        n_valid = int(valid_flat.size)

        g = np.zeros((b, t, k, m), dtype=np.float32)
        w_arr = np.zeros((b, t, k, m), dtype=np.float32)
        g[:, :, :, valid_flat] = np.float32(1.0 / float(n_valid))
        w_arr[:, :, :, valid_flat] = np.float32(1.0 / float(k))

        # Zero-sum group across all samples/frames (exercises mu_norm == 0.0), single-frame zero group,
        # single valid cell zero-sum write, and all-zero write frame.
        g[:, :, 1, :] = 0.0
        g[0, 0, 0, :] = 0.0
        w_arr[0, 0, :, valid_flat[0]] = 0.0
        w_arr[0, 1, :, :] = 0.0

        acc = perturb.RegionWeightsAccumulator()
        acc.update(g.reshape(b, t, k, h, w), w_arr.reshape(b, t, k, h, w), wet)
        res = acc.finalize()

        for key, val in res.items():
            self.assertIsInstance(val, (int, float), msg=f"{key}={val!r}")
            self.assertFalse(isinstance(val, bool), msg=f"{key} is bool")
            self.assertTrue(math.isfinite(float(val)), msg=f"{key} non-finite: {val!r}")

        self.assertAlmostEqual(res["gather_sum_max_abs_err"], 1.0, places=12)
        self.assertAlmostEqual(res["write_sum_max_abs_err"], 1.0, places=12)
        self.assertEqual(res["dry_max_abs"], 0.0)
        for cos_key in (
            "gather_pairwise_cosine_mean",
            "gather_pairwise_cosine_max_mean",
            "write_pairwise_cosine_mean",
            "gather_sample_to_mean_cosine_mean",
        ):
            self.assertGreaterEqual(res[cos_key], -1.0)
            self.assertLessEqual(res[cos_key], 1.0)
        self.assertGreaterEqual(res["gather_spatial_entropy_mean"], 0.0)
        self.assertLessEqual(res["gather_spatial_entropy_mean"], math.log(float(n_valid)))
        self.assertGreaterEqual(res["gather_spatial_entropy_norm_mean"], 0.0)
        self.assertLessEqual(res["gather_spatial_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res["gather_effective_cells_ratio_mean"], 0.0)
        self.assertLessEqual(res["gather_effective_cells_ratio_mean"], 1.0)
        self.assertGreaterEqual(res["write_group_entropy_mean"], 0.0)
        self.assertLessEqual(res["write_group_entropy_mean"], math.log(float(k)))
        self.assertGreaterEqual(res["write_group_entropy_norm_mean"], 0.0)
        self.assertLessEqual(res["write_group_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res["write_coverage_entropy_mean"], 0.0)
        self.assertLessEqual(res["write_coverage_entropy_mean"], math.log(float(k)))
        self.assertGreaterEqual(res["write_coverage_entropy_norm_mean"], 0.0)
        self.assertLessEqual(res["write_coverage_entropy_norm_mean"], 1.0)
        self.assertGreaterEqual(res["write_effective_groups_mean"], 1.0)
        self.assertLessEqual(res["write_effective_groups_mean"], float(k))

        # Single active group on half of valid cells (other half zero-sum) must re-normalize p_k
        # to [1, 0, 0, 0] giving zero coverage entropy and effective groups == 1.0.
        w_half = np.zeros((b, t, k, m), dtype=np.float32)
        w_half[:, :, 0, valid_flat[: n_valid // 2]] = 1.0
        g_ok = np.zeros((b, t, k, m), dtype=np.float32)
        g_ok[:, :, :, valid_flat] = np.float32(1.0 / float(n_valid))
        acc_half = perturb.RegionWeightsAccumulator()
        acc_half.update(g_ok.reshape(b, t, k, h, w), w_half.reshape(b, t, k, h, w), wet)
        res_half = acc_half.finalize()
        self.assertAlmostEqual(res_half["write_sum_max_abs_err"], 1.0, places=12)
        self.assertAlmostEqual(res_half["write_coverage_entropy_mean"], 0.0, places=12)
        self.assertAlmostEqual(res_half["write_coverage_entropy_norm_mean"], 0.0, places=12)
        self.assertAlmostEqual(res_half["write_effective_groups_mean"], 1.0, places=12)

    def test_finalize_contains_all_release_required_keys_and_bounds(self) -> None:
        import ocean.release as release

        b, t, k, h, w = 2, release.MONTHS_FIXED, release.EXPECTED_NUM_REGIONS, 24, 72
        wet = np.ones((b, 2, h, w), dtype=bool)
        g_val = np.float32(1.0 / float(h * w))
        w_val = np.nextafter(np.float32(1.0 / float(k)), np.float32(1.0))

        acc = perturb.RegionWeightsAccumulator()
        acc.update(
            np.full((b, t, k, h, w), g_val, dtype=np.float32),
            np.full((b, t, k, h, w), w_val, dtype=np.float32),
            wet,
        )
        res = acc.finalize()

        dim_keys = ("n_samples", "n_frames", "n_groups", "n_valid_cells")
        for dk in dim_keys:
            self.assertIn(dk, res)
            self.assertIsInstance(res[dk], int)
            self.assertFalse(isinstance(res[dk], bool))
            self.assertGreaterEqual(res[dk], 1)
        self.assertEqual(res["n_frames"], release.MONTHS_FIXED)
        self.assertEqual(res["n_groups"], release.EXPECTED_NUM_REGIONS)
        self.assertGreaterEqual(res["n_valid_cells"], 2)

        for mk in release.REGION_METRICS:
            self.assertIn(mk, res)
            val = res[mk]
            self.assertIsInstance(val, (int, float))
            self.assertFalse(isinstance(val, bool))
            fval = float(val)
            self.assertTrue(math.isfinite(fval))
            if mk in ("gather_pairwise_cosine_mean", "gather_sample_to_mean_cosine_mean"):
                self.assertGreaterEqual(fval, -1.0)
                self.assertLessEqual(fval, 1.0)
            elif mk == "gather_effective_cells_ratio_mean":
                self.assertGreaterEqual(fval, 0.0)
                self.assertLessEqual(fval, 1.0)
            elif mk == "write_effective_groups_mean":
                self.assertGreaterEqual(fval, 1.0)
                self.assertLessEqual(fval, float(k))
            else:
                self.assertGreaterEqual(fval, 0.0)


@unittest.skipUnless(np is not None and torch is not None, "numpy and torch are required")
class TestRegionWeightsFftSafety(unittest.TestCase):
    """Regression test: RegionWeightsAccumulator must not corrupt subsequent first-call rfft2."""

    def test_region_weights_before_first_rfft2_is_finite_and_exact(self) -> None:
        b, t, k, h, w = 1, 3, 8, 24, 72
        wet = np.ones((b, 2, h, w), dtype=bool)
        g = np.full((b, t, k, h, w), np.float32(1.0 / float(h * w)), dtype=np.float32)
        w_arr = np.full((b, t, k, h, w), np.float32(1.0 / float(k)), dtype=np.float32)

        acc = perturb.RegionWeightsAccumulator()
        acc.update(g, w_arr, wet)
        res = acc.finalize()
        self.assertEqual(res["n_samples"], 1)
        self.assertEqual(res["n_frames"], 3)
        self.assertEqual(res["n_groups"], 8)

        # Immediately invoke torch.fft.rfft2 once with no intermediate exp/fft calls.
        const_val = 1.5
        x_fft = torch.full((12, 8, 32, 72), const_val, dtype=torch.float32)
        out = torch.fft.rfft2(x_fft)

        self.assertEqual(tuple(out.shape), (12, 8, 32, 37))
        self.assertTrue(bool(torch.isfinite(out.real).all().item()))
        self.assertTrue(bool(torch.isfinite(out.imag).all().item()))

        expected_dc = const_val * 32.0 * 72.0  # exact dyadic float32: 3456.0
        # 1 float32 ULP at 3456.0 is 2**-12 (~2.44e-4); atol=1e-3 is ~2.9e-7 relative.
        dc = out[:, :, 0, 0]
        self.assertTrue(
            torch.allclose(dc.real, torch.full_like(dc.real, expected_dc), rtol=0.0, atol=1e-3)
        )
        self.assertTrue(torch.allclose(dc.imag, torch.zeros_like(dc.imag), rtol=0.0, atol=1e-3))

        non_dc_mask = torch.ones((32, 37), dtype=torch.bool)
        non_dc_mask[0, 0] = False
        non_dc = out[:, :, non_dc_mask]
        self.assertEqual(tuple(non_dc.shape), (12, 8, 32 * 37 - 1))
        self.assertTrue(
            torch.allclose(non_dc.real, torch.zeros_like(non_dc.real), rtol=0.0, atol=1e-3)
        )
        self.assertTrue(
            torch.allclose(non_dc.imag, torch.zeros_like(non_dc.imag), rtol=0.0, atol=1e-3)
        )


@unittest.skipUnless(np is not None and torch is not None, "numpy and torch are required")
class TestInferenceIsolation(unittest.TestCase):
    """Verify exact basin swap isolation, zero boundary cross-lead confusion, and analytical heat/tilt responses."""

    def test_basin_swap_isolation_and_boundary_leads(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        masks = perturb.build_spatial_masks(lat, lon, wet)
        ind_box = masks["boxes"]["indian"]
        atl_box = masks["boxes"]["atlantic"]

        # Encode exact month index t distinctly into Indian, Atlantic, and background
        fields = np.zeros((1, 456, 2, 24, 72), dtype=np.float32)
        t_idx = np.arange(456, dtype=np.float32)
        for t in range(456):
            fields[0, t, :, :, :] = 0.003 * t_idx[t]
            fields[0, t, :, ind_box] = 0.01 * t_idx[t] + 1.0
            fields[0, t, :, atl_box] = -0.02 * t_idx[t] - 3.0
        fields = np.where(wet[:, None, :, :, :], fields, np.float32(0.0))
        labels = np.zeros((1, 36, 12), dtype=np.float32)

        archive = _SyntheticArchive("GODAS", fields, labels, wet, lat, lon)
        issues = _make_synthetic_issues(archive, first=2, stop=36, months=3)
        issue_table, donor_table, unique_pairs, inverse_cube = perturb.build_donor_pairs(
            issues, year_shift=17
        )

        # 1) Model reading ONLY Indian basin
        ind_model = _BasinReadoutModel(ind_box)
        base_ind, _ = perturb.predict_issues(
            ind_model, archive, issues, _synthetic_batch, _synthetic_cube, batch_size=32
        )
        swapped_ind = perturb.predict_basin_swap(
            ind_model, archive, issues, _synthetic_batch, unique_pairs, inverse_cube, ind_box, batch_size=32
        )
        swapped_atl_on_ind_model = perturb.predict_basin_swap(
            ind_model, archive, issues, _synthetic_batch, unique_pairs, inverse_cube, atl_box, batch_size=32
        )

        expected_ind = base_ind[(np.arange(34) + 17) % 34]
        np.testing.assert_allclose(swapped_ind, expected_ind, rtol=0.0, atol=1e-5)
        np.testing.assert_array_equal(swapped_atl_on_ind_model, base_ind)

        # Critically verify the 21 midpoint boundary origins receive DISTINCT +17 and -17 donor signals per lead!
        for origin_val in range(230, 251):
            src_id = int(np.where(issues.origin == origin_val)[0][0])
            coords = np.argwhere(issue_table == src_id)
            y_short = coords[coords[:, 0] < 17]
            y_long = coords[coords[:, 0] >= 17]
            self.assertGreater(y_short.shape[0], 0)
            self.assertGreater(y_long.shape[0], 0)

            i_s, k_s, l_s = y_short[0]
            i_l, k_l, l_l = y_long[0]
            # Expected mean over 3 frames [o_don - 2, o_don - 1, o_don] is 0.01 * (o_don - 1) + 1.0 + lead_bias
            exp_s = 0.01 * (origin_val + 204 - 1) + 1.0 + l_s * 1e-4
            exp_l = 0.01 * (origin_val - 204 - 1) + 1.0 + l_l * 1e-4
            self.assertAlmostEqual(float(swapped_ind[i_s, k_s, l_s]), exp_s, places=4)
            self.assertAlmostEqual(float(swapped_ind[i_l, k_l, l_l]), exp_l, places=4)
            self.assertGreater(
                abs(float(swapped_ind[i_s, k_s, l_s]) - float(swapped_ind[i_l, k_l, l_l])),
                3.5,
            )

        # 2) Model reading ONLY Atlantic basin
        atl_model = _BasinReadoutModel(atl_box)
        base_atl, _ = perturb.predict_issues(
            atl_model, archive, issues, _synthetic_batch, _synthetic_cube, batch_size=32
        )
        swapped_atl = perturb.predict_basin_swap(
            atl_model, archive, issues, _synthetic_batch, unique_pairs, inverse_cube, atl_box, batch_size=32
        )
        swapped_ind_on_atl_model = perturb.predict_basin_swap(
            atl_model, archive, issues, _synthetic_batch, unique_pairs, inverse_cube, ind_box, batch_size=32
        )
        expected_atl = base_atl[(np.arange(34) + 17) % 34]
        np.testing.assert_allclose(swapped_atl, expected_atl, rtol=0.0, atol=1e-5)
        np.testing.assert_array_equal(swapped_ind_on_atl_model, base_atl)

    def test_heat_and_tilt_analytical_sensitivity(self) -> None:
        archive = _make_synthetic_archive(seed=99)
        issues = _make_synthetic_issues(archive, first=2, stop=36, months=3)
        masks = perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
        pat = perturb.build_perturbation_patterns(archive.lat, archive.lon, masks["wet_t300"], delta=0.2)

        model = _LinearT300ReadoutModel(
            pat["weights"], pat["heat_unit"], pat["tilt_unit"], masks["s0_weights"]
        )
        base, _ = perturb.predict_issues(model, archive, issues, _synthetic_batch, _synthetic_cube, batch_size=48)
        hp, diff_hp = perturb.predict_issues(
            model, archive, issues, _synthetic_batch, _synthetic_cube,
            batch_size=48, t300_pattern=pat["heat_unit"], delta=+0.2,
        )
        hm, diff_hm = perturb.predict_issues(
            model, archive, issues, _synthetic_batch, _synthetic_cube,
            batch_size=48, t300_pattern=pat["heat_unit"], delta=-0.2,
        )
        tp, diff_tp = perturb.predict_issues(
            model, archive, issues, _synthetic_batch, _synthetic_cube,
            batch_size=48, t300_pattern=pat["tilt_unit"], delta=+0.2,
        )
        tm, diff_tm = perturb.predict_issues(
            model, archive, issues, _synthetic_batch, _synthetic_cube,
            batch_size=48, t300_pattern=pat["tilt_unit"], delta=-0.2,
        )

        self.assertLess(max(diff_hp, diff_hm, diff_tp, diff_tm), 1e-5)
        a_expected = model.a_heat.detach().numpy()[None, None, :]
        b_expected = model.b_tilt.detach().numpy()[None, None, :]
        np.testing.assert_allclose((hp - hm) / 0.4, np.broadcast_to(a_expected, base.shape), rtol=0.0, atol=1e-4)
        np.testing.assert_allclose((tp - tm) / 0.4, np.broadcast_to(b_expected, base.shape), rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(0.5 * (hp + hm), base, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(0.5 * (tp + tm), base, rtol=0.0, atol=1e-4)


@unittest.skipUnless(np is not None and torch is not None, "numpy and torch are required")
class TestEndToEndAndGuards(unittest.TestCase):
    """End-to-end run_perturb / CLI tests plus prerequisite, freeze, and no-overwrite security guards."""

    def _build_fixture(
        self,
        root: Path,
        *,
        model: str = "A",
        seed: int = 42,
        static_required: bool = False,
        epoch: int = 8,
        step: int = 72,
        freeze_mode: str = "evaluate",
        custom_seeds: Optional[List[int]] = None,
        uppercase_done_sha: bool = False,
        base_noise: float = 0.0,
        truth_noise: float = 0.0,
    ) -> Tuple[types.ModuleType, types.ModuleType]:
        archive = _make_synthetic_archive(seed=555)
        issues = _make_synthetic_issues(archive, first=2, stop=36, months=3)
        truth = _synthetic_cube(issues, issues.y).astype(np.float32)

        def _make_model(name: str, months: int = 3) -> nn.Module:
            del months
            if name == "B":
                return _DummyRegionModel(static=False)
            if name == "S":
                return _DummyRegionModel(static=True)
            # Standard model without region_weights (A/C/Hu)
            masks = perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
            pat = perturb.build_perturbation_patterns(archive.lat, archive.lon, masks["wet_t300"], delta=0.2)
            return _LinearT300ReadoutModel(
                pat["weights"], pat["heat_unit"], pat["tilt_unit"], masks["s0_weights"]
            )

        model_obj = _make_model(model, months=3)
        base_cube, _ = perturb.predict_issues(
            model_obj, archive, issues, _synthetic_batch, _synthetic_cube, batch_size=64
        )

        # Save refit model.pt and done.json
        refit_dir = root / "refit" / model / str(seed)
        refit_dir.mkdir(parents=True, exist_ok=True)
        model_pt = refit_dir / "model.pt"
        torch.save(model_obj.state_dict(), model_pt)
        model_sha = _sha256_path(model_pt)

        done_payload = {
            "model": model,
            "seed": seed,
            "epoch": epoch,
            "step": step,
            "sha256": model_sha.upper() if uppercase_done_sha else model_sha,
        }
        done_path = refit_dir / "done.json"
        done_path.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
        done_sha = _sha256_path(done_path)

        # Save selection.json
        sel_payload: Dict[str, Any] = {
            "primary": "A",
            "static_required": static_required,
            "chosen": {
                model: {"epoch": epoch, "step": step, "rmse": 0.42},
            },
        }
        sel_path = root / "selection.json"
        sel_path.write_text(json.dumps(sel_payload, indent=2), encoding="utf-8")
        sel_sha = _sha256_path(sel_path)

        # Save eval/predictions.npz
        eval_dir = root / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        seed_order = list(custom_seeds) if custom_seeds is not None else [42, 43, 44, 45, 46]
        stacked = np.zeros((len(seed_order), 34, 12, 22), dtype=np.float32)
        if seed in seed_order:
            stacked[seed_order.index(seed)] = (base_cube + np.float32(base_noise)).astype(np.float32)
        npz_dict: Dict[str, Any] = {
            "truth": (truth + np.float32(truth_noise)).astype(np.float32),
            model: stacked,
        }
        if custom_seeds is not None:
            npz_dict["seeds"] = np.asarray(seed_order, dtype=np.int64)
        np.savez(eval_dir / "predictions.npz", **npz_dict)

        # Save freeze.json in requested format
        freeze_path = root / "freeze.json"
        if freeze_mode == "evaluate":
            freeze_obj: Any = {
                "version": 1,
                "primary": "A",
                "static_required": static_required,
                "selection": {"path": "selection.json", "sha256": sel_sha},
                "refit": {
                    model: {
                        str(seed): {
                            "epoch": epoch,
                            "step": step,
                            "model_path": f"refit/{model}/{seed}/model.pt",
                            "model_sha256": model_sha,
                            "done_path": f"refit/{model}/{seed}/done.json",
                            "done_sha256": done_sha,
                        }
                    }
                },
            }
        elif freeze_mode == "files_dict":
            freeze_obj = {
                "files": {
                    "./selection.json": sel_sha,
                    f"refit/{model}/{seed}/model.pt": model_sha,
                    f"refit/{model}/{seed}/done.json": {"digest": done_sha},
                }
            }
        elif freeze_mode == "artifacts_list":
            freeze_obj = {
                "artifacts": [
                    {"path": "selection.json", "sha256": sel_sha},
                    {"file": f"./refit/{model}/{seed}/model.pt", "digest": model_sha},
                ]
            }
        elif freeze_mode == "selection_sha256":
            freeze_obj = {"selection_sha256": sel_sha}
        else:
            freeze_obj = {"frozen": True}
        freeze_path.write_text(json.dumps(freeze_obj, indent=2), encoding="utf-8")

        fake_data = types.ModuleType("ocean.data")
        fake_data.load_archive = lambda data_dir, name: archive  # type: ignore[attr-defined]
        fake_data.make_issues = _make_synthetic_issues  # type: ignore[attr-defined]
        fake_data.batch = _synthetic_batch  # type: ignore[attr-defined]
        fake_data.cube = _synthetic_cube  # type: ignore[attr-defined]

        fake_models = types.ModuleType("ocean.models")
        fake_models.build = _make_model  # type: ignore[attr-defined]
        return fake_data, fake_models

    def test_end_to_end_model_A_cli_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            fake_data, fake_models = self._build_fixture(
                root, model="A", seed=42, uppercase_done_sha=True, custom_seeds=[100, 42]
            )

            with mock.patch.dict(sys.modules, {"ocean.data": fake_data, "ocean.models": fake_models}):
                rc = perturb.main(
                    [
                        "--root", str(root),
                        "--data", str(data_dir),
                        "--model", "A",
                        "--seed", "42",
                        "--threads", "2",
                        "--batch-size", "40",
                    ]
                )
            self.assertEqual(rc, 0)

            out_npz = root / "physical" / "A" / "42.npz"
            out_json = root / "physical" / "A" / "42.json"
            self.assertTrue(out_npz.is_file())
            self.assertTrue(out_json.is_file())

            with np.load(out_npz, allow_pickle=False) as npz:
                self.assertEqual(tuple(npz.files), perturb.NPZ_KEYS)
                for key in perturb.NPZ_KEYS:
                    arr = npz[key]
                    self.assertEqual(arr.shape, (34, 12, 22))
                    self.assertEqual(arr.dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(arr)))

            raw_json_text = out_json.read_text(encoding="utf-8")
            # No personal paths or temp absolute paths leaked into JSON
            self.assertNotIn(str(tmp), raw_json_text)
            self.assertIsNone(re.search(r"(?i)(?:[A-Z]:[\\/]Users[\\/]|/home/[a-z0-9._-]+/)", raw_json_text))

            meta = json.loads(raw_json_text)
            self.assertEqual(meta["model"], "A")
            self.assertEqual(meta["seed"], 42)
            self.assertEqual(meta["epoch"], 8)
            self.assertEqual(meta["step"], 72)
            self.assertEqual(meta["shape"], [34, 12, 22])
            self.assertEqual(meta["keys"], list(perturb.NPZ_KEYS))
            self.assertEqual(meta["sha256"], _sha256_path(out_npz))
            self.assertEqual(meta["digests"]["physical_npz"], _sha256_path(out_npz))
            self.assertEqual(meta["digests"]["refit_model_pt"], meta["digests"]["refit_model_pt"].lower())
            self.assertLessEqual(meta["max_abs_base_error"], 1e-4)
            self.assertEqual(
                meta["checks"]["freeze_verified_entries"],
                ["refit/A/42/done.json", "refit/A/42/model.pt", "selection.json"],
            )
            self.assertEqual(meta["checks"]["donor_unique_pairs"], 450)
            self.assertEqual(meta["checks"]["donor_boundary_origins"], 21)
            self.assertIsNone(meta["region_weights"])

            # Existing output must be refused with FileExistsError and untouched bytes
            orig_npz_bytes = out_npz.read_bytes()
            orig_json_bytes = out_json.read_bytes()
            with mock.patch.dict(sys.modules, {"ocean.data": fake_data, "ocean.models": fake_models}):
                with self.assertRaises(FileExistsError):
                    perturb.run_perturb(root, data_dir, "A", 42, threads=1, batch_size=32)
            self.assertEqual(out_npz.read_bytes(), orig_npz_bytes)
            self.assertEqual(out_json.read_bytes(), orig_json_bytes)

    def test_end_to_end_B_and_S_region_weights_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_b = Path(tmp) / "run_b"
            root_s = Path(tmp) / "run_s"
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)

            fake_data_b, fake_models_b = self._build_fixture(
                root_b, model="B", seed=43, freeze_mode="files_dict"
            )
            fake_data_s, fake_models_s = self._build_fixture(
                root_s, model="S", seed=44, static_required=True, freeze_mode="artifacts_list"
            )

            with mock.patch.dict(sys.modules, {"ocean.data": fake_data_b, "ocean.models": fake_models_b}):
                meta_b = perturb.run_perturb(root_b, data_dir, "B", 43, threads=1, batch_size=64)
            with mock.patch.dict(sys.modules, {"ocean.data": fake_data_s, "ocean.models": fake_models_s}):
                meta_s = perturb.run_perturb(root_s, data_dir, "S", 44, threads=1, batch_size=64)

            rw_b = meta_b["region_weights"]
            rw_s = meta_s["region_weights"]
            self.assertIsInstance(rw_b, dict)
            self.assertIsInstance(rw_s, dict)
            # Only scalar values (no spatial maps or lists)
            for rw in (rw_b, rw_s):
                for val in rw.values():
                    self.assertIsInstance(val, (int, float))
                    self.assertTrue(math.isfinite(float(val)))
                self.assertEqual(rw["n_samples"], 429)
                self.assertEqual(rw["n_frames"], 3)
                self.assertEqual(rw["n_groups"], 8)
                self.assertLess(rw["gather_sum_max_abs_err"], 1e-5)
                self.assertLess(rw["write_sum_max_abs_err"], 1e-5)
                self.assertEqual(rw["dry_max_abs"], 0.0)

            # Static S must have sample-to-mean cosine == 1.0, while dynamic B must be strictly < 1.0
            self.assertAlmostEqual(rw_s["gather_sample_to_mean_cosine_mean"], 1.0, places=5)
            self.assertLess(rw_b["gather_sample_to_mean_cosine_mean"], 0.99)

    def test_prerequisite_and_security_guards(self) -> None:
        # 1) Missing freeze.json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            self._build_fixture(root, model="A", seed=42)
            (root / "freeze.json").unlink()
            with self.assertRaises(FileNotFoundError):
                perturb.verify_prerequisites(root, "A", 42)

        # 2) Empty freeze.json (0 bytes and empty object {})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            self._build_fixture(root, model="A", seed=42)
            (root / "freeze.json").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                perturb.verify_prerequisites(root, "A", 42)
            (root / "freeze.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                perturb.verify_prerequisites(root, "A", 42)

        # 3) Mismatched digest in freeze.json across schemas
        for mode in ("evaluate", "files_dict", "artifacts_list", "selection_sha256"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                self._build_fixture(root, model="A", seed=42, freeze_mode=mode)
                raw = (root / "freeze.json").read_text(encoding="utf-8")
                # Flip first hex char of a 64-hex digest
                tampered = re.sub(
                    r"[0-9a-f]{64}",
                    lambda m: ("0" if m.group(0)[0] != "0" else "1") + m.group(0)[1:],
                    raw,
                    count=1,
                )
                (root / "freeze.json").write_text(tampered, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"freeze_mode={mode}"):
                    perturb.verify_prerequisites(root, "A", 42)

        # 4) Model S requires static_required is True (reject False and integer 1)
        for bad_static in (False, 1, None):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                self._build_fixture(root, model="S", seed=42, static_required=False, freeze_mode="minimal")
                sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
                sel["static_required"] = bad_static
                (root / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
                with self.assertRaises(ValueError):
                    perturb.verify_prerequisites(root, "S", 42)

        # 5) Bool epoch/step in selection.json rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            self._build_fixture(root, model="A", seed=42, freeze_mode="minimal")
            sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
            sel["chosen"]["A"]["epoch"] = True
            (root / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
            with self.assertRaises(ValueError):
                perturb.verify_prerequisites(root, "A", 42)

        # 6) done.json mismatches (missing key, model, seed, bool seed, epoch, step, sha256)
        mutations: List[Tuple[str, Any]] = [
            ("DELETE_STEP", None),
            ("model", "B"),
            ("seed", 43),
            ("seed", True),
            ("epoch", 4),
            ("step", 24),
            ("sha256", "0" * 64),
        ]
        for field, bad_val in mutations:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                self._build_fixture(root, model="A", seed=42, freeze_mode="minimal")
                done_p = root / "refit" / "A" / "42" / "done.json"
                done = json.loads(done_p.read_text(encoding="utf-8"))
                if field == "DELETE_STEP":
                    del done["step"]
                else:
                    done[field] = bad_val
                done_p.write_text(json.dumps(done), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"done mutation {field}={bad_val!r}"):
                    perturb.verify_prerequisites(root, "A", 42)

        # 7) Corrupted model.pt after signing -> sha256 mismatch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            self._build_fixture(root, model="A", seed=42, freeze_mode="minimal")
            (root / "refit" / "A" / "42" / "model.pt").write_bytes(b"corrupted-weight-bytes")
            with self.assertRaises(ValueError):
                perturb.verify_prerequisites(root, "A", 42)

        # 8) max_abs_base_error > 1e-4 must fail without writing outputs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            fake_data, fake_models = self._build_fixture(
                root, model="A", seed=42, base_noise=2e-4
            )
            with mock.patch.dict(sys.modules, {"ocean.data": fake_data, "ocean.models": fake_models}):
                with self.assertRaises(ValueError):
                    perturb.run_perturb(root, data_dir, "A", 42, threads=1, batch_size=32)
            self.assertFalse((root / "physical" / "A" / "42.npz").exists())
            self.assertFalse((root / "physical" / "A" / "42.json").exists())

        # 9) max_abs_truth_error > 1e-5 must fail without writing outputs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            fake_data, fake_models = self._build_fixture(
                root, model="A", seed=42, truth_noise=2e-5
            )
            with mock.patch.dict(sys.modules, {"ocean.data": fake_data, "ocean.models": fake_models}):
                with self.assertRaises(ValueError):
                    perturb.run_perturb(root, data_dir, "A", 42, threads=1, batch_size=32)
            self.assertFalse((root / "physical" / "A" / "42.npz").exists())
            self.assertFalse((root / "physical" / "A" / "42.json").exists())

        # 10) Existing .json alone must fail fast with FileExistsError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            self._build_fixture(root, model="A", seed=42)
            out_json = root / "physical" / "A" / "42.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text('{"keep": true}\n', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                perturb.verify_prerequisites(root, "A", 42)
            self.assertEqual(out_json.read_text(encoding="utf-8"), '{"keep": true}\n')

        # 11) Unexpected or non-string model_path / done_path in freeze.json refit record raises ValueError
        for path_key, bad_path in (
            ("model_path", "refit/B/42/model.pt"),
            ("model_path", 123),
            ("done_path", "refit/A/43/done.json"),
            ("done_path", None),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                self._build_fixture(root, model="A", seed=42, freeze_mode="evaluate")
                freeze_p = root / "freeze.json"
                freeze = json.loads(freeze_p.read_text(encoding="utf-8"))
                freeze["refit"]["A"]["42"][path_key] = bad_path
                freeze_p.write_text(json.dumps(freeze), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"{path_key}={bad_path!r}"):
                    perturb.verify_prerequisites(root, "A", 42)

        # 12) Complex dtypes in eval/predictions.npz must be explicitly rejected
        for target_key in ("truth", "A"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                self._build_fixture(root, model="A", seed=42, freeze_mode="minimal")
                pred_path = root / "eval" / "predictions.npz"
                with np.load(pred_path, allow_pickle=False) as existing:
                    payload = {k: existing[k] for k in existing.files}
                payload[target_key] = payload[target_key].astype(np.complex64) + np.complex64(1j)
                np.savez(pred_path, **payload)
                with self.assertRaises(ValueError, msg=f"complex dtype in {target_key}"):
                    perturb.verify_prerequisites(root, "A", 42)

    def test_rollback_cleans_up_npz_on_json_serialization_or_write_failure(self) -> None:
        # Case A: JSON serialization fails -> newly created .npz must be unlinked
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            fake_data, fake_models = self._build_fixture(root, model="A", seed=42)

            with mock.patch.dict(sys.modules, {"ocean.data": fake_data, "ocean.models": fake_models}):
                with mock.patch("ocean.perturb.json.dumps", side_effect=ValueError("forced json error")):
                    with self.assertRaises(ValueError):
                        perturb.run_perturb(root, data_dir, "A", 42, threads=1, batch_size=32)

            self.assertFalse((root / "physical" / "A" / "42.npz").exists())
            self.assertFalse((root / "physical" / "A" / "42.json").exists())

        # Case B: .npz succeeds, .json atomic write fails -> .npz must be unlinked
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            fake_data, fake_models = self._build_fixture(root, model="A", seed=42)

            real_atomic = perturb.atomic_write_no_overwrite
            call_count = {"n": 0}

            def _fail_second_write(path: Path, write_fn: Any) -> str:
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise OSError("simulated json write failure")
                return real_atomic(path, write_fn)

            with mock.patch.dict(sys.modules, {"ocean.data": fake_data, "ocean.models": fake_models}):
                with mock.patch("ocean.perturb.atomic_write_no_overwrite", side_effect=_fail_second_write):
                    with self.assertRaises(OSError):
                        perturb.run_perturb(root, data_dir, "A", 42, threads=1, batch_size=32)

            self.assertEqual(call_count["n"], 2)
            self.assertFalse((root / "physical" / "A" / "42.npz").exists())
            self.assertFalse((root / "physical" / "A" / "42.json").exists())


@unittest.skipUnless(
    np is not None and torch is not None and ocean_models is not None,
    "numpy, torch, and ocean.models are required",
)
class TestLiveModelsContractSmoke(unittest.TestCase):
    """Lightweight synthetic smoke test against live ocean.models B and S implementations."""

    def test_live_B_and_S_predict_and_region_weights_contract(self) -> None:
        torch.set_num_threads(1)
        archive = _make_synthetic_archive(seed=2026)
        issues = _make_synthetic_issues(archive, first=2, stop=3, months=3)
        self.assertEqual(issues.origin.shape, (33,))

        for name in ("B", "S"):
            torch.manual_seed(0)
            model_obj = ocean_models.build(name, months=3)
            model_obj.eval()

            cube, _ = perturb.predict_issues(
                model_obj,
                archive,
                issues,
                _synthetic_batch,
                _synthetic_cube,
                batch_size=16,
            )
            self.assertEqual(cube.shape, (1, 12, 22))
            self.assertEqual(cube.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(cube)))

            rw = perturb.evaluate_region_weights(
                model_obj,
                archive,
                issues,
                _synthetic_batch,
                batch_size=16,
            )
            self.assertEqual(rw["n_samples"], 33)
            self.assertEqual(rw["n_frames"], 3)
            self.assertEqual(rw["n_groups"], 8)
            for val in rw.values():
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(float(val)))
            self.assertLess(rw["gather_sum_max_abs_err"], 1e-5)
            self.assertLess(rw["write_sum_max_abs_err"], 1e-5)
            self.assertEqual(rw["dry_max_abs"], 0.0)
            if name == "S":
                self.assertAlmostEqual(rw["gather_sample_to_mean_cosine_mean"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
