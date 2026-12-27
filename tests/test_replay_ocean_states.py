"""Synthetic unit tests for validation.replay_ocean_states."""

from __future__ import annotations

import contextlib
import csv
import importlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple
import unittest
from unittest import mock

from validation import replay_ocean_states as ros

try:
    import numpy as np
    import ocean.data as _ocean_data  # noqa: F401
    _HAS_NUMERICAL = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMERICAL = False


def _csv_bytes(columns: Sequence[str], rows: Sequence[Dict[str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row[col] for col in columns])
    return buf.getvalue().encode("utf-8")


def _parse_csv_bytes(data: bytes) -> Tuple[List[str], List[Dict[str, str]]]:
    text = data.decode("utf-8")
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader)
    rows = [dict(zip(header, vals)) for vals in reader]
    return header, rows


def _snapshot_tree(base: Path) -> List[str]:
    entries: List[str] = []
    for item in sorted(base.rglob("*")):
        rel = item.relative_to(base).as_posix()
        entries.append(f"{'d' if item.is_dir() else 'f'}:{rel}")
    return entries


def _build_synthetic_archive(name: str, n_years: int) -> SimpleNamespace:
    rows = n_years + 2
    n_months = 12 * rows + 24
    lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
    lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
    wet = np.ones((1, 2, 24, 72), dtype=bool)
    wet[0, :, 0, :] = False

    m_idx = np.arange(n_months, dtype=np.int64)
    yr_m = m_idx // 12
    sst_base = np.array([0.8, 0.8, -0.8, -0.8], dtype=np.float64)[yr_m % 4]
    h_base = np.array([-0.4, 0.4, -0.4, 0.4], dtype=np.float64)[yr_m % 4]
    sst_t = sst_base + 0.02 * ((yr_m % 5) - 2)
    h_t = h_base + 0.05 * ((yr_m % 3) - 1)
    lat_off = np.linspace(-0.01, 0.01, 24, dtype=np.float64)

    fields = np.zeros((1, n_months, 2, 24, 72), dtype=np.float32)
    fields[0, :, 0] = (sst_t[:, None, None] + lat_off[None, :, None]).astype(np.float32)
    fields[0, :, 1] = (h_t[:, None, None] - lat_off[None, :, None]).astype(np.float32)
    fields[0, :, :, 0, :] = 0.0

    r_idx = np.arange(rows, dtype=np.float64)[:, None]
    s_idx = np.arange(12, dtype=np.float64)[None, :]
    labels = (
        0.5 * ((r_idx % 4.0) - 1.5)
        + 0.03 * s_idx
        + 0.01 * (r_idx % 5.0)
    ).astype(np.float32)
    return SimpleNamespace(
        name=name,
        fields=fields,
        labels=labels[None, :, :],
        wet=wet,
        lat=lat,
        lon=lon,
    )


def _reference_proxies(ar: SimpleNamespace) -> Tuple[np.ndarray, np.ndarray]:
    out = []
    for ch, west, east in ((0, 190, 240), (1, 120, 280)):
        mask = (
            (np.abs(ar.lat[:, None]) <= 5)
            & ((ar.lon % 360) >= west)
            & ((ar.lon % 360) <= east)
            & ar.wet[0, ch]
        )
        cos_lat = np.cos(ar.lat[:, None].astype(np.float64) * np.pi / 180.0)
        weights = np.broadcast_to(cos_lat, mask.shape)[mask]
        vals = ar.fields[0, :, ch][:, mask].astype(np.float64)
        vec = np.average(vals, axis=1, weights=weights).astype(np.float32)
        out.append(vec.astype(np.float64))
    return out[0], out[1]


def _reference_cubes(ar: SimpleNamespace, n_years: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_s0, p_h = _reference_proxies(ar)
    yr = np.arange(n_years, dtype=np.int64) + 2
    s0 = np.empty((n_years, 12, 22), dtype=np.float64)
    h = np.empty((n_years, 12, 22), dtype=np.float64)
    y = np.empty((n_years, 12, 22), dtype=np.float64)
    for s in range(12):
        for j in range(22):
            t = 24 + 12 * yr + s - 1 - j
            s0[:, s, j] = p_s0[t]
            h[:, s, j] = p_h[t]
            y[:, s, j] = ar.labels[0, yr, s].astype(np.float64)
    return s0, h, y


def _reference_points_and_stability(
    godas: SimpleNamespace, soda: SimpleNamespace, b_seeds: np.ndarray,
) -> Tuple[bytes, bytes]:
    point_rows: List[Dict[str, str]] = []
    godas_point_vals: Dict[str, Dict[str, float]] = {}
    godas_point_ints: Dict[str, Dict[str, int]] = {}
    b_mean = b_seeds.astype(np.float64).mean(axis=0)

    for source, ar, n_years, pred_b in (("GODAS", godas, 34, b_mean), ("SODA", soda, 98, None)):
        s0, h, truth = _reference_cubes(ar, n_years)
        idx_i, idx_j = np.triu_indices(n_years, k=1)
        cubes = (s0, h, truth) if pred_b is None else (s0, h, truth, pred_b)
        has_w = np.zeros((12, 22), dtype=bool)
        has_c = np.zeros((12, 22), dtype=bool)
        wp = np.zeros((12, 22), dtype=np.int64)
        cp = np.zeros((12, 22), dtype=np.int64)
        w_mu = np.zeros((12, 22, len(cubes)), dtype=np.float64)
        c_mu = np.zeros((12, 22, len(cubes)), dtype=np.float64)
        for s in range(12):
            for j in range(22):
                si = s0[idx_i, s, j]
                sj = s0[idx_j, s, j]
                hi_v = h[idx_i, s, j]
                hj_v = h[idx_j, s, j]
                qual = (np.abs(si - sj) <= 0.25) & (np.abs(hi_v - hj_v) >= 0.2)
                wm = qual & (si >= 0.5) & (sj >= 0.5)
                cm = qual & (si <= -0.5) & (sj <= -0.5)
                hi = np.where(hi_v > hj_v, idx_i, idx_j)
                lo = np.where(hi_v > hj_v, idx_j, idx_i)
                nw = int(wm.sum())
                nc = int(cm.sum())
                has_w[s, j] = nw > 0
                has_c[s, j] = nc > 0
                if nw == 0 or nc == 0:
                    continue
                wp[s, j] = nw
                cp[s, j] = nc
                for c_idx, cube in enumerate(cubes):
                    vec = cube[:, s, j]
                    w_mu[s, j, c_idx] = float(np.mean(vec[hi[wm]] - vec[lo[wm]]))
                    c_mu[s, j, c_idx] = float(np.mean(vec[hi[cm]] - vec[lo[cm]]))
        for band, ls, le in ros.EXPECTED_BANDS:
            sl = slice(ls - 2, le - 1)
            common = has_w[:, sl] & has_c[:, sl]
            row: Dict[str, str] = {
                "source": source,
                "band": band,
                "lead_start": str(ls),
                "lead_end": str(le),
                "n_cells_total": str(common.size),
                "n_warm_cells": str(int(has_w[:, sl].sum())),
                "n_cold_cells": str(int(has_c[:, sl].sum())),
                "n_common_cells": str(int(common.sum())),
                "n_warm_pairs": str(int(wp[:, sl].sum())),
                "n_cold_pairs": str(int(cp[:, sl].sum())),
            }
            wm_avg = np.mean(w_mu[:, sl, :][common], axis=0)
            cm_avg = np.mean(c_mu[:, sl, :][common], axis=0)
            keys = ("s0", "h", "truth") if pred_b is None else ("s0", "h", "truth", "b")
            vals_num: Dict[str, float] = {}
            for c_idx, key in enumerate(keys):
                wv = float(wm_avg[c_idx])
                cv = float(cm_avg[c_idx])
                vals_num[f"warm_{key}"] = wv
                vals_num[f"cold_{key}"] = cv
                vals_num[f"cmw_{key}"] = cv - wv
            if pred_b is None:
                for col in ("warm_b", "cold_b", "cmw_b", "cmw_b_minus_truth"):
                    row[col] = ""
            else:
                vals_num["cmw_b_minus_truth"] = (
                    vals_num["cmw_b"] - vals_num["cmw_truth"]
                )
                godas_point_vals[band] = vals_num
                godas_point_ints[band] = {
                    "n_cells_total": int(common.size),
                    "point_common_cells": int(common.sum()),
                }
            for col, val in vals_num.items():
                row[col] = repr(val)
            point_rows.append(row)

    # Independent unordered-pair + index-draw bootstrap cross-check for GODAS stability.
    s0_g, h_g, truth_g = _reference_cubes(godas, 34)
    idx_i, idx_j = np.triu_indices(34, k=1)
    n_pairs, n_cols = int(idx_i.size), 12 * 22
    w_m = np.zeros((n_pairs, n_cols), dtype=np.float64)
    c_m = np.zeros((n_pairs, n_cols), dtype=np.float64)
    w_dt = np.zeros((n_pairs, n_cols), dtype=np.float64)
    c_dt = np.zeros((n_pairs, n_cols), dtype=np.float64)
    w_db = np.zeros((n_pairs, n_cols), dtype=np.float64)
    c_db = np.zeros((n_pairs, n_cols), dtype=np.float64)
    for s in range(12):
        for j in range(22):
            col = s * 22 + j
            si = s0_g[idx_i, s, j]
            sj = s0_g[idx_j, s, j]
            hi_v = h_g[idx_i, s, j]
            hj_v = h_g[idx_j, s, j]
            qual = (np.abs(si - sj) <= 0.25) & (np.abs(hi_v - hj_v) >= 0.2)
            hi = np.where(hi_v > hj_v, idx_i, idx_j)
            lo = np.where(hi_v > hj_v, idx_j, idx_i)
            for mask, mm, dt_m, db_m in (
                (qual & (si >= 0.5) & (sj >= 0.5), w_m, w_dt, w_db),
                (qual & (si <= -0.5) & (sj <= -0.5), c_m, c_dt, c_db),
            ):
                if bool(mask.any()):
                    mm[mask, col] = 1.0
                    dt_m[mask, col] = truth_g[hi[mask], s, j] - truth_g[lo[mask], s, j]
                    db_m[mask, col] = b_mean[hi[mask], s, j] - b_mean[lo[mask], s, j]

    def _eval_weights(year_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mf = year_w.astype(np.float64)
        wp_mat = mf[:, idx_i] * mf[:, idx_j]
        dw = wp_mat @ w_m
        dc = wp_mat @ c_m
        common = (dw > 0.0) & (dc > 0.0)
        sw = np.where(common, dw, 1.0)
        sc = np.where(common, dc, 1.0)
        wt_c = np.where(common, (wp_mat @ w_dt) / sw, 0.0)
        ct_c = np.where(common, (wp_mat @ c_dt) / sc, 0.0)
        wb_c = np.where(common, (wp_mat @ w_db) / sw, 0.0)
        cb_c = np.where(common, (wp_mat @ c_db) / sc, 0.0)
        out_m = np.full((7, 6, year_w.shape[0]), np.nan, dtype=np.float64)
        out_c = np.zeros((6, year_w.shape[0]), dtype=np.int64)
        for b_idx, (_band, ls, le) in enumerate(ros.EXPECTED_BANDS):
            cols = np.array(
                [s * 22 + j for s in range(12) for j in range(ls - 2, le - 1)],
                dtype=np.int64,
            )
            cnt = common[:, cols].sum(axis=1)
            out_c[b_idx] = cnt
            ok = cnt > 0
            denom = np.where(ok, cnt, 1).astype(np.float64)
            wt, ct, wb, cb = (
                arr[:, cols].sum(axis=1) / denom
                for arr in (wt_c, ct_c, wb_c, cb_c)
            )
            cmw_t = ct - wt
            cmw_b = cb - wb
            for m_idx, vec in enumerate((wt, ct, cmw_t, wb, cb, cmw_b, cmw_b - cmw_t)):
                out_m[m_idx, b_idx, ok] = vec[ok]
        return out_m, out_c

    starts = np.random.default_rng(ros.RNG_SEED).integers(0, 34, size=(ros.N_BOOT, 12))
    offsets = np.arange(3, dtype=np.int64)
    boot_idx = ((starts[:, :, None] + offsets) % 34).reshape(ros.N_BOOT, 36)[:, :34]
    boot_m = np.empty((7, 6, ros.N_BOOT), dtype=np.float64)
    boot_c = np.empty((6, ros.N_BOOT), dtype=np.int64)
    for start in range(0, ros.N_BOOT, 500):
        stop = min(start + 500, ros.N_BOOT)
        mult = np.zeros((stop - start, 34), dtype=np.int64)
        np.add.at(mult, (np.arange(stop - start)[:, None], boot_idx[start:stop]), 1)
        boot_m[:, :, start:stop], boot_c[:, start:stop] = _eval_weights(mult)

    l3o_w = np.ones((32, 34), dtype=np.int64)
    for start in range(32):
        l3o_w[start, start : start + 3] = 0
    l3o_m, l3o_c = _eval_weights(l3o_w)

    stab_rows: List[Dict[str, str]] = []
    for b_idx, (band, _ls, _le) in enumerate(ros.EXPECTED_BANDS):
        bc = boot_c[b_idx]
        lc = l3o_c[b_idx]
        bv = bc > 0
        lv = lc > 0
        bp_cells = np.percentile(bc.astype(np.float64), [2.5, 50.0, 97.5])
        for m_idx, metric in enumerate(ros.STABILITY_METRICS):
            bp = np.percentile(boot_m[m_idx, b_idx, bv], [2.5, 97.5])
            jv = l3o_m[m_idx, b_idx, lv]
            stab_rows.append(
                {
                    "band": band,
                    "metric": metric,
                    "point": repr(godas_point_vals[band][metric]),
                    "boot_n_total": str(ros.N_BOOT),
                    "boot_n_valid": str(int(bv.sum())),
                    "boot_p025": repr(float(bp[0])),
                    "boot_p975": repr(float(bp[1])),
                    "n_cells_total": str(godas_point_ints[band]["n_cells_total"]),
                    "point_common_cells": str(godas_point_ints[band]["point_common_cells"]),
                    "boot_cells_min": str(int(bc.min())),
                    "boot_cells_p025": repr(float(bp_cells[0])),
                    "boot_cells_p50": repr(float(bp_cells[1])),
                    "boot_cells_p975": repr(float(bp_cells[2])),
                    "boot_cells_max": str(int(bc.max())),
                    "l3o_n_total": "32",
                    "l3o_n_valid": str(int(lv.sum())),
                    "l3o_min": repr(float(jv.min())),
                    "l3o_max": repr(float(jv.max())),
                    "l3o_cells_min": str(int(lc.min())),
                    "l3o_cells_max": str(int(lc.max())),
                }
            )
    return _csv_bytes(ros.POINTS_COLS, point_rows), _csv_bytes(ros.STABILITY_COLS, stab_rows)


class TestNoDependencyImport(unittest.TestCase):
    def test_import_without_numpy_or_ocean_data(self) -> None:
        saved = sys.modules.pop("validation.replay_ocean_states", None)
        try:
            with mock.patch.dict(sys.modules, {"numpy": None, "ocean.data": None}):
                mod = importlib.import_module("validation.replay_ocean_states")
                self.assertEqual(mod.TOL, 1e-9)
                self.assertEqual(len(mod.EXPECTED_BANDS), 6)
                self.assertEqual(len(mod.STABILITY_METRICS), 7)
        finally:
            if saved is not None:
                sys.modules["validation.replay_ocean_states"] = saved

    def test_missing_dependency_cli_error_is_sanitized(self) -> None:
        root = Path("private_sentinel_root_dir")
        data = Path("private_sentinel_data_dir")
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules, {"numpy": None}):
            with contextlib.redirect_stderr(stderr):
                rc = ros.main(["--root", str(root), "--data", str(data)])
        self.assertNotEqual(rc, 0)
        msg = stderr.getvalue()
        self.assertIn("missing runtime dependency", msg)
        self.assertNotIn(str(root), msg)
        self.assertNotIn(str(data), msg)


@unittest.skipUnless(_HAS_NUMERICAL, "numpy and ocean.data dependencies unavailable")
class TestReplayOceanStates(unittest.TestCase):
    godas: SimpleNamespace
    soda: SimpleNamespace
    truth: np.ndarray
    b_seeds: np.ndarray
    points_bytes: bytes
    stability_bytes: bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls.godas = _build_synthetic_archive("GODAS", 34)
        cls.soda = _build_synthetic_archive("SODA", 98)
        cls.truth = np.broadcast_to(
            cls.godas.labels[0, 2:36, :, None],
            (34, 12, 22),
        ).astype(np.float32).copy()
        lead_off = np.arange(22, dtype=np.float32)[None, None, :]
        cls.b_seeds = np.stack(
            [
                cls.truth + np.float32(0.15),
                cls.truth - np.float32(0.05) + np.float32(0.02) * lead_off,
                cls.truth + np.float32(0.08) - np.float32(0.01) * lead_off,
                cls.truth - np.float32(0.12) + np.float32(0.015) * lead_off,
                cls.truth + np.float32(0.03) + np.float32(0.005) * lead_off,
            ],
            axis=0,
        ).astype(np.float32)
        cls.points_bytes, cls.stability_bytes = _reference_points_and_stability(
            cls.godas,
            cls.soda,
            cls.b_seeds,
        )

    def _write_run(
        self,
        base: Path,
        *,
        points: Optional[bytes] = None,
        stability: Optional[bytes] = None,
        truth: Optional[np.ndarray] = None,
        b_seeds: Optional[np.ndarray] = None,
    ) -> Tuple[Path, Path]:
        root = base / "run_secret_root"
        data = base / "data_secret_dir"
        (root / "state").mkdir(parents=True)
        (root / "eval").mkdir(parents=True)
        data.mkdir(parents=True)
        if points is not None:
            (root / "state" / "points.csv").write_bytes(points)
        else:
            (root / "state" / "points.csv").write_bytes(self.points_bytes)
        if stability is not None:
            (root / "state" / "stability.csv").write_bytes(stability)
        else:
            (root / "state" / "stability.csv").write_bytes(self.stability_bytes)
        np.savez(
            root / "eval" / "predictions.npz",
            truth=self.truth if truth is None else truth,
            B=self.b_seeds if b_seeds is None else b_seeds,
        )
        return root, data

    def _run_cli(self, root: Path, data: Path, loader=None) -> Tuple[int, str, str]:
        if loader is None:
            archives = {"GODAS": self.godas, "SODA": self.soda}

            def _default_loader(_dir: Path, name: str) -> SimpleNamespace:
                return archives[name]

            loader = _default_loader
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch("ocean.data.load_archive", side_effect=loader):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = ros.main(["--root", str(root), "--data", str(data)])
        return rc, out.getvalue(), err.getvalue()

    def _assert_sanitized_fail(
        self,
        rc: int,
        err: str,
        root: Path,
        data: Path,
        token: str = "",
    ) -> None:
        self.assertNotEqual(rc, 0)
        for path_obj in (root, data):
            self.assertNotIn(str(path_obj), err)
            self.assertNotIn(str(path_obj.resolve()), err)
        if token:
            self.assertIn(token, err)

    def test_end_to_end_pass_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, data = self._write_run(Path(tmp))
            before_root = _snapshot_tree(root)
            before_data = _snapshot_tree(data)
            rc, out, err = self._run_cli(root, data)
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(err, "")
            self.assertIn("PASS", out)
            self.assertIn("checks=984", out)
            self.assertIn("GODAS=870", out)
            self.assertIn("SODA=114", out)
            self.assertIn("max_err=", out)
            self.assertEqual(_snapshot_tree(root), before_root)
            self.assertEqual(_snapshot_tree(data), before_data)

    def test_numeric_error_over_tolerance_rejected(self) -> None:
        hdr, pts = _parse_csv_bytes(self.points_bytes)
        pts[0]["cmw_truth"] = repr(float(pts[0]["cmw_truth"]) + 2e-9)
        shdr, stab = _parse_csv_bytes(self.stability_bytes)
        stab[0]["boot_p025"] = repr(float(stab[0]["boot_p025"]) + 2e-9)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, data = self._write_run(base / "c1", points=_csv_bytes(hdr, pts))
            rc, _out, err = self._run_cli(root, data)
            self._assert_sanitized_fail(rc, err, root, data, "<root>/state/points.csv")

            root2, data2 = self._write_run(base / "c2", stability=_csv_bytes(shdr, stab))
            rc2, _out2, err2 = self._run_cli(root2, data2)
            self._assert_sanitized_fail(rc2, err2, root2, data2, "<root>/state/stability.csv")

    def test_missing_band_and_missing_state_rejected(self) -> None:
        hdr, pts = _parse_csv_bytes(self.points_bytes)
        shdr, stab = _parse_csv_bytes(self.stability_bytes)
        pts_bad_val = [dict(r) for r in pts]
        pts_bad_val[0]["warm_truth"] = ""
        pts_soda_b = [dict(r) for r in pts]
        pts_soda_b[-1]["warm_b"] = "0.0"
        pts_soda_nan = [dict(r) for r in pts]
        pts_soda_nan[-1]["cold_h"] = "nan"
        cases = (
            (
                "drop_band",
                _csv_bytes(hdr, pts[:-1]),
                self.stability_bytes,
                "<root>/state/points.csv",
            ),
            (
                "drop_stab",
                self.points_bytes,
                _csv_bytes(shdr, stab[:-1]),
                "<root>/state/stability.csv",
            ),
            (
                "empty_val",
                _csv_bytes(hdr, pts_bad_val),
                self.stability_bytes,
                "warm_truth",
            ),
            (
                "soda_model",
                _csv_bytes(hdr, pts_soda_b),
                self.stability_bytes,
                "warm_b",
            ),
            (
                "soda_nan",
                _csv_bytes(hdr, pts_soda_nan),
                self.stability_bytes,
                "cold_h",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, p_bytes, s_bytes, token in cases:
                with self.subTest(case=name):
                    root, data = self._write_run(base / name, points=p_bytes, stability=s_bytes)
                    rc, _out, err = self._run_cli(root, data)
                    self._assert_sanitized_fail(rc, err, root, data, token)

    def test_duplicate_rows_rejected(self) -> None:
        hdr, pts = _parse_csv_bytes(self.points_bytes)
        shdr, stab = _parse_csv_bytes(self.stability_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, data = self._write_run(
                base / "dup_pts",
                points=_csv_bytes(hdr, pts + [pts[0]]),
            )
            rc, _out, err = self._run_cli(root, data)
            self._assert_sanitized_fail(rc, err, root, data, "duplicate")

            root2, data2 = self._write_run(
                base / "dup_stab",
                stability=_csv_bytes(shdr, stab + [stab[0]]),
            )
            rc2, _out2, err2 = self._run_cli(root2, data2)
            self._assert_sanitized_fail(rc2, err2, root2, data2, "duplicate")

    def test_count_and_prediction_mismatches_rejected(self) -> None:
        hdr, pts = _parse_csv_bytes(self.points_bytes)
        pts_bad_cnt = [dict(r) for r in pts]
        pts_bad_cnt[0]["n_warm_pairs"] = str(int(pts_bad_cnt[0]["n_warm_pairs"]) + 1)
        shdr, stab = _parse_csv_bytes(self.stability_bytes)
        stab_bad_cnt = [dict(r) for r in stab]
        stab_bad_cnt[0]["boot_n_valid"] = str(int(stab_bad_cnt[0]["boot_n_valid"]) + 1)
        stab_bad_max = [dict(r) for r in stab]
        stab_bad_max[0]["boot_cells_max"] = str(int(stab_bad_max[0]["boot_cells_max"]) + 1)
        bad_truth = self.truth.copy()
        bad_truth[0, 0, 0] += np.float32(0.5)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, kwargs, token in (
                ("warm_pairs", {"points": _csv_bytes(hdr, pts_bad_cnt)}, "n_warm_pairs"),
                ("boot_n_valid", {"stability": _csv_bytes(shdr, stab_bad_cnt)}, "boot_n_valid"),
                (
                    "boot_cells_max",
                    {"stability": _csv_bytes(shdr, stab_bad_max)},
                    "boot_cells_max",
                ),
                ("truth_mismatch", {"truth": bad_truth}, "predictions.npz"),
                ("four_seeds", {"b_seeds": self.b_seeds[:4]}, "invalid B dtype or shape"),
                ("bad_b_ndim", {"b_seeds": self.b_seeds[0]}, "invalid B dtype or shape"),
            ):
                with self.subTest(case=name):
                    root, data = self._write_run(base / name, **kwargs)
                    rc, _out, err = self._run_cli(root, data)
                    self._assert_sanitized_fail(rc, err, root, data, token)

    def test_missing_files_and_loader_error_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, data = self._write_run(base / "miss_stab")
            (root / "state" / "stability.csv").unlink()
            rc, _out, err = self._run_cli(root, data)
            self._assert_sanitized_fail(rc, err, root, data, "<root>/state/stability.csv")

            root2, data2 = self._write_run(base / "miss_npz")
            (root2 / "eval" / "predictions.npz").unlink()
            rc2, _out2, err2 = self._run_cli(root2, data2)
            self._assert_sanitized_fail(rc2, err2, root2, data2, "<root>/eval/predictions.npz")

            root3, data3 = self._write_run(base / "loader_err")

            def _boom(_dir: Path, name: str) -> None:
                raise FileNotFoundError(f"missing {data3}/{name}.nc")

            rc3, _out3, err3 = self._run_cli(root3, data3, loader=_boom)
            self._assert_sanitized_fail(rc3, err3, root3, data3, "<data>/GODAS")


if __name__ == "__main__":
    unittest.main()
