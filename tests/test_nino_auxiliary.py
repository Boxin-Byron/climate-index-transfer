"""Synthetic unit tests for scripts/nino_auxiliary.py (M4 module).

Rules:
- Uses only synthetic data inside tempfile.TemporaryDirectory(); never accesses
  real climate datasets or workspace runs.
- Python 3.9 compatible; gracefully skips numpy/netCDF4 tests when those
  packages are absent so pure-stdlib CI passes cleanly.
"""

import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import nino_auxiliary as aux  # noqa: E402

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - pure-stdlib CI environment
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import netCDF4 as nc

    HAS_NETCDF4 = True
except ImportError:  # pragma: no cover - pure-stdlib / numpy-only environment
    nc = None  # type: ignore
    HAS_NETCDF4 = False


def _write_standard_index(
    path: Path,
    first_year: int,
    last_year: int,
    value_fn,
    sentinel: float = -99.99,
    trailing_note: str = "Synthetic PSL index footer\n",
) -> None:
    lines = [f" {first_year} {last_year}\n"]
    for yr in range(first_year, last_year + 1):
        vals = [f"{value_fn(yr, m):8.2f}" for m in range(1, 13)]
        lines.append(f"{yr:4d} " + " ".join(vals) + "\n")
    lines.append(f"  {sentinel:.2f}\n")
    if trailing_note:
        lines.append(trailing_note)
    path.write_text("".join(lines), encoding="latin1")


def _write_midterm_jsons(
    midterm_dir: Path,
    truth,
    n_files: int = 12,
    soda_offset: float = 0.05,
) -> None:
    midterm_dir.mkdir(parents=True, exist_ok=True)
    years = list(aux.FULL_YEARS)
    for idx in range(n_files):
        cfg_idx = idx // 3
        seed_idx = (idx % 3) + 1
        fname = f"C{10 + cfg_idx}H{20 + cfg_idx}_seed{seed_idx}.json"
        soda = [
            float(truth[k]) * 0.85 + soda_offset * (idx - 5.5) + 0.03 * math.sin(k + idx)
            for k in range(len(years))
        ]
        payload = {
            "years": years,
            "truth": [float(v) for v in truth],
            "SODA": soda,
        }
        (midterm_dir / fname).write_text(json.dumps(payload), encoding="utf-8")


def _write_factorial_csvs(
    runs_root: Path,
    truth,
    post_offset: float = 0.04,
) -> None:
    years = list(aux.FULL_YEARS)
    member_idx = 0
    for sp in aux.SPATIALS:
        for tp in aux.TEMPORALS:
            for sd in aux.SEEDS:
                member_dir = runs_root / f"{sp}-{tp}-{sd}"
                member_dir.mkdir(parents=True, exist_ok=True)
                csv_path = member_dir / "predictions.csv"
                with csv_path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle, lineterminator="\n")
                    writer.writerow(list(aux.PREDICTIONS_HEADER))
                    for k, yr in enumerate(years):
                        t_val = float(truth[k])
                        pre_val = t_val * 0.80 + 0.02 * member_idx
                        post_val = (
                            t_val * 0.90
                            + post_offset * (member_idx - 8.5)
                            + 0.02 * math.cos(k + member_idx)
                        )
                        scr_val = t_val * 0.50 - 0.01 * member_idx
                        writer.writerow(
                            [yr, repr(t_val), repr(pre_val), repr(post_val), repr(scr_val)]
                        )
                member_idx += 1


def _write_audit_csv(audit_csv: Path, data_dir: Path) -> None:
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    with audit_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "source",
                "calendar_start",
                "calendar_end",
                "missing_months_1983_2017",
                "affected_3mo_windows",
                "first_affected_start",
                "last_affected_start",
                "sha256",
            ]
        )
        for name in aux.REQUIRED_EXTERNAL_FILES:
            digest = sha256((data_dir / name).read_bytes()).hexdigest()
            writer.writerow([name, "1983-01", "2017-12", 0, 0, "", "", digest])


def _write_synthetic_hadslp2r(
    path: Path,
    first_year: int,
    last_year: int,
    grid_fn,
) -> None:
    """Write a synthetic hadslp2r.asc.gz (37x72 int hPa*100 grids)."""
    with gzip.open(path, "wt", encoding="ascii", newline="\n") as handle:
        for yr in range(first_year, last_year + 1):
            for month in range(1, 13):
                grid_hpa = grid_fn(yr, month)
                handle.write(f" {yr:4d} {month:2d}\n")
                for row in grid_hpa:
                    handle.write(" ".join(str(int(round(v * 100.0))) for v in row) + "\n")


def _write_synthetic_olr_nc(
    path: Path,
    first_year: int,
    last_year: int,
    lat_vals,
    lon_vals,
    grid_fn,
    units: str = "W/m^2",
    mask_months=None,
) -> None:
    """Write a synthetic noaa-olr.mon.mean.nc file."""
    mask_set = set(mask_months or [])
    n_months = (last_year - first_year + 1) * 12
    # Use days since 1900-01-01 to build exact Gregorian month timestamps.
    import datetime

    dates = []
    for yr in range(first_year, last_year + 1):
        for month in range(1, 13):
            dates.append(datetime.datetime(yr, month, 1))
    time_units = "hours since 1800-01-01 00:00:0.0"
    time_vals = nc.date2num(dates, units=time_units, calendar="standard")

    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("time", n_months)
        ds.createDimension("lat", len(lat_vals))
        ds.createDimension("lon", len(lon_vals))

        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = time_units
        t_var.calendar = "standard"
        t_var[:] = time_vals

        lat_var = ds.createVariable("lat", "f4", ("lat",))
        lat_var[:] = lat_vals

        lon_var = ds.createVariable("lon", "f4", ("lon",))
        lon_var[:] = lon_vals

        olr_var = ds.createVariable(
            "olr", "f4", ("time", "lat", "lon"), fill_value=-9999.0
        )
        olr_var.units = units

        idx = 0
        for yr in range(first_year, last_year + 1):
            for month in range(1, 13):
                arr = np.asarray(grid_fn(yr, month), dtype=np.float32)
                if (yr, month) in mask_set:
                    masked = np.ma.array(arr, mask=np.zeros_like(arr, dtype=bool))
                    masked.mask[36, 60] = True
                    olr_var[idx] = masked
                else:
                    olr_var[idx] = arr
                idx += 1


class TestPureStdlibContracts(unittest.TestCase):
    """Contract tests that run with only the Python standard library."""

    def test_experiment_registry_and_cli_defaults(self) -> None:
        exp_map = {name: (feats, mode) for name, feats, mode in aux.EXPERIMENTS}
        self.assertEqual(
            list(exp_map.keys()),
            [
                "B0_raw",
                "B0_cal",
                "B1_soi",
                "B2_slp",
                "B3_olr_boxes",
                "B3_olr_index",
                "B4_joint",
                "B4_joint_negctrl",
            ],
        )
        self.assertNotIn("olr_idx_mam", exp_map["B4_joint"][0])
        self.assertNotIn("olr_idx_mam", exp_map["B4_joint_negctrl"][0])
        self.assertEqual(exp_map["B4_joint"][0], exp_map["B4_joint_negctrl"][0])
        self.assertEqual(exp_map["B4_joint_negctrl"][1], "ridge_negctrl_roll1")

        parser = aux.build_arg_parser()
        args = parser.parse_args(["--runs-root", "runs/djf-v1", "--out", "runs/aux-01"])
        self.assertEqual(args.runs_root, Path("runs/djf-v1"))
        self.assertEqual(args.out, Path("runs/aux-01"))
        self.assertEqual(args.data_dir, Path("data/external"))
        self.assertEqual(args.audit_csv, Path("results/nino34/source_audit.csv"))
        self.assertEqual(args.midterm_dir, Path("results/lead07_ensemble/DJF"))
        self.assertAlmostEqual(args.ridge_alpha, 0.1)
        self.assertEqual(args.bootstrap_n, 10000)

    def test_output_dir_overwrite_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Non-existent and empty directories are allowed.
            aux.check_output_dir(root / "fresh")
            empty_dir = root / "empty"
            empty_dir.mkdir()
            aux.check_output_dir(empty_dir)

            # Non-empty directory must raise FileExistsError.
            non_empty = root / "non_empty"
            non_empty.mkdir()
            (non_empty / "existing.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                aux.check_output_dir(non_empty)

            # File path colliding with --out must raise FileExistsError.
            file_path = root / "file_target"
            file_path.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                aux.check_output_dir(file_path)

    def test_sha256_verification_passes_and_rejects_mismatch_or_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "external"
            data_dir.mkdir()
            for name in aux.REQUIRED_EXTERNAL_FILES:
                (data_dir / name).write_bytes(f"payload-{name}".encode("utf-8"))
            audit_csv = root / "source_audit.csv"
            _write_audit_csv(audit_csv, data_dir)

            verified = aux.verify_external_sha256(data_dir, audit_csv)
            self.assertEqual(set(verified.keys()), set(aux.REQUIRED_EXTERNAL_FILES))

            # Tamper 1 byte -> must raise ValueError.
            (data_dir / "soi.long.data").write_bytes(b"payload-soi.long.datX")
            with self.assertRaises(ValueError):
                aux.verify_external_sha256(data_dir, audit_csv)

            # Restore and delete one file -> must raise ValueError.
            (data_dir / "soi.long.data").write_bytes(b"payload-soi.long.data")
            (data_dir / "olr.data").unlink()
            with self.assertRaises(ValueError):
                aux.verify_external_sha256(data_dir, audit_csv)

    def test_standard_index_sentinel_non_mam_gap_allowed_and_mam_gap_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Case 1: trailing sentinel (-9.99, |x| < 15) in non-MAM months (2009 Jun-Nov) is allowed.
            def val_ok(yr, m):
                if yr == 2009 and 6 <= m <= 11:
                    return -9.99
                return 0.1 * (yr - 1984) + 0.05 * m

            ok_path = root / "olr_ok.data"
            _write_standard_index(ok_path, 1980, 2018, val_ok, sentinel=-9.99)
            mam = aux.load_standard_index_mam(ok_path, aux.FULL_YEARS)
            self.assertEqual(len(mam), 34)
            # Check year 2009 MAM = mean(m=3,4,5) = 0.1*25 + 0.05*4 = 2.70
            idx_2009 = aux.FULL_YEARS.index(2009)
            self.assertAlmostEqual(mam[idx_2009], 2.70, places=6)

            # Case 2: sentinel in required MAM month (2009-05) must abort, never backfill from June.
            def val_bad_mam(yr, m):
                if yr == 2009 and m == 5:
                    return -9.99
                return 1.25

            bad_mam_path = root / "olr_bad_mam.data"
            _write_standard_index(bad_mam_path, 1984, 2017, val_bad_mam, sentinel=-9.99)
            with self.assertRaises(ValueError):
                aux.load_standard_index_mam(bad_mam_path, aux.FULL_YEARS)

            # Case 3: out-of-range (|x| >= 15) in required MAM month must abort.
            def val_oob(yr, m):
                if yr == 1995 and m == 3:
                    return 15.0
                return 0.5

            oob_path = root / "soi_oob.data"
            _write_standard_index(oob_path, 1984, 2017, val_oob, sentinel=-99.99)
            with self.assertRaises(ValueError):
                aux.load_standard_index_mam(oob_path, aux.FULL_YEARS)

            # Case 4: missing required year (ends at 2016) must abort.
            short_path = root / "soi_short.data"
            _write_standard_index(short_path, 1984, 2016, lambda yr, m: 0.2, sentinel=-99.99)
            with self.assertRaises(ValueError):
                aux.load_standard_index_mam(short_path, aux.FULL_YEARS)

    def test_ocean_backbones_alignment_and_validation(self) -> None:
        truth = [math.sin(0.4 * i) * 1.3 for i in range(aux.N_FULL_YEARS)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mid_dir = root / "midterm"
            runs_root = root / "runs"
            _write_midterm_jsons(mid_dir, truth, n_files=12)
            _write_factorial_csvs(runs_root, truth)

            loaded_truth, backbones, meta = aux.load_ocean_backbones(mid_dir, runs_root)
            self.assertEqual(len(loaded_truth), 34)
            self.assertEqual(meta["midterm_cnn"]["n_members"], 12)
            self.assertEqual(meta["factorial_ens"]["n_members"], 18)
            self.assertEqual(len(backbones["midterm_cnn"]), 34)
            self.assertEqual(len(backbones["factorial_ens"]), 34)

            # Independently verify exact equal-weight ensemble means.
            expected_mid_0 = sum(
                float(truth[0]) * 0.85 + 0.05 * (idx - 5.5) + 0.03 * math.sin(idx)
                for idx in range(12)
            ) / 12.0
            expected_fac_0 = sum(
                float(truth[0]) * 0.90 + 0.04 * (idx - 8.5) + 0.02 * math.cos(idx)
                for idx in range(18)
            ) / 18.0
            self.assertAlmostEqual(backbones["midterm_cnn"][0], expected_mid_0, places=12)
            self.assertAlmostEqual(backbones["factorial_ens"][0], expected_fac_0, places=12)

            # Corrupt truth in one factorial CSV beyond atol=1e-6 -> reject.
            csv_target = runs_root / "fno-transformer-44" / "predictions.csv"
            rows = list(csv.reader(csv_target.read_text(encoding="utf-8").splitlines()))
            rows[5][1] = repr(float(rows[5][1]) + 1e-4)
            csv_target.write_text(
                "\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                aux.load_ocean_backbones(mid_dir, runs_root)

            # Wrong header in one factorial CSV -> reject.
            _write_factorial_csvs(runs_root, truth)
            bad_header_rows = list(
                csv.reader(csv_target.read_text(encoding="utf-8").splitlines())
            )
            bad_header_rows[0] = ["year", "truth", "pre", "post", "bad_col"]
            csv_target.write_text(
                "\n".join(",".join(r) for r in bad_header_rows) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                aux.load_ocean_backbones(mid_dir, runs_root)

            # Out-of-order year in one factorial CSV -> reject.
            _write_factorial_csvs(runs_root, truth)
            bad_year_rows = list(
                csv.reader(csv_target.read_text(encoding="utf-8").splitlines())
            )
            bad_year_rows[1][0], bad_year_rows[2][0] = (
                bad_year_rows[2][0],
                bad_year_rows[1][0],
            )
            csv_target.write_text(
                "\n".join(",".join(r) for r in bad_year_rows) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                aux.load_ocean_backbones(mid_dir, runs_root)

            # Non-finite value (NaN) in one factorial CSV -> reject.
            _write_factorial_csvs(runs_root, truth)
            nan_rows = list(
                csv.reader(csv_target.read_text(encoding="utf-8").splitlines())
            )
            nan_rows[3][3] = "nan"
            csv_target.write_text(
                "\n".join(",".join(r) for r in nan_rows) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                aux.load_ocean_backbones(mid_dir, runs_root)

            # Restore factorial CSVs, remove one midterm JSON -> 11 files rejected.
            _write_factorial_csvs(runs_root, truth)
            first_json = sorted(mid_dir.glob("C*H*_seed*.json"))[0]
            first_json.unlink()
            with self.assertRaises(ValueError):
                aux.load_ocean_backbones(mid_dir, runs_root)

            # Restore 12 JSONs, shift cross-backbone truth -> rejected.
            _write_midterm_jsons(mid_dir, [v + 1e-3 for v in truth], n_files=12)
            with self.assertRaises(ValueError):
                aux.load_ocean_backbones(mid_dir, runs_root)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestNumericalAndModeling(unittest.TestCase):
    """Numerical, leakage, ridge, negative-control, HadSLP2r, and bootstrap tests."""

    def _make_synthetic_panel(self):
        rng = np.random.default_rng(12345)
        n = aux.N_FULL_YEARS
        truth = rng.normal(0.0, 1.1, size=n)
        ocean = 0.8 * truth + rng.normal(0.0, 0.35, size=n)
        aux_cols = rng.normal(0.0, 1.0, size=(n, 5))
        # Inject real signal in auxiliary columns so ridge uses them non-trivially.
        truth = truth + 0.25 * aux_cols[:, 0] - 0.2 * aux_cols[:, 1]
        x_joint = np.column_stack([ocean, aux_cols])
        return truth, ocean, x_joint

    def test_cutoff_year_y_minus_2_strict_no_leakage(self) -> None:
        truth, ocean, x_joint = self._make_synthetic_panel()

        for mode, feat_mat in (
            ("ridge", ocean[:, None]),
            ("ridge", x_joint),
            ("ridge_negctrl_roll1", x_joint),
        ):
            base_preds = aux.run_expanding_experiment(
                years=aux.FULL_YEARS,
                truth=truth,
                ocean_pred=ocean,
                feature_matrix=feat_mat,
                mode=mode,
                eval_years=aux.EVAL_YEARS,
                alpha=0.1,
            )

            for target_year in (2000, 2008, 2017):
                pos_y = aux.FULL_YEARS.index(target_year)
                pos_ym1 = pos_y - 1
                pos_ym2 = pos_y - 2
                eval_pos = aux.EVAL_YEARS.index(target_year)

                # 1. Perturb Y-1 truth and all features -> zero effect on year Y prediction.
                t_mod = truth.copy()
                o_mod = ocean.copy()
                x_mod = feat_mat.copy()
                t_mod[pos_ym1] += 50.0
                o_mod[pos_ym1] -= 30.0
                x_mod[pos_ym1, :] += 40.0
                pred_ym1 = aux.run_expanding_experiment(
                    years=aux.FULL_YEARS,
                    truth=t_mod,
                    ocean_pred=o_mod,
                    feature_matrix=x_mod,
                    mode=mode,
                    eval_years=aux.EVAL_YEARS,
                    alpha=0.1,
                )
                self.assertEqual(pred_ym1[eval_pos], base_preds[eval_pos])

                # 2. Perturb year Y truth and all years > Y (truth + features) -> zero effect on Y.
                t_mod2 = truth.copy()
                o_mod2 = ocean.copy()
                x_mod2 = feat_mat.copy()
                t_mod2[pos_y:] -= 80.0
                if pos_y + 1 < aux.N_FULL_YEARS:
                    o_mod2[pos_y + 1 :] += 70.0
                    x_mod2[pos_y + 1 :, :] -= 60.0
                pred_fut = aux.run_expanding_experiment(
                    years=aux.FULL_YEARS,
                    truth=t_mod2,
                    ocean_pred=o_mod2,
                    feature_matrix=x_mod2,
                    mode=mode,
                    eval_years=aux.EVAL_YEARS,
                    alpha=0.1,
                )
                self.assertEqual(pred_fut[eval_pos], base_preds[eval_pos])

                # 3. Sanity check: perturbing Y-2 truth DOES change year Y prediction.
                t_mod3 = truth.copy()
                t_mod3[pos_ym2] += 10.0
                pred_ym2 = aux.run_expanding_experiment(
                    years=aux.FULL_YEARS,
                    truth=t_mod3,
                    ocean_pred=ocean,
                    feature_matrix=feat_mat,
                    mode=mode,
                    eval_years=aux.EVAL_YEARS,
                    alpha=0.1,
                )
                self.assertNotAlmostEqual(
                    pred_ym2[eval_pos], base_preds[eval_pos], places=5
                )

    def test_ridge_ddof0_unpenalized_intercept_and_kkt_optimality(self) -> None:
        rng = np.random.default_rng(7)
        x_train = rng.normal(loc=3.0, scale=2.5, size=(15, 4))
        y_train = 1.7 + x_train @ np.array([0.6, -0.3, 0.2, 0.4]) + rng.normal(0.0, 0.2, size=15)
        x_test = rng.normal(loc=3.0, scale=2.5, size=(4,))
        alpha = 0.1

        pred, b0, beta = aux.fit_predict_ridge(x_train, y_train, x_test, alpha=alpha)

        # Verify ddof=0 standardization and first-order KKT conditions of:
        # J(b0, b) = (1/n) * ||y - b0 - X_tilde b||^2 + alpha * ||b||^2
        mu = np.mean(x_train, axis=0)
        sigma = np.std(x_train, axis=0, ddof=0)
        x_tilde = (x_train - mu) / sigma
        resid = y_train - b0 - x_tilde @ beta

        grad_b0 = -2.0 * np.mean(resid)
        grad_beta = -2.0 * (x_tilde.T @ resid) / len(y_train) + 2.0 * alpha * beta
        self.assertAlmostEqual(b0, float(np.mean(y_train)), places=12)
        self.assertAlmostEqual(float(grad_b0), 0.0, places=12)
        np.testing.assert_allclose(grad_beta, np.zeros_like(beta), atol=1e-12)
        self.assertAlmostEqual(pred, float(b0 + np.dot((x_test - mu) / sigma, beta)), places=12)

        # Confirm ddof=0 differs from ddof=1 solution.
        sigma_ddof1 = np.std(x_train, axis=0, ddof=1)
        x_tilde_1 = (x_train - mu) / sigma_ddof1
        beta_ddof1 = np.linalg.solve(
            (x_tilde_1.T @ x_tilde_1) / len(y_train) + alpha * np.eye(4),
            (x_tilde_1.T @ (y_train - np.mean(y_train))) / len(y_train),
        )
        self.assertFalse(np.allclose(beta, beta_ddof1, atol=1e-4))

        # Shifting y by constant c shifts intercept & prediction by +c, leaves beta unchanged.
        shift = 12.5
        pred_s, b0_s, beta_s = aux.fit_predict_ridge(
            x_train, y_train + shift, x_test, alpha=alpha
        )
        np.testing.assert_allclose(beta_s, beta, atol=1e-12)
        self.assertAlmostEqual(b0_s - b0, shift, places=12)
        self.assertAlmostEqual(pred_s - pred, shift, places=12)

        # Zero-variance feature must raise ValueError.
        x_const = x_train.copy()
        x_const[:, 2] = 5.0
        with self.assertRaises(ValueError):
            aux.fit_predict_ridge(x_const, y_train, x_test, alpha=alpha)

    def test_negative_control_circular_roll1_per_fold(self) -> None:
        truth, ocean, x_joint = self._make_synthetic_panel()
        preds_joint = aux.run_expanding_experiment(
            years=aux.FULL_YEARS,
            truth=truth,
            ocean_pred=ocean,
            feature_matrix=x_joint,
            mode="ridge",
            eval_years=aux.EVAL_YEARS,
            alpha=0.1,
        )
        preds_neg = aux.run_expanding_experiment(
            years=aux.FULL_YEARS,
            truth=truth,
            ocean_pred=ocean,
            feature_matrix=x_joint,
            mode="ridge_negctrl_roll1",
            eval_years=aux.EVAL_YEARS,
            alpha=0.1,
        )

        # Independently compute per-fold circular shift on auxiliary cols only.
        expected = []
        for yr in aux.EVAL_YEARS:
            pos_y = aux.FULL_YEARS.index(yr)
            pos_end = aux.FULL_YEARS.index(yr - 2) + 1
            x_tr = x_joint[:pos_end].copy()
            x_tr[:, 1:] = np.roll(x_tr[:, 1:], shift=1, axis=0)
            y_tr = truth[:pos_end]
            x_te = x_joint[pos_y]  # test row untouched
            p, _, _ = aux.fit_predict_ridge(x_tr, y_tr, x_te, alpha=0.1)
            expected.append(p)

        np.testing.assert_allclose(preds_neg, np.asarray(expected), atol=1e-12)
        self.assertFalse(np.allclose(preds_neg, preds_joint, atol=1e-4))

    def test_hadslp2r_spherical_area_weighting_and_grid_validation(self) -> None:
        lat, lon = aux.hadslp2r_expected_coords()
        self.assertEqual(lat.shape, (37,))
        self.assertEqual(lon.shape, (72,))
        self.assertAlmostEqual(float(lat[0]), 90.0)
        self.assertAlmostEqual(float(lat[-1]), -90.0)
        self.assertAlmostEqual(float(lon[0]), -180.0)
        self.assertAlmostEqual(float(lon[-1]), 175.0)

        # Build an analytic field:
        # - East box (230..280E == -130..-80E, 5S..5N): lat=5 -> 1020, lat=0 -> 1010, lat=-5 -> 1004
        # - West box (90..140E, 5S..5N): constant 1000
        # - Elsewhere: 1008
        lon360 = lon % 360.0
        east_lon_mask = (lon360 >= 230.0) & (lon360 <= 280.0)
        west_lon_mask = (lon360 >= 90.0) & (lon360 <= 140.0)

        def make_grid(yr, month):
            grid = np.full((37, 72), 1008.0, dtype=np.float64)
            # East box latitudes (indices for +5, 0, -5)
            idx_p5 = int(np.where(lat == 5.0)[0][0])
            idx_0 = int(np.where(lat == 0.0)[0][0])
            idx_m5 = int(np.where(lat == -5.0)[0][0])
            offset = 0.05 * (yr - 1984) + 0.1 * month
            grid[idx_p5, east_lon_mask] = 1020.0 + offset
            grid[idx_0, east_lon_mask] = 1010.0 + offset
            grid[idx_m5, east_lon_mask] = 1004.0 + offset
            grid[idx_p5, west_lon_mask] = 1000.0
            grid[idx_0, west_lon_mask] = 1000.0
            grid[idx_m5, west_lon_mask] = 1000.0
            return grid

        # Analytic spherical latitude strip weights for 5S..5N with 5-deg cells:
        s_p5 = math.sin(math.radians(5.0)) - math.sin(math.radians(2.5))
        s_0 = math.sin(math.radians(2.5)) - math.sin(math.radians(-2.5))
        s_m5 = math.sin(math.radians(-2.5)) - math.sin(math.radians(-5.0))
        expected_east_base = (1020.0 * s_p5 + 1010.0 * s_0 + 1004.0 * s_m5) / (
            s_p5 + s_0 + s_m5
        )
        expected_grad_base = expected_east_base - 1000.0

        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "hadslp2r.asc.gz"
            _write_synthetic_hadslp2r(gz_path, 1984, 2017, make_grid)
            mam = aux.load_hadslp2r_mam(gz_path, aux.FULL_YEARS)
            self.assertEqual(len(mam), 34)
            for idx, yr in enumerate(aux.FULL_YEARS):
                # MAM mean of month=(3,4,5) has mean month=4.0
                expected_val = expected_grad_base + 0.05 * (yr - 1984) + 0.4
                self.assertAlmostEqual(mam[idx], expected_val, places=6)

            # Out-of-range value (<=800 or >=1150) in a required MAM month must abort.
            def make_bad_grid(yr, month):
                g = make_grid(yr, month)
                if yr == 2001 and month == 4:
                    g[0, 0] = 1150.0
                return g

            bad_gz = Path(tmp) / "hadslp2r_bad.asc.gz"
            _write_synthetic_hadslp2r(bad_gz, 1984, 2017, make_bad_grid)
            with self.assertRaises(ValueError):
                aux.load_hadslp2r_mam(bad_gz, aux.FULL_YEARS)

        # Reversed latitude or shifted longitude must be rejected explicitly.
        sample_grid = make_grid(1984, 3)
        with self.assertRaises(ValueError):
            aux.compute_hadslp2r_gradient(sample_grid, lat=lat[::-1], lon=lon)
        with self.assertRaises(ValueError):
            aux.compute_hadslp2r_gradient(
                sample_grid, lat=lat, lon=np.arange(0.0, 355.1, 5.0)
            )

    def test_paired_circular_block_bootstrap_determinism_and_metrics(self) -> None:
        truth = np.linspace(-1.5, 1.5, aux.N_EVAL_YEARS)
        # Base has error +0.6; exp has error +0.2 on every year -> deterministic -0.4 RMSE diff.
        pred_base = truth + 0.6
        pred_exp = truth + 0.2

        d1, lo1, hi1 = aux.paired_circular_block_bootstrap(
            truth, pred_exp, pred_base, block_len=3, n_resamples=2000, seed=99
        )
        d2, lo2, hi2 = aux.paired_circular_block_bootstrap(
            truth, pred_exp, pred_base, block_len=3, n_resamples=2000, seed=99
        )
        self.assertEqual((d1, lo1, hi1), (d2, lo2, hi2))
        self.assertAlmostEqual(d1, -0.4, places=12)
        self.assertAlmostEqual(lo1, -0.4, places=12)
        self.assertAlmostEqual(hi1, -0.4, places=12)
        self.assertLess(hi1, 0.0)

        # Identical predictions -> 0 difference and crosses zero.
        d0, lo0, hi0 = aux.paired_circular_block_bootstrap(
            truth, pred_base, pred_base, block_len=3, n_resamples=500, seed=99
        )
        self.assertEqual((d0, lo0, hi0), (0.0, 0.0, 0.0))

        # Check compute_metrics values.
        m = aux.compute_metrics(aux.EVAL_YEARS, truth, pred_exp)
        self.assertAlmostEqual(m["rmse"], 0.2, places=12)
        self.assertAlmostEqual(m["mae"], 0.2, places=12)
        self.assertAlmostEqual(m["bias"], 0.2, places=12)
        self.assertAlmostEqual(m["r"], 1.0, places=12)
        self.assertAlmostEqual(m["std_ratio"], 1.0, places=12)
        self.assertAlmostEqual(m["rmse_2000_2008"], 0.2, places=12)
        self.assertAlmostEqual(m["rmse_2009_2017"], 0.2, places=12)


@unittest.skipUnless(HAS_NUMPY and HAS_NETCDF4, "numpy and netCDF4 required")
class TestNetCDFAndEndToEnd(unittest.TestCase):
    """NOAA OLR NetCDF parsing and full end-to-end synthetic pipeline tests."""

    def test_noaa_olr_three_boxes_spherical_weighting_and_validation(self) -> None:
        lat, lon = aux.olr_expected_coords()
        self.assertEqual(lat.shape, (73,))
        self.assertEqual(lon.shape, (144,))

        # Independently compute spherical cell-box overlap weights for 2.5-deg OLR grid.
        def independent_box_weights(south: float, north: float, west: float, east: float):
            dy = 1.25
            dx = 1.25
            s_edge = np.maximum(south, lat - dy)
            n_edge = np.minimum(north, lat + dy)
            lat_strip = np.maximum(
                0.0, np.sin(np.deg2rad(n_edge)) - np.sin(np.deg2rad(s_edge))
            )
            w_edge = np.maximum(west, lon - dx)
            e_edge = np.minimum(east, lon + dx)
            lon_arc = np.maximum(0.0, np.deg2rad(e_edge - w_edge))
            w = lat_strip[:, None] * lon_arc[None, :]
            return w / np.sum(w)

        def smooth_olr_fn(yr, month):
            lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
            return (
                220.0
                + 15.0 * np.cos(np.deg2rad(lat2d))
                + 10.0 * np.sin(np.deg2rad(lon2d))
                + 0.25 * (yr - 1984)
                + 0.3 * month
            )

        indep_weights = {
            "olr_w_mam": independent_box_weights(-5.0, 5.0, 120.0, 160.0),
            "olr_c_mam": independent_box_weights(-5.0, 5.0, 160.0, 200.0),
            "olr_e_mam": independent_box_weights(-5.0, 5.0, 200.0, 240.0),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nc_path = root / "noaa-olr.mon.mean.nc"
            # Mask a non-required month (1978-05) to confirm it does not fail 1984..2017 MAM.
            _write_synthetic_olr_nc(
                nc_path,
                first_year=1978,
                last_year=2017,
                lat_vals=lat,
                lon_vals=lon,
                grid_fn=smooth_olr_fn,
                mask_months=[(1978, 5)],
            )
            boxes = aux.load_noaa_olr_mam(nc_path, aux.FULL_YEARS)
            for name, w_norm in indep_weights.items():
                self.assertEqual(len(boxes[name]), 34)
                for idx, yr in enumerate(aux.FULL_YEARS):
                    expected_mam = np.mean(
                        [
                            float(np.sum(smooth_olr_fn(yr, m) * w_norm))
                            for m in (3, 4, 5)
                        ]
                    )
                    self.assertAlmostEqual(boxes[name][idx], expected_mam, places=4)

            # Reversed lat -> must raise ValueError.
            bad_lat_nc = root / "bad_lat.nc"
            _write_synthetic_olr_nc(
                bad_lat_nc, 1984, 2017, lat[::-1], lon, smooth_olr_fn
            )
            with self.assertRaises(ValueError):
                aux.load_noaa_olr_mam(bad_lat_nc, aux.FULL_YEARS)

            # Shifted lon (-180..177.5) -> must raise ValueError.
            bad_lon_nc = root / "bad_lon.nc"
            _write_synthetic_olr_nc(
                bad_lon_nc, 1984, 2017, lat, np.arange(-180.0, 177.6, 2.5), smooth_olr_fn
            )
            with self.assertRaises(ValueError):
                aux.load_noaa_olr_mam(bad_lon_nc, aux.FULL_YEARS)

            # Wrong units -> must raise ValueError.
            bad_units_nc = root / "bad_units.nc"
            _write_synthetic_olr_nc(
                bad_units_nc, 1984, 2017, lat, lon, smooth_olr_fn, units="W m-2"
            )
            with self.assertRaises(ValueError):
                aux.load_noaa_olr_mam(bad_units_nc, aux.FULL_YEARS)

            # Masked required MAM month (2005-04) -> must raise ValueError.
            bad_mask_nc = root / "bad_mask.nc"
            _write_synthetic_olr_nc(
                bad_mask_nc,
                1984,
                2017,
                lat,
                lon,
                smooth_olr_fn,
                mask_months=[(2005, 4)],
            )
            with self.assertRaises(ValueError):
                aux.load_noaa_olr_mam(bad_mask_nc, aux.FULL_YEARS)

            # Out-of-range OLR (> 500) in required MAM month -> must raise ValueError.
            def oob_olr_fn(yr, month):
                arr = smooth_olr_fn(yr, month)
                if yr == 2010 and month == 3:
                    arr[36, 50] = 505.0
                return arr

            bad_val_nc = root / "bad_val.nc"
            _write_synthetic_olr_nc(bad_val_nc, 1984, 2017, lat, lon, oob_olr_fn)
            with self.assertRaises(ValueError):
                aux.load_noaa_olr_mam(bad_val_nc, aux.FULL_YEARS)

    def test_end_to_end_pipeline_and_sanitized_outputs(self) -> None:
        rng = np.random.default_rng(2026)
        truth = [float(v) for v in rng.normal(0.0, 1.0, size=aux.N_FULL_YEARS)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mid_dir = root / "midterm_djf"
            runs_root = root / "djf_v1"
            data_dir = root / "external"
            audit_csv = root / "source_audit.csv"
            out_dir = root / "aux_out"

            data_dir.mkdir(parents=True)
            _write_midterm_jsons(mid_dir, truth, n_files=12)
            _write_factorial_csvs(runs_root, truth)

            # Synthetic SOI & OLR indices (olr.data missing 2009 Jun-Nov like real file).
            _write_standard_index(
                data_dir / "soi.long.data",
                1983,
                2017,
                lambda yr, m: 0.8 * math.sin(0.5 * (yr - 1983) + 0.2 * m),
                sentinel=-99.99,
            )
            _write_standard_index(
                data_dir / "olr.data",
                1983,
                2017,
                lambda yr, m: -99.99
                if (yr == 2009 and 6 <= m <= 11)
                else 0.7 * math.cos(0.4 * (yr - 1983) + 0.1 * m),
                sentinel=-99.99,
            )

            # Synthetic HadSLP2r with varying east-west gradient.
            lat_slp, lon_slp = aux.hadslp2r_expected_coords()
            lon_slp_360 = lon_slp % 360.0
            east_mask = (lon_slp_360 >= 230.0) & (lon_slp_360 <= 280.0)
            eq_slp = (lat_slp >= -5.0) & (lat_slp <= 5.0)

            def slp_fn(yr, m):
                g = np.full((37, 72), 1010.0, dtype=np.float64)
                delta = 2.5 * math.sin(0.6 * (yr - 1983) + 0.3 * m)
                g[np.ix_(eq_slp, east_mask)] = 1012.0 + delta
                return g

            _write_synthetic_hadslp2r(data_dir / "hadslp2r.asc.gz", 1983, 2017, slp_fn)

            # Synthetic NOAA OLR NetCDF with distinct box variability.
            lat_olr, lon_olr = aux.olr_expected_coords()
            lat2d, lon2d = np.meshgrid(lat_olr, lon_olr, indexing="ij")

            def olr_fn(yr, m):
                t = yr - 1983 + m / 12.0
                return (
                    235.0
                    + 12.0 * math.sin(0.7 * t) * np.cos(np.deg2rad(lon2d - 140.0))
                    + 9.0 * math.cos(0.5 * t) * np.cos(np.deg2rad(lon2d - 220.0))
                    + 4.0 * np.cos(np.deg2rad(lat2d))
                )

            _write_synthetic_olr_nc(
                data_dir / "noaa-olr.mon.mean.nc",
                1983,
                2017,
                lat_olr,
                lon_olr,
                olr_fn,
            )

            _write_audit_csv(audit_csv, data_dir)

            summary = aux.run_pipeline(
                runs_root=runs_root,
                out_dir=out_dir,
                data_dir=data_dir,
                audit_csv=audit_csv,
                midterm_dir=mid_dir,
                bootstrap_n=200,
                bootstrap_seed=42,
            )
            self.assertEqual(summary["n_metrics_rows"], 16)
            self.assertEqual(summary["n_paired_rows"], 14)
            self.assertEqual(summary["n_yearly_rows"], 288)

            # Inspect output files.
            metrics_text = (out_dir / "metrics.csv").read_text(encoding="utf-8")
            paired_text = (out_dir / "paired.csv").read_text(encoding="utf-8")
            yearly_text = (out_dir / "yearly_predictions.csv").read_text(encoding="utf-8")
            meta_text = (out_dir / "run_meta.json").read_text(encoding="utf-8")

            m_rows = list(csv.reader(metrics_text.splitlines()))
            p_rows = list(csv.reader(paired_text.splitlines()))
            y_rows = list(csv.reader(yearly_text.splitlines()))

            self.assertEqual(tuple(m_rows[0]), aux.METRICS_HEADER)
            self.assertEqual(len(m_rows) - 1, 16)
            self.assertEqual(tuple(p_rows[0]), aux.PAIRED_HEADER)
            self.assertEqual(len(p_rows) - 1, 14)
            self.assertEqual(tuple(y_rows[0]), aux.YEARLY_HEADER)
            self.assertEqual(len(y_rows) - 1, 288)

            # Verify yearly error == pred - truth and years span 2000..2017.
            seen_years = set()
            for row in y_rows[1:]:
                yr = int(row[2])
                t_val, p_val, err_val = float(row[3]), float(row[4]), float(row[5])
                seen_years.add(yr)
                self.assertAlmostEqual(err_val, p_val - t_val, places=7)
            self.assertEqual(seen_years, set(aux.EVAL_YEARS))

            # Verify paired crosses_zero matches CI bounds.
            for row in p_rows[1:]:
                ci_lo, ci_hi = float(row[5]), float(row[6])
                expected_cross = "true" if (ci_lo <= 0.0 <= ci_hi) else "false"
                self.assertEqual(row[9], expected_cross)

            # Sanitization checks: no workspace/temp absolute paths in public summaries or run_meta.
            abs_markers = {str(root), str(root.resolve()), str(out_dir.resolve())}
            for text in (metrics_text, paired_text, meta_text):
                for marker in abs_markers:
                    self.assertNotIn(marker, text)
            # Public summaries must not include per-year observation columns or per-year rows.
            for forbidden_col in ("truth", "pred", "error", "year"):
                self.assertNotIn(forbidden_col, m_rows[0])
                self.assertNotIn(forbidden_col, p_rows[0])

            # Overwrite protection: re-running into non-empty out_dir must fail & preserve content.
            with self.assertRaises(FileExistsError):
                aux.run_pipeline(
                    runs_root=runs_root,
                    out_dir=out_dir,
                    data_dir=data_dir,
                    audit_csv=audit_csv,
                    midterm_dir=mid_dir,
                    bootstrap_n=50,
                )
            self.assertEqual(
                (out_dir / "metrics.csv").read_text(encoding="utf-8"), metrics_text
            )

            # SHA256 failure must abort BEFORE creating target output directory.
            (data_dir / "soi.long.data").write_text("tampered", encoding="latin1")
            bad_out = root / "must_not_exist"
            with self.assertRaises(ValueError):
                aux.run_pipeline(
                    runs_root=runs_root,
                    out_dir=bad_out,
                    data_dir=data_dir,
                    audit_csv=audit_csv,
                    midterm_dir=mid_dir,
                    bootstrap_n=50,
                )
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
