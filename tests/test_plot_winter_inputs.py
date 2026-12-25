"""Unit tests for scripts/plot_winter_inputs.py (stdlib only, no matplotlib)."""

import csv
import importlib.util
from pathlib import Path
import sys
import tempfile
from typing import Callable, Dict, List, Tuple
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import plot_winter_inputs as pwi  # noqa: E402


def _read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        return fields, list(reader)


def _write_csv_rows(path: Path, fields: List[str], rows: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _copy_and_edit(
    tmp: Path,
    edit_metrics: Callable[[List[Dict[str, str]]], None] = lambda rows: None,
    edit_paired: Callable[[List[Dict[str, str]]], None] = lambda rows: None,
) -> Tuple[Path, Path]:
    m_fields, m_rows = _read_csv_rows(pwi.METRICS_PATH)
    p_fields, p_rows = _read_csv_rows(pwi.PAIRED_PATH)
    edit_metrics(m_rows)
    edit_paired(p_rows)
    m_out = tmp / "metrics.csv"
    p_out = tmp / "paired.csv"
    _write_csv_rows(m_out, m_fields, m_rows)
    _write_csv_rows(p_out, p_fields, p_rows)
    return m_out, p_out


class TestPlotWinterInputs(unittest.TestCase):
    def test_import_without_matplotlib(self) -> None:
        had_mpl = "matplotlib" in sys.modules
        pwi.load_winter_inputs()
        self.assertEqual(pwi.select_cjk_font(["SimHei"]), "SimHei")
        self.assertEqual(pwi.format_rmse(0.58412356), "0.584")
        self.assertEqual(pwi.format_rmse(-0.0), "0.000")
        self.assertEqual(pwi.format_rmse(-1e-6), "0.000")
        self.assertEqual(pwi.format_diff(-0.0001), "+0.000")
        self.assertEqual(pwi.format_diff(-0.0), "+0.000")
        self.assertEqual("matplotlib" in sys.modules, had_mpl)

        spec = importlib.util.spec_from_file_location("_pwi_no_mpl", Path(pwi.__file__))
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        blocked: Dict[str, object] = {
            name: None
            for name in sys.modules
            if name == "matplotlib" or name.startswith("matplotlib.")
        }
        blocked["matplotlib"] = None
        blocked["_pwi_no_mpl"] = mod
        with mock.patch.dict(sys.modules, blocked):
            spec.loader.exec_module(mod)
            mod.load_winter_inputs()
            self.assertEqual(mod.select_cjk_font(["SimHei"]), "SimHei")

    def test_load_public_summaries_values_and_order(self) -> None:
        data = pwi.load_winter_inputs()
        self.assertEqual(data.member, "ens3_mean")
        self.assertEqual(data.baseline, "B0_raw")
        self.assertEqual(data.n_test, 18)
        self.assertEqual(data.eval_start, 2000)
        self.assertEqual(data.eval_end, 2017)
        self.assertAlmostEqual(data.base_rmse, 0.58412356, places=8)
        self.assertEqual(pwi.format_rmse(data.base_rmse), "0.584")

        expected = (
            ("B1_soi", 0.58621433, 0.00209077, -0.05390472, 0.03940743, "0.586", "+0.002"),
            ("B2_slp", 0.54682743, -0.03729613, -0.08848772, 0.00393997, "0.547", "-0.037"),
            ("B12_pressure", 0.54491836, -0.03920520, -0.09998417, 0.01858585, "0.545", "-0.039"),
            ("B3_olr_index", 0.57427423, -0.00984933, -0.05235731, 0.02026546, "0.574", "-0.010"),
            ("B3_olr_boxes", 0.59683866, 0.01271510, -0.02500349, 0.04611716, "0.597", "+0.013"),
            ("B4_joint", 0.57317901, -0.01094455, -0.08634636, 0.06852110, "0.573", "-0.011"),
            ("B0_cal", 0.59351203, 0.00938847, -0.03367748, 0.04235368, "0.594", "+0.009"),
        )
        self.assertEqual(len(data.rows), 7)
        self.assertEqual(
            [r.experiment for r in data.rows],
            [item[0] for item in expected],
        )
        self.assertEqual(
            [r.label for r in data.rows],
            [label for _, label in pwi.ROW_SPECS],
        )
        self.assertNotIn("B4_joint_negctrl", [r.experiment for r in data.rows])
        for row, (exp, rmse, diff, lo, hi, rmse_s, diff_s) in zip(data.rows, expected):
            self.assertEqual(row.experiment, exp)
            self.assertAlmostEqual(row.rmse, rmse, places=8)
            self.assertAlmostEqual(row.rmse_diff, diff, places=8)
            self.assertAlmostEqual(row.ci95_low, lo, places=8)
            self.assertAlmostEqual(row.ci95_high, hi, places=8)
            self.assertEqual(pwi.format_rmse(row.rmse), rmse_s)
            self.assertEqual(pwi.format_diff(row.rmse_diff), diff_s)
            self.assertTrue(row.crosses_zero)

    def test_rejects_missing_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def drop_base(rows: List[Dict[str, str]]) -> None:
                rows[:] = [
                    r
                    for r in rows
                    if not (r["member"] == "ens3_mean" and r["experiment"] == "B0_raw")
                ]

            m, p = _copy_and_edit(tmp, edit_metrics=drop_base)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

            def drop_hi(rows: List[Dict[str, str]]) -> None:
                rows[:] = [
                    r
                    for r in rows
                    if not (r["member"] == "ens3_mean" and r["experiment"] == "B12_pressure")
                ]

            m, p = _copy_and_edit(tmp, edit_metrics=drop_hi)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

            def drop_paired(rows: List[Dict[str, str]]) -> None:
                rows[:] = [
                    r
                    for r in rows
                    if not (
                        r["member"] == "ens3_mean"
                        and r["experiment"] == "B2_slp"
                        and r["compare"] == "B0_raw"
                    )
                ]

            m, p = _copy_and_edit(tmp, edit_paired=drop_paired)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

    def test_rejects_duplicate_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def dup_metric(rows: List[Dict[str, str]]) -> None:
                hit = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean" and r["experiment"] == "B12_pressure"
                )
                rows.append(dict(hit))

            m, p = _copy_and_edit(tmp, edit_metrics=dup_metric)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

            def dup_paired(rows: List[Dict[str, str]]) -> None:
                hit = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B12_pressure"
                    and r["compare"] == "B0_raw"
                )
                rows.append(dict(hit))

            m, p = _copy_and_edit(tmp, edit_paired=dup_paired)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

    def test_rejects_tampered_diff_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def find_hi(rows: List[Dict[str, str]]) -> Dict[str, str]:
                return next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B12_pressure"
                    and r["compare"] == "B0_raw"
                )

            def bad_diff(rows: List[Dict[str, str]]) -> None:
                find_hi(rows)["rmse_diff"] = "-0.03820520"

            m, p = _copy_and_edit(tmp, edit_paired=bad_diff)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

            def bad_cz(rows: List[Dict[str, str]]) -> None:
                find_hi(rows)["crosses_zero"] = "false"

            m, p = _copy_and_edit(tmp, edit_paired=bad_cz)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

            def inverted_bounds(rows: List[Dict[str, str]]) -> None:
                row = find_hi(rows)
                row["rmse_ci95_low"] = "0.02000000"
                row["rmse_ci95_high"] = "-0.01000000"

            m, p = _copy_and_edit(tmp, edit_paired=inverted_bounds)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

    def test_accepts_percentile_ci_excluding_point_estimate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def edit_ci(rows: List[Dict[str, str]]) -> None:
                hi = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B12_pressure"
                    and r["compare"] == "B0_raw"
                )
                hi["rmse_ci95_low"] = "-0.02000000"
                hi["rmse_ci95_high"] = "0.01500000"
                hi["crosses_zero"] = "true"

                soi = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B1_soi"
                    and r["compare"] == "B0_raw"
                )
                soi["rmse_ci95_low"] = "-0.05000000"
                soi["rmse_ci95_high"] = "-0.01000000"
                soi["crosses_zero"] = "false"

            m, p = _copy_and_edit(tmp, edit_paired=edit_ci)
            data = pwi.load_winter_inputs(m, p)
            by_exp = {r.experiment: r for r in data.rows}

            hi_row = by_exp["B12_pressure"]
            self.assertAlmostEqual(hi_row.rmse_diff, -0.03920520, places=8)
            self.assertAlmostEqual(hi_row.ci95_low, -0.02, places=8)
            self.assertAlmostEqual(hi_row.ci95_high, 0.015, places=8)
            self.assertTrue(hi_row.crosses_zero)

            soi_row = by_exp["B1_soi"]
            self.assertAlmostEqual(soi_row.rmse_diff, 0.00209077, places=8)
            self.assertAlmostEqual(soi_row.ci95_low, -0.05, places=8)
            self.assertAlmostEqual(soi_row.ci95_high, -0.01, places=8)
            self.assertFalse(soi_row.crosses_zero)

    def test_rejects_synthetic_marker_in_either_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dir_m = tmp / "m"
            dir_p = tmp / "p"
            dir_m.mkdir()
            dir_p.mkdir()
            m_fields, m_rows = _read_csv_rows(pwi.METRICS_PATH)
            p_fields, p_rows = _read_csv_rows(pwi.PAIRED_PATH)
            m_path = dir_m / "metrics.csv"
            p_path = dir_p / "paired.csv"
            _write_csv_rows(m_path, m_fields, m_rows)
            _write_csv_rows(p_path, p_fields, p_rows)

            pwi.load_winter_inputs(m_path, p_path)

            marker_m = dir_m / ".synthetic-plot-input"
            marker_m.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m_path, p_path)
            marker_m.unlink()

            marker_p = dir_p / ".synthetic-plot-input"
            marker_p.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m_path, p_path)

    def test_rejects_bad_metadata_and_nonfinite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            metric_cases: List[Tuple[str, str, str]] = [
                ("n_test", "17", "B0_raw"),
                ("eval_start", "1999", "B1_soi"),
                ("seeds", "42", "B12_pressure"),
                ("rmse", "nan", "B2_slp"),
                ("rmse", "-0.1", "B3_olr_index"),
            ]
            for field, bad_val, exp in metric_cases:

                def tamper_m(
                    rows: List[Dict[str, str]], f: str = field, v: str = bad_val, e: str = exp
                ) -> None:
                    row = next(
                        r for r in rows if r["member"] == "ens3_mean" and r["experiment"] == e
                    )
                    row[f] = v

                m, p = _copy_and_edit(tmp, edit_metrics=tamper_m)
                with self.assertRaises(ValueError):
                    pwi.load_winter_inputs(m, p)

            def tamper_p_inf(rows: List[Dict[str, str]]) -> None:
                row = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B4_joint"
                    and r["compare"] == "B0_raw"
                )
                row["rmse_ci95_high"] = "inf"

            m, p = _copy_and_edit(tmp, edit_paired=tamper_p_inf)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

            def tamper_p_ntest(rows: List[Dict[str, str]]) -> None:
                row = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B0_cal"
                    and r["compare"] == "B0_raw"
                )
                row["n_test"] = "17"

            m, p = _copy_and_edit(tmp, edit_paired=tamper_p_ntest)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, p)

    def test_select_cjk_font_priority_and_missing_error(self) -> None:
        self.assertEqual(
            pwi.select_cjk_font(["Noto Sans CJK SC", "SimHei", "Microsoft YaHei"]),
            "Microsoft YaHei",
        )
        self.assertEqual(
            pwi.select_cjk_font(["Noto Sans CJK SC", "SimHei"]),
            "SimHei",
        )
        self.assertEqual(
            pwi.select_cjk_font(["DejaVu Sans", "noto sans cjk sc"]),
            "noto sans cjk sc",
        )
        self.assertEqual(
            pwi.select_cjk_font(["microsoft yahei", "SIMHEI"]),
            "microsoft yahei",
        )
        with self.assertRaises(RuntimeError) as ctx:
            pwi.select_cjk_font(["DejaVu Sans", "Arial"])
        self.assertIn("Microsoft YaHei", str(ctx.exception))
        self.assertIn("SimHei", str(ctx.exception))

    def test_rejects_csv_structure_nonkept_dups_and_extra_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            m, p = _copy_and_edit(tmp)

            # Missing files
            with self.assertRaises(FileNotFoundError):
                pwi.load_winter_inputs(tmp / "missing_metrics.csv", p)
            with self.assertRaises(FileNotFoundError):
                pwi.load_winter_inputs(m, tmp / "missing_paired.csv")

            # Empty file and missing required column
            empty = tmp / "empty.csv"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(empty, p)

            missing_col = tmp / "missing_col.csv"
            m_text = m.read_text(encoding="utf-8")
            m_lines = m_text.splitlines()
            missing_col.write_text(
                m_lines[0].replace(",rmse,", ",", 1) + "\n" + "\n".join(m_lines[1:]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(missing_col, p)

            # Duplicate CSV header column
            dup_hdr = tmp / "dup_hdr.csv"
            dup_hdr.write_text(
                m_lines[0] + ",rmse\n" + "\n".join(line + ",0.5" for line in m_lines[1:]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(dup_hdr, p)

            # Ragged rows (extra field in metrics.csv, missing field in paired.csv)
            ragged_m = tmp / "ragged_m.csv"
            ragged_m.write_text(
                "\n".join([m_lines[0], m_lines[1] + ",extra"] + m_lines[2:]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(ragged_m, p)

            p_lines = p.read_text(encoding="utf-8").splitlines()
            ragged_p = tmp / "ragged_p.csv"
            ragged_p.write_text(
                "\n".join([p_lines[0], p_lines[1].rsplit(",", 1)[0]] + p_lines[2:]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(m, ragged_p)

            # Underscore floats and -0.0 RMSE
            for field, bad_val, exp in (
                ("rmse", "0.5_8", "B0_raw"),
                ("rmse", "-0.0", "B1_soi"),
                ("member_type", "single_seed", "B0_raw"),
                ("eval_end", "2018", "B12_pressure"),
            ):

                def tamper_m(
                    rows: List[Dict[str, str]], f: str = field, v: str = bad_val, e: str = exp
                ) -> None:
                    row = next(
                        r for r in rows if r["member"] == "ens3_mean" and r["experiment"] == e
                    )
                    row[f] = v

                tm, tp = _copy_and_edit(tmp, edit_metrics=tamper_m)
                with self.assertRaises(ValueError):
                    pwi.load_winter_inputs(tm, tp)

            def underscore_p(rows: List[Dict[str, str]]) -> None:
                row = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B12_pressure"
                    and r["compare"] == "B0_raw"
                )
                row["rmse_ci95_low"] = "-0.0_9"

            tm, tp = _copy_and_edit(tmp, edit_paired=underscore_p)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(tm, tp)

            # Duplicate key in non-kept rows (seed_42 in metrics, B0_cal compare in paired)
            def dup_seed42(rows: List[Dict[str, str]]) -> None:
                hit = next(
                    r for r in rows if r["member"] == "seed_42" and r["experiment"] == "B0_raw"
                )
                rows.append(dict(hit))

            tm, tp = _copy_and_edit(tmp, edit_metrics=dup_seed42)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(tm, tp)

            def dup_b0cal_cmp(rows: List[Dict[str, str]]) -> None:
                hit = next(
                    r
                    for r in rows
                    if r["member"] == "ens3_mean"
                    and r["experiment"] == "B1_soi"
                    and r["compare"] == "B0_cal"
                )
                rows.append(dict(hit))

            tm, tp = _copy_and_edit(tmp, edit_paired=dup_b0cal_cmp)
            with self.assertRaises(ValueError):
                pwi.load_winter_inputs(tm, tp)

    def test_main_rejects_extra_cli_args(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            pwi.main(["--extra"])
        self.assertIn("Usage:", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
