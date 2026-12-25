"""Unit tests for scripts/plot_multimodal.py (pure in-memory + temp-dir only).

Compatible with both unittest and pytest. Skips gracefully when numpy or
matplotlib is unavailable. Formal CLI rejection of .synthetic-plot-input is
verified unconditionally; synthetic rendering occurs only inside temporary
directories with explicit synthetic=True stamping.
"""

from __future__ import annotations

import contextlib
import csv
import io
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from unittest import mock

try:
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_PLOT_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    HAS_PLOT_DEPS = False

REPO_ROOT = Path(__file__).resolve().parent.parent
if HAS_PLOT_DEPS:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import plot_multimodal as pm  # noqa: E402
else:
    pm = None  # type: ignore[assignment]


BANNED_INTERNAL_LABELS: Tuple[str, ...] = (
    "wind_daily",
    "wind_month",
    "wind_shuffled",
    "salt_depth",
    "salt_surface",
    "both_mean",
    "both_surface",
    "both_shift",
    "joint5",
    "swapped5",
    "separate5",
    "shared5",
    "monthly_ocean",
)


# ----------------------------------------------------------- synthetic data ---

def _csv_dump(header: Tuple[str, ...], rows: List[List[str]]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def _fmt_float(val: float) -> str:
    return "" if math.isnan(val) else repr(float(val))


def _csv_parse(text: str) -> Tuple[List[str], List[List[str]]]:
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader)
    return header, [row for row in reader]


def _mutate_row(
    text: str,
    predicate: Callable[[Dict[str, str]], bool],
    mutator: Callable[[Dict[str, str]], None],
) -> str:
    header, rows = _csv_parse(text)
    matched = 0
    out_rows: List[List[str]] = []
    for row in rows:
        rec = dict(zip(header, row))
        if predicate(rec):
            mutator(rec)
            matched += 1
        out_rows.append([rec[col] for col in header])
    if matched == 0:
        raise AssertionError("mutate_row matched no rows")
    return _csv_dump(tuple(header), out_rows)


def _drop_rows(text: str, predicate: Callable[[Dict[str, str]], bool]) -> str:
    header, rows = _csv_parse(text)
    kept = [row for row in rows if not predicate(dict(zip(header, row)))]
    if len(kept) == len(rows):
        raise AssertionError("drop_rows matched no rows")
    return _csv_dump(tuple(header), kept)


def _dup_first_matching_row(text: str, predicate: Callable[[Dict[str, str]], bool]) -> str:
    header, rows = _csv_parse(text)
    out_rows: List[List[str]] = []
    duplicated = False
    for row in rows:
        out_rows.append(row)
        if not duplicated and predicate(dict(zip(header, row))):
            out_rows.append(list(row))
            duplicated = True
    if not duplicated:
        raise AssertionError("dup_first_matching_row matched no rows")
    return _csv_dump(tuple(header), out_rows)


def make_synthetic_csvs(
    *,
    ci_outside_point: bool = False,
    undefined_r_keys: Optional[Set[Tuple[str, int, str]]] = None,
    blank_paired_r_keys: Optional[Set[Tuple[str, str, str, int]]] = None,
) -> Tuple[str, str]:
    """Generate complete valid 1001-row metrics.csv and 1170-row paired.csv strings.

    Values are strictly distinct across variants, steps (20, 60, 120), and
    seasons (JFM..DJF) so any mis-indexing fails assertions immediately.
    """
    undef_r: Set[Tuple[str, int, str]] = set(undefined_r_keys or ())
    blank_pr: Set[Tuple[str, str, str, int]] = set(blank_paired_r_keys or ())

    all_models = list(pm.VARIANTS) + list(pm.BASELINES)
    step_offset = {0: 0.0, 20: 0.025, 60: 0.055, 120: 0.090}
    r_step_offset = {0: 0.0, 20: -0.025, 60: 0.005, 120: 0.032}

    specs: List[Tuple[str, int, int, int]] = []
    for var in pm.VARIANTS:
        v_idx = all_models.index(var)
        trainable = 120 + 7 * v_idx
        for step in pm.STEPS:
            specs.append((var, step, 9, trainable))
    for base in pm.BASELINES:
        specs.append((base, 0, 3, 0))

    metrics_rows: List[List[str]] = []
    metrics_lookup: Dict[Tuple[str, int, str], Tuple[float, float]] = {}

    for var, step, members, trainable in specs:
        v_idx = all_models.index(var)
        v_shift = ((v_idx % 5) - 2) * 0.018 + 0.0023 * v_idx
        s_rmses: List[float] = []
        s_rs: List[float] = []
        s_maes: List[float] = []
        s_biases: List[float] = []
        s_sds: List[float] = []

        for s_idx, season in enumerate(pm.SEASONS):
            rmse = (
                0.62
                + v_shift
                + step_offset[step]
                + 0.018 * math.sin((s_idx + 1) * 0.55)
                + 0.003 * s_idx
            )
            if (var, step, season) in undef_r:
                r_val = math.nan
            else:
                r_val = (
                    0.46
                    + 0.011 * v_idx
                    + r_step_offset[step]
                    + 0.016 * math.cos((s_idx + 1) * 0.45)
                    - 0.007 * s_idx
                )
            mae = 0.78 * rmse
            bias = -0.04 + 0.002 * v_idx + 0.0015 * s_idx + 0.008 * (step == 120)
            sd_ratio = 0.86 + 0.004 * v_idx + 0.003 * s_idx + 0.015 * (step == 60)

            s_rmses.append(rmse)
            s_rs.append(r_val)
            s_maes.append(mae)
            s_biases.append(bias)
            s_sds.append(sd_ratio)
            metrics_lookup[(var, step, season)] = (rmse, r_val)
            metrics_rows.append([
                var, str(step), season, str(pm.N_YEARS), str(pm.N_YEARS),
                str(members), str(trainable),
                _fmt_float(rmse), _fmt_float(r_val), _fmt_float(mae),
                _fmt_float(bias), _fmt_float(sd_ratio),
            ])

        all_rmse = sum(s_rmses) / 12.0
        all_r = math.nan if any(math.isnan(x) for x in s_rs) else sum(s_rs) / 12.0
        all_mae = sum(s_maes) / 12.0
        all_bias = sum(s_biases) / 12.0
        all_sd = sum(s_sds) / 12.0
        metrics_lookup[(var, step, "ALL")] = (all_rmse, all_r)
        metrics_rows.append([
            var, str(step), "ALL", str(pm.N_YEARS), str(pm.N_YEARS * 12),
            str(members), str(trainable),
            _fmt_float(all_rmse), _fmt_float(all_r), _fmt_float(all_mae),
            _fmt_float(all_bias), _fmt_float(all_sd),
        ])

    paired_rows: List[List[str]] = []
    for p_idx, (a, b) in enumerate(pm.PAIRED_PAIRS):
        step_a = 0 if a in pm.BASELINES else pm.PRIMARY_STEP
        step_b = 0 if b in pm.BASELINES else pm.PRIMARY_STEP
        for s_idx, season in enumerate(pm.ALL_SEASONS):
            rmse_a, r_a = metrics_lookup[(a, step_a, season)]
            rmse_b, r_b = metrics_lookup[(b, step_b, season)]
            d_rmse = rmse_a - rmse_b
            d_r = math.nan if (math.isnan(r_a) or math.isnan(r_b)) else (r_a - r_b)
            loo_min = d_rmse - 0.014 - 0.0002 * p_idx
            loo_max = d_rmse + 0.015 + 0.0002 * p_idx
            ex_15 = d_rmse + 0.003 * math.sin(p_idx + s_idx)
            ex_1516 = d_rmse - 0.002 * math.cos(p_idx + s_idx)

            for block in pm.BLOCKS:
                half = 0.018 + 0.002 * block + 0.0003 * s_idx
                rmse_lo = d_rmse - half
                rmse_hi = d_rmse + half
                if ci_outside_point and season == "ALL" and block == pm.PRIMARY_BLOCK:
                    if (a, b) == ("joint", "ocean"):
                        # Point estimate strictly below rmse_low and r_low.
                        rmse_lo = d_rmse + 0.008
                        rmse_hi = d_rmse + 0.026
                    elif (a, b) == ("both", "joint"):
                        # Point estimate strictly above rmse_high and r_high.
                        rmse_lo = d_rmse - 0.026
                        rmse_hi = d_rmse - 0.008

                if math.isnan(d_r) or (a, b, season, block) in blank_pr:
                    dr_out = math.nan
                    r_lo = math.nan
                    r_hi = math.nan
                else:
                    r_half = 0.04 + 0.004 * block
                    r_lo = d_r - r_half
                    r_hi = d_r + r_half
                    dr_out = d_r
                    if ci_outside_point and season == "ALL" and block == pm.PRIMARY_BLOCK:
                        if (a, b) == ("joint", "ocean"):
                            r_lo = d_r + 0.015
                            r_hi = d_r + 0.045
                        elif (a, b) == ("both", "joint"):
                            r_lo = d_r - 0.045
                            r_hi = d_r - 0.015

                paired_rows.append([
                    a, b, season, str(block),
                    _fmt_float(d_rmse), _fmt_float(rmse_lo), _fmt_float(rmse_hi),
                    _fmt_float(dr_out), _fmt_float(r_lo), _fmt_float(r_hi),
                    _fmt_float(loo_min), _fmt_float(loo_max),
                    _fmt_float(ex_15), _fmt_float(ex_1516),
                ])

    return (
        _csv_dump(pm.METRICS_COLUMNS, metrics_rows),
        _csv_dump(pm.PAIRED_COLUMNS, paired_rows),
    )


def parse_png_dpi(data: bytes) -> Tuple[float, float]:
    """Read PNG signature and pHYs chunk to return (dpi_x, dpi_y)."""
    sig = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(sig):
        raise AssertionError("not a PNG file (bad magic bytes)")
    offset = len(sig)
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        ctype = data[offset + 4:offset + 8]
        start = offset + 8
        end = start + length
        if end + 4 > len(data):
            raise AssertionError("truncated PNG chunk")
        chunk_data = data[start:end]
        if ctype == b"pHYs":
            if length != 9:
                raise AssertionError("unexpected pHYs length %d" % length)
            ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk_data)
            if unit != 1:
                raise AssertionError("pHYs unit is not pixels per meter: %d" % unit)
            return ppu_x * 0.0254, ppu_y * 0.0254
        if ctype == b"IEND":
            break
        offset = end + 4
    raise AssertionError("PNG pHYs chunk not found")


def _collect_figure_text(fig: Any) -> str:
    parts: List[str] = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        parts.append(ax.get_title(loc="left"))
        parts.append(ax.get_title(loc="center"))
        parts.append(ax.get_title(loc="right"))
        parts.append(ax.get_xlabel())
        parts.append(ax.get_ylabel())
        parts.extend(t.get_text() for t in ax.texts)
        parts.extend(t.get_text() for t in ax.get_xticklabels())
        parts.extend(t.get_text() for t in ax.get_yticklabels())
        leg = ax.get_legend()
        if leg is not None:
            parts.extend(t.get_text() for t in leg.get_texts())
    for leg in fig.legends:
        parts.extend(t.get_text() for t in leg.get_texts())
    return "\n".join(parts)


# -------------------------------------------------------------------- tests ---

@unittest.skipUnless(HAS_PLOT_DEPS, "requires numpy and matplotlib")
class TestSyntheticGuardAndCLI(unittest.TestCase):
    def test_marker_in_scores_dir_rejected(self) -> None:
        m_text, p_text = make_synthetic_csvs()
        with tempfile.TemporaryDirectory() as tmp:
            scores = Path(tmp) / "scores"
            out = Path(tmp) / "out"
            scores.mkdir()
            (scores / "metrics.csv").write_text(m_text, encoding="utf-8")
            (scores / "paired.csv").write_text(p_text, encoding="utf-8")
            (scores / pm.SYNTHETIC_MARKER).write_text("synthetic\n", encoding="utf-8")

            with self.assertRaises(pm.PlotDataError):
                pm.main(["--scores", str(scores), "--out", str(out)])
            self.assertFalse(out.exists())

            stderr = io.StringIO()
            with mock.patch.object(
                sys, "argv", ["plot_multimodal.py", "--scores", str(scores), "--out", str(out)]
            ), contextlib.redirect_stderr(stderr):
                code = pm._cli()
            self.assertEqual(code, 1)
            err_out = stderr.getvalue()
            self.assertIn(pm.SYNTHETIC_MARKER, err_out)
            self.assertNotIn("Traceback", err_out)
            self.assertNotIn(str(tmp), err_out)
            self.assertFalse(out.exists())

    def test_marker_in_out_dir_rejected(self) -> None:
        m_text, p_text = make_synthetic_csvs()
        with tempfile.TemporaryDirectory() as tmp:
            scores = Path(tmp) / "scores"
            out = Path(tmp) / "out"
            scores.mkdir()
            out.mkdir()
            (scores / "metrics.csv").write_text(m_text, encoding="utf-8")
            (scores / "paired.csv").write_text(p_text, encoding="utf-8")
            (out / pm.SYNTHETIC_MARKER).write_text("synthetic\n", encoding="utf-8")

            with self.assertRaises(pm.PlotDataError):
                pm.main(["--scores", str(scores), "--out", str(out)])
            for fname in pm.FIGURE_FILES:
                self.assertFalse((out / fname).exists())

            stderr = io.StringIO()
            with mock.patch.object(
                sys, "argv", ["plot_multimodal.py", "--scores", str(scores), "--out", str(out)]
            ), contextlib.redirect_stderr(stderr):
                code = pm._cli()
            self.assertEqual(code, 1)
            err_out = stderr.getvalue()
            self.assertNotIn("Traceback", err_out)
            self.assertNotIn(str(tmp), err_out)
            for fname in pm.FIGURE_FILES:
                self.assertFalse((out / fname).exists())

    def test_cli_missing_file_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scores = Path(tmp) / "empty_scores"
            out = Path(tmp) / "out"
            scores.mkdir()
            stderr = io.StringIO()
            with mock.patch.object(
                sys, "argv", ["plot_multimodal.py", "--scores", str(scores), "--out", str(out)]
            ), contextlib.redirect_stderr(stderr):
                code = pm._cli()
            self.assertEqual(code, 1)
            err_out = stderr.getvalue()
            self.assertIn("metrics.csv", err_out)
            self.assertNotIn("Traceback", err_out)
            self.assertNotIn(str(tmp), err_out)

    def test_out_path_regular_file_rejected(self) -> None:
        m_text, p_text = make_synthetic_csvs()
        with tempfile.TemporaryDirectory() as tmp:
            scores = Path(tmp) / "scores"
            out_file = Path(tmp) / "out_file"
            scores.mkdir()
            (scores / "metrics.csv").write_text(m_text, encoding="utf-8")
            (scores / "paired.csv").write_text(p_text, encoding="utf-8")
            out_file.write_text("not a directory\n", encoding="utf-8")
            with self.assertRaises(pm.PlotDataError):
                pm.main(["--scores", str(scores), "--out", str(out_file)])


@unittest.skipUnless(HAS_PLOT_DEPS, "requires numpy and matplotlib")
class TestSchemaValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.m_text, self.p_text = make_synthetic_csvs()
        self.m_map = pm.parse_metrics_text(self.m_text)
        self.p_map = pm.parse_paired_text(self.p_text, self.m_map)

    def test_complete_valid_counts_and_bom(self) -> None:
        self.assertEqual(len(self.m_map), 1001)
        self.assertEqual(len(self.p_map), 1170)
        bom_map = pm.parse_metrics_text("\ufeff" + self.m_text)
        self.assertEqual(len(bom_map), 1001)

    def test_csv_structure_rejections(self) -> None:
        bad_inputs = [
            "",
            "   \n",
            ",".join(pm.METRICS_COLUMNS) + "\n",
            ",".join(pm.METRICS_COLUMNS[:-1]) + "\n" + "a," * (len(pm.METRICS_COLUMNS) - 2) + "a\n",
            "variant,variant," + ",".join(pm.METRICS_COLUMNS[2:]) + "\n",
        ]
        for bad in bad_inputs:
            with self.assertRaises(pm.PlotDataError):
                pm.parse_metrics_text(bad)
        # Wrong row width
        lines = self.m_text.splitlines()
        lines[1] = lines[1] + ",extra"
        with self.assertRaises(pm.PlotDataError):
            pm.parse_metrics_text("\n".join(lines) + "\n")

    def test_metrics_key_and_step_rejections(self) -> None:
        cases = [
            _drop_rows(self.m_text, lambda r: r["variant"] == "joint" and r["step"] == "60" and r["season"] == "JFM"),
            _dup_first_matching_row(self.m_text, lambda r: r["variant"] == "ocean" and r["step"] == "60" and r["season"] == "DJF"),
            _mutate_row(self.m_text, lambda r: r["variant"] == "joint" and r["step"] == "60" and r["season"] == "JFM", lambda r: r.__setitem__("variant", "unknown_v")),
            _mutate_row(self.m_text, lambda r: r["variant"] == "joint" and r["step"] == "60" and r["season"] == "JFM", lambda r: r.__setitem__("season", "XYZ")),
            _mutate_row(self.m_text, lambda r: r["variant"] == "monthly_ocean" and r["season"] == "JFM", lambda r: r.__setitem__("step", "60")),
            _mutate_row(self.m_text, lambda r: r["variant"] == "joint" and r["step"] == "20" and r["season"] == "JFM", lambda r: r.__setitem__("step", "0")),
        ]
        for bad in cases:
            with self.assertRaises(pm.PlotDataError):
                pm.parse_metrics_text(bad)

    def test_metrics_metadata_and_value_rejections(self) -> None:
        jfm_joint = lambda r: r["variant"] == "joint" and r["step"] == "60" and r["season"] == "JFM"  # noqa: E731
        all_joint = lambda r: r["variant"] == "joint" and r["step"] == "60" and r["season"] == "ALL"  # noqa: E731
        jfm_raw = lambda r: r["variant"] == "raw" and r["season"] == "JFM"  # noqa: E731
        cases = [
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("n_years", "17")),
            _mutate_row(self.m_text, all_joint, lambda r: r.__setitem__("windows", "18")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("windows", "216")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("members", "3")),
            _mutate_row(self.m_text, jfm_raw, lambda r: r.__setitem__("members", "9")),
            _mutate_row(self.m_text, lambda r: r["variant"] == "joint", lambda r: r.__setitem__("trainable", "0")),
            _mutate_row(self.m_text, lambda r: r["variant"] == "raw", lambda r: r.__setitem__("trainable", "10")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("trainable", "999")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("rmse", "nan")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("rmse", "inf")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("rmse", "")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("rmse", "0.1_2")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("rmse", "-0.01")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("r", "1.05")),
            _mutate_row(self.m_text, jfm_joint, lambda r: r.__setitem__("r", "-1.01")),
            _mutate_row(self.m_text, all_joint, lambda r: r.__setitem__("rmse", repr(float(r["rmse"]) + 1e-4))),
            _mutate_row(self.m_text, all_joint, lambda r: r.__setitem__("r", repr(float(r["r"]) + 1e-4))),
            _mutate_row(self.m_text, all_joint, lambda r: r.__setitem__("r", "")),
        ]
        for bad in cases:
            with self.assertRaises(pm.PlotDataError):
                pm.parse_metrics_text(bad)

        for bad_int in ("01", "+1", "-1"):
            with self.assertRaises(pm.PlotDataError):
                pm.parse_int(bad_int, "metrics.csv", "test", "step", 0, 120)

        # Finite ALL.r when a seasonal r is blank must fail.
        m_undef, _ = make_synthetic_csvs(undefined_r_keys={("joint", 60, "DJF")})
        bad_all_r = _mutate_row(m_undef, all_joint, lambda r: r.__setitem__("r", "0.5"))
        with self.assertRaises(pm.PlotDataError):
            pm.parse_metrics_text(bad_all_r)

    def test_paired_rejections(self) -> None:
        target = lambda r: r["a"] == "joint" and r["b"] == "ocean" and r["season"] == "ALL" and r["block_years"] == "3"  # noqa: E731
        cases = [
            _drop_rows(self.p_text, target),
            _dup_first_matching_row(self.p_text, target),
            _mutate_row(self.p_text, target, lambda r: r.__setitem__("rmse_low", repr(float(r["rmse_high"]) + 0.01))),
            _mutate_row(self.p_text, target, lambda r: r.__setitem__("r_low", repr(float(r["r_high"]) + 0.01))),
            _mutate_row(self.p_text, target, lambda r: r.__setitem__("loo_min", repr(float(r["loo_max"]) + 0.01))),
            _mutate_row(self.p_text, target, lambda r: r.__setitem__("delta_r", "")),
            _mutate_row(self.p_text, target, lambda r: r.__setitem__("excl_2015", repr(float(r["excl_2015"]) + 0.01))),
            _mutate_row(
                self.p_text,
                lambda r: r["a"] == "joint" and r["b"] == "ocean" and r["season"] == "ALL",
                lambda r: r.__setitem__("excl_2015", repr(float(r["loo_max"]) + 0.05)),
            ),
            _mutate_row(self.p_text, target, lambda r: r.__setitem__("a", "unknown_a")),
            _mutate_row(self.p_text, target, lambda r: (r.__setitem__("a", "ocean"), r.__setitem__("b", "joint"))),
        ]
        for bad in cases:
            with self.assertRaises(pm.PlotDataError):
                pm.parse_paired_text(bad, self.m_map)


@unittest.skipUnless(HAS_PLOT_DEPS, "requires numpy and matplotlib")
class TestSemanticsAndFormatting(unittest.TestCase):
    def test_percentile_ci_outside_point_accepted(self) -> None:
        m_text, p_text = make_synthetic_csvs(ci_outside_point=True)
        m_map = pm.parse_metrics_text(m_text)
        p_map = pm.parse_paired_text(p_text, m_map)

        jo = p_map[("joint", "ocean", "ALL", 3)]
        bj = p_map[("both", "joint", "ALL", 3)]
        self.assertLess(jo["delta_rmse"], jo["rmse_low"])
        self.assertGreater(bj["delta_rmse"], bj["rmse_high"])
        self.assertLess(jo["delta_r"], jo["r_low"])
        self.assertGreater(bj["delta_r"], bj["r_high"])

        effects = pm.extract_source_effects(p_map)
        fig = pm.build_source_effects_figure(effects, synthetic=False)
        try:
            ax = fig.axes[0]
            x0, x1 = ax.get_xlim()
            for row in effects:
                for val in (row["delta_rmse"], row["rmse_low"], row["rmse_high"]):
                    self.assertGreater(val, x0)
                    self.assertLess(val, x1)
        finally:
            plt.close(fig)

    def test_sign_and_direction_enforced(self) -> None:
        m_text, p_text = make_synthetic_csvs()
        m_map = pm.parse_metrics_text(m_text)
        p_map = pm.parse_paired_text(p_text, m_map)

        for a, b in (("joint", "ocean"), ("both", "joint"), ("both", "raw"), ("both", "ocean")):
            flipped = _mutate_row(
                p_text,
                lambda r, a=a, b=b: r["a"] == a and r["b"] == b and r["season"] == "ALL" and r["block_years"] == "3",
                lambda r: r.__setitem__("delta_rmse", repr(-float(r["delta_rmse"]))),
            )
            with self.assertRaises(pm.PlotDataError):
                pm.parse_paired_text(flipped, m_map)

        effects = pm.extract_source_effects(p_map)
        self.assertEqual(len(effects), 12)
        pairs = [(row["a"], row["b"]) for row in effects]
        self.assertEqual(pairs[:3], [("joint", "ocean"), ("both", "joint"), ("both", "ocean")])
        self.assertNotIn(("both", "raw"), pairs)
        groups = []
        for row in effects:
            if not groups or groups[-1] != row["group"]:
                groups.append(row["group"])
            a, b = row["a"], row["b"]
            sa = 0 if a in pm.BASELINES else pm.PRIMARY_STEP
            sb = 0 if b in pm.BASELINES else pm.PRIMARY_STEP
            expected = m_map[(a, sa, "ALL")]["rmse"] - m_map[(b, sb, "ALL")]["rmse"]
            self.assertAlmostEqual(row["delta_rmse"], expected, places=12)
        self.assertEqual(groups, ["Added sources", "Wind and salinity", "Structure and controls"])

    def test_source_effects_xlim_ignores_unplotted_raw(self) -> None:
        m_text, p_text = make_synthetic_csvs()
        raw_shift = 0.80
        raw_season_rmse: List[float] = []
        raw_season_mae: List[float] = []

        header_m, rows_m = _csv_parse(m_text)
        updated_m_rows: List[List[str]] = []
        for row in rows_m:
            rec = dict(zip(header_m, row))
            if rec["variant"] == "raw" and rec["season"] != "ALL":
                new_rmse = float(rec["rmse"]) + raw_shift
                new_mae = 0.78 * new_rmse
                raw_season_rmse.append(new_rmse)
                raw_season_mae.append(new_mae)
                rec["rmse"] = repr(new_rmse)
                rec["mae"] = repr(new_mae)
            updated_m_rows.append([rec[col] for col in header_m])
        all_raw_rmse = sum(raw_season_rmse) / 12.0
        all_raw_mae = sum(raw_season_mae) / 12.0
        m_text_raw = _csv_dump(tuple(header_m), updated_m_rows)
        m_text_raw = _mutate_row(
            m_text_raw,
            lambda r: r["variant"] == "raw" and r["season"] == "ALL",
            lambda r: (
                r.__setitem__("rmse", repr(all_raw_rmse)),
                r.__setitem__("mae", repr(all_raw_mae)),
            ),
        )
        m_map = pm.parse_metrics_text(m_text_raw)

        header_p, rows_p = _csv_parse(p_text)
        updated_p_rows: List[List[str]] = []
        for row in rows_p:
            rec = dict(zip(header_p, row))
            if rec["a"] == "raw" or rec["b"] == "raw":
                a, b, season = rec["a"], rec["b"], rec["season"]
                sa = 0 if a in pm.BASELINES else pm.PRIMARY_STEP
                sb = 0 if b in pm.BASELINES else pm.PRIMARY_STEP
                d_rmse = m_map[(a, sa, season)]["rmse"] - m_map[(b, sb, season)]["rmse"]
                rec["delta_rmse"] = repr(d_rmse)
                rec["rmse_low"] = repr(d_rmse - 0.02)
                rec["rmse_high"] = repr(d_rmse + 0.02)
                rec["loo_min"] = repr(d_rmse - 0.015)
                rec["loo_max"] = repr(d_rmse + 0.015)
                rec["excl_2015"] = repr(d_rmse)
                rec["excl_2015_16"] = repr(d_rmse)
            updated_p_rows.append([rec[col] for col in header_p])
        p_text_raw = _csv_dump(tuple(header_p), updated_p_rows)
        p_map = pm.parse_paired_text(p_text_raw, m_map)

        self.assertGreater(abs(p_map[("both", "raw", "ALL", 3)]["delta_rmse"]), 0.70)
        effects = pm.extract_source_effects(p_map)
        fig = pm.build_source_effects_figure(effects, synthetic=False)
        try:
            x0, x1 = fig.axes[0].get_xlim()
            self.assertLess(x1 - x0, 0.35)
        finally:
            plt.close(fig)

    def test_format_signed_3dec_edge_cases(self) -> None:
        self.assertEqual(pm.format_signed_3dec(0.0), "0.000")
        self.assertEqual(pm.format_signed_3dec(-0.0), "0.000")
        self.assertEqual(pm.format_signed_3dec(-0.0001), "0.000")
        self.assertEqual(pm.format_signed_3dec(-0.00049), "0.000")
        self.assertEqual(pm.format_signed_3dec(0.00049), "0.000")
        self.assertEqual(pm.format_signed_3dec(-0.0005), "\u22120.001")
        self.assertEqual(pm.format_signed_3dec(0.0005), "+0.001")
        self.assertEqual(pm.format_signed_3dec(-0.0124), "\u22120.012")
        self.assertEqual(pm.format_signed_3dec(0.0124), "+0.012")

    def test_reordered_effects_rejected(self) -> None:
        m_text, p_text = make_synthetic_csvs()
        m_map = pm.parse_metrics_text(m_text)
        p_map = pm.parse_paired_text(p_text, m_map)
        effects = pm.extract_source_effects(p_map)
        reordered = [effects[1], effects[0]] + effects[2:]
        with self.assertRaises(pm.PlotDataError):
            pm.build_source_effects_figure(reordered, synthetic=False)

    def test_season_and_step_mapping_plus_undefined_r(self) -> None:
        undef_keys = {("joint", 60, "JJA"), ("both", 60, "DJF")}
        blank_pr = {("joint", "ocean", "JFM", 3)}
        m_text, p_text = make_synthetic_csvs(
            undefined_r_keys=undef_keys,
            blank_paired_r_keys=blank_pr,
        )
        m_map = pm.parse_metrics_text(m_text)
        p_map = pm.parse_paired_text(p_text, m_map)

        # Blank paired r-CI when metric r is finite is allowed.
        self.assertTrue(math.isnan(p_map[("joint", "ocean", "JFM", 3)]["delta_r"]))

        # Finite paired delta_r when metric r is undefined must fail.
        bad_p = _mutate_row(
            p_text,
            lambda r: r["a"] == "joint" and r["b"] == "ocean" and r["season"] == "JJA" and r["block_years"] == "3",
            lambda r: (
                r.__setitem__("delta_r", "0.01"),
                r.__setitem__("r_low", "-0.02"),
                r.__setitem__("r_high", "0.04"),
            ),
        )
        with self.assertRaises(pm.PlotDataError):
            pm.parse_paired_text(bad_p, m_map)

        series_list = pm.extract_joint_seasons(m_map)
        self.assertEqual(len(series_list), 4)
        for item in series_list:
            self.assertEqual(item["r"].shape, (12,))
            self.assertEqual(item["rmse"].shape, (12,))
            want_step = 0 if item["variant"] == "monthly_ocean" else 60
            self.assertEqual(item["step"], want_step)
            for idx, season in enumerate(pm.SEASONS):
                self.assertAlmostEqual(
                    item["rmse"][idx],
                    m_map[(item["variant"], want_step, season)]["rmse"],
                    places=12,
                )
            if item["variant"] in ("ocean", "joint", "both"):
                # Ensure step 60 values strictly differ from steps 20 and 120.
                self.assertGreater(
                    abs(item["rmse"][0] - m_map[(item["variant"], 20, "JFM")]["rmse"]),
                    1e-3,
                )
                self.assertGreater(
                    abs(item["rmse"][0] - m_map[(item["variant"], 120, "JFM")]["rmse"]),
                    1e-3,
                )

        joint_item = next(s for s in series_list if s["variant"] == "joint")
        both_item = next(s for s in series_list if s["variant"] == "both")
        self.assertTrue(math.isnan(joint_item["r"][pm.SEASONS.index("JJA")]))
        self.assertTrue(math.isnan(both_item["r"][pm.SEASONS.index("DJF")]))

        fig = pm.build_joint_seasons_figure(series_list, synthetic=False)
        try:
            all_text = _collect_figure_text(fig)
            self.assertIn("gaps", all_text.lower())
            self.assertIn("JJA", all_text)
            self.assertIn("DJF", all_text)
        finally:
            plt.close(fig)

    def test_all_nan_r_does_not_crash(self) -> None:
        all_undef = {
            (var, step, season)
            for var in ("ocean", "joint", "both", "monthly_ocean")
            for step in ((0,) if var == "monthly_ocean" else (60,))
            for season in pm.SEASONS
        }
        m_text, _ = make_synthetic_csvs(undefined_r_keys=all_undef)
        m_map = pm.parse_metrics_text(m_text)
        series_list = pm.extract_joint_seasons(m_map)
        fig = pm.build_joint_seasons_figure(series_list, synthetic=False)
        try:
            self.assertEqual(len(fig.axes), 2)
            y0, y1 = fig.axes[0].get_ylim()
            self.assertLess(y0, y1)
        finally:
            plt.close(fig)


@unittest.skipUnless(HAS_PLOT_DEPS, "requires numpy and matplotlib")
class TestSyntheticRendering(unittest.TestCase):
    def test_render_pngs_and_inspect_figures(self) -> None:
        m_text, p_text = make_synthetic_csvs(
            ci_outside_point=True,
            undefined_r_keys={("joint", 60, "JJA")},
        )
        m_map = pm.parse_metrics_text(m_text)
        p_map = pm.parse_paired_text(p_text, m_map)
        effects = pm.extract_source_effects(p_map)
        series_list = pm.extract_joint_seasons(m_map)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / pm.FIGURE_FILES[0]
            p2 = Path(tmp) / pm.FIGURE_FILES[1]
            pm.plot_source_effects(effects, p1, synthetic=True)
            pm.plot_joint_seasons(series_list, p2, synthetic=True)

            for path in (p1, p2):
                self.assertTrue(path.is_file())
                data = path.read_bytes()
                self.assertGreater(len(data), 0)
                dpi_x, dpi_y = parse_png_dpi(data)
                self.assertGreaterEqual(dpi_x, 220.0)
                self.assertGreaterEqual(dpi_y, 220.0)

        # Inspect source_effects figure with synthetic=True
        fig1 = pm.build_source_effects_figure(effects, synthetic=True)
        try:
            self.assertEqual(len(fig1.axes), 1)
            txt1 = _collect_figure_text(fig1)
            low1 = txt1.lower()
            self.assertIn("ni\u00f1o3.4", low1)
            self.assertIn("12-season mean", low1)
            self.assertIn("\u0394RMSE", txt1)
            self.assertIn("negative", low1)
            self.assertIn("Added sources", txt1)
            self.assertIn("All sources \u2212 Adapted ocean", txt1)
            self.assertNotIn("Frozen ocean", txt1)
            yticks1 = [t.get_text() for t in fig1.axes[0].get_yticklabels()]
            self.assertEqual(len(yticks1), 12)
            self.assertIn("(primary)", yticks1[0])
            self.assertIn("(primary)", yticks1[1])
            self.assertIn("(cumulative)", yticks1[2])
            for lbl in yticks1[3:]:
                self.assertNotIn("(primary)", lbl)
            flat1 = " ".join(txt1.split())
            self.assertIn("prespecified primary comparisons", flat1)
            self.assertIn("unadjusted 95%", flat1)
            self.assertIn("paired 3-year circular block-bootstrap", flat1)
            for token in ("2000\u20132017", "lead 7", "18", "3 \u00d7 3", "step 60"):
                self.assertIn(token, txt1)
            for banned in BANNED_INTERNAL_LABELS:
                self.assertNotIn(banned, txt1)
            syn_texts = [t for t in fig1.texts if pm.SYNTHETIC_BANNER in t.get_text()]
            self.assertGreaterEqual(len(syn_texts), 2)
            self.assertTrue(any(t.get_fontsize() >= 14 for t in syn_texts))
        finally:
            plt.close(fig1)

        # Inspect source_effects figure with synthetic=False (in memory only)
        fig1_clean = pm.build_source_effects_figure(effects, synthetic=False)
        try:
            self.assertNotIn(pm.SYNTHETIC_BANNER, _collect_figure_text(fig1_clean))
        finally:
            plt.close(fig1_clean)

        # Inspect joint_seasons figure with synthetic=True
        fig2 = pm.build_joint_seasons_figure(series_list, synthetic=True)
        try:
            self.assertEqual(len(fig2.axes), 2)
            ax_r, ax_e = fig2.axes
            ticks = [t.get_text() for t in ax_e.get_xticklabels()]
            self.assertEqual(ticks, list(pm.SEASONS))
            self.assertNotIn("ALL", ticks)
            y0, y1 = ax_e.get_ylim()
            self.assertLess(y0, y1)
            leg = ax_r.get_legend()
            self.assertIsNotNone(leg)
            leg_texts = [t.get_text() for t in leg.get_texts()]
            self.assertEqual(len(leg_texts), 4)
            self.assertIn("Season-specific ocean (3 seeds)", leg_texts)

            txt2 = _collect_figure_text(fig2)
            flat2 = " ".join(txt2.split())
            self.assertNotIn("Monthly ocean baseline", txt2)
            self.assertIn("FNO+Transformer", flat2)
            self.assertIn("trained independently for each target season", flat2)
            for token in ("2000\u20132017", "lead 7", "18", "3 \u00d7 3", "step 60"):
                self.assertIn(token, txt2)
            self.assertIn("gaps", txt2.lower())
            syn_texts = [t for t in fig2.texts if pm.SYNTHETIC_BANNER in t.get_text()]
            self.assertGreaterEqual(len(syn_texts), 2)
            self.assertTrue(any(t.get_fontsize() >= 14 for t in syn_texts))
        finally:
            plt.close(fig2)

        # Inspect joint_seasons figure with synthetic=False (in memory only)
        fig2_clean = pm.build_joint_seasons_figure(series_list, synthetic=False)
        try:
            self.assertNotIn(pm.SYNTHETIC_BANNER, _collect_figure_text(fig2_clean))
        finally:
            plt.close(fig2_clean)


if __name__ == "__main__":
    unittest.main()
