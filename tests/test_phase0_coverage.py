"""Synthetic unit tests for scripts/phase0_coverage.py.

All tests construct self-contained synthetic CSV inputs inside temporary
directories and never read real climate datasets or repository result tables.
"""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase0_coverage  # noqa: E402

CellKey = Tuple[int, int]
CellMetrics = Tuple[float, float]
SeriesMap = Dict[CellKey, CellMetrics]


def _make_constant_series(
    leads: Sequence[int], r_val: float, rmse_val: float
) -> SeriesMap:
    return {
        (lead, month): (r_val, rmse_val)
        for lead in leads
        for month in phase0_coverage.MONTHS
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_grid_rows(
    post_cells: SeriesMap, ham_cells: SeriesMap
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Include valid lead=1 rows (target_months=2) and a 'zero' row with empty r
    for month in phase0_coverage.MONTHS:
        season_2m = phase0_coverage.SEASONS_2M[month - 1]
        rows.append(
            {
                "lead": "1",
                "month": str(month),
                "season": season_2m,
                "target_months": "2",
                "method": "post",
                "n": "34",
                "r": "0.9",
                "rmse": "0.25",
                "mae": "0.2",
                "bias": "0.0",
                "sd_ratio": "1.0",
            }
        )
        rows.append(
            {
                "lead": "1",
                "month": str(month),
                "season": season_2m,
                "target_months": "2",
                "method": "ham",
                "n": "34",
                "r": "0.85",
                "rmse": "0.3",
                "mae": "0.25",
                "bias": "0.0",
                "sd_ratio": "1.0",
            }
        )
    rows.append(
        {
            "lead": "1",
            "month": "1",
            "season": "JF",
            "target_months": "2",
            "method": "zero",
            "n": "34",
            "r": "",
            "rmse": "1.0",
            "mae": "0.8",
            "bias": "0.0",
            "sd_ratio": "0.0",
        }
    )
    rows.append(
        {
            "lead": "2",
            "month": "1",
            "season": "JFM",
            "target_months": "3",
            "method": "zero",
            "n": "34",
            "r": "",
            "rmse": "1.0",
            "mae": "0.8",
            "bias": "0.0",
            "sd_ratio": "0.0",
        }
    )

    for lead in phase0_coverage.FULL_LEADS:
        for month in phase0_coverage.MONTHS:
            season = phase0_coverage.SEASONS_3M[month - 1]
            for method, cmap in (("post", post_cells), ("ham", ham_cells)):
                r_val, rmse_val = cmap[(lead, month)]
                rows.append(
                    {
                        "lead": str(lead),
                        "month": str(month),
                        "season": season,
                        "target_months": "3",
                        "method": method,
                        "n": "34",
                        "r": repr(r_val),
                        "rmse": repr(rmse_val),
                        "mae": "0.2",
                        "bias": "0.0",
                        "sd_ratio": "1.0",
                    }
                )
    return rows


def _build_duration_rows(
    series_by_key: Dict[Tuple[str, str], SeriesMap]
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Include a non-required pre row to mirror real table structure
    rows.append(
        {
            "lead": "13",
            "month": "1",
            "season": "JFM",
            "method": "plain24",
            "stage": "pre",
            "n_years": "34",
            "r": "0.5",
            "rmse": "0.6",
            "bias": "0.0",
            "sd_ratio": "0.9",
        }
    )
    for lead in phase0_coverage.DURATION_LEADS:
        for month in phase0_coverage.MONTHS:
            season = phase0_coverage.SEASONS_3M[month - 1]
            for method, stage in phase0_coverage.DURATION_REQUIRED_SERIES:
                r_val, rmse_val = series_by_key[(method, stage)][(lead, month)]
                rows.append(
                    {
                        "lead": str(lead),
                        "month": str(month),
                        "season": season,
                        "method": method,
                        "stage": stage,
                        "n_years": "34",
                        "r": repr(r_val),
                        "rmse": repr(rmse_val),
                        "bias": "0.0",
                        "sd_ratio": "1.0",
                    }
                )
    return rows


def _build_horizon_rows(
    series_by_key: Dict[Tuple[str, str], SeriesMap]
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Include a non-required reference row to mirror real table structure
    rows.append(
        {
            "dataset": "godas",
            "lead": "2",
            "month": "1",
            "season": "JFM",
            "method": "persistence",
            "stage": "ref",
            "n_years": "34",
            "r": "0.4",
            "rmse": "0.7",
            "bias": "0.0",
            "mae": "0.5",
            "sd_ratio": "1.0",
            "obs_sd": "1.0",
            "pred_sd": "1.0",
            "murphy_bias": "0.0",
            "murphy_scale": "0.0",
            "murphy_unexplained": "0.49",
        }
    )
    for lead in phase0_coverage.FULL_LEADS:
        for month in phase0_coverage.MONTHS:
            season = phase0_coverage.SEASONS_3M[month - 1]
            for method, stage in phase0_coverage.HORIZON_REQUIRED_SERIES:
                r_val, rmse_val = series_by_key[(method, stage)][(lead, month)]
                rows.append(
                    {
                        "dataset": "godas",
                        "lead": str(lead),
                        "month": str(month),
                        "season": season,
                        "method": method,
                        "stage": stage,
                        "n_years": "34",
                        "r": repr(r_val),
                        "rmse": repr(rmse_val),
                        "bias": "0.0",
                        "mae": "0.2",
                        "sd_ratio": "1.0",
                        "obs_sd": "1.0",
                        "pred_sd": "1.0",
                        "murphy_bias": "0.0",
                        "murphy_scale": "0.0",
                        "murphy_unexplained": "0.1",
                    }
                )
    return rows


def _write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_synthetic_root(
    root_dir: Path,
    grid_post: Optional[SeriesMap] = None,
    grid_ham: Optional[SeriesMap] = None,
    horizon_xro: Optional[SeriesMap] = None,
    horizon_old: Optional[SeriesMap] = None,
    horizon_ham: Optional[SeriesMap] = None,
    duration_plain24: Optional[SeriesMap] = None,
    duration_plain08: Optional[SeriesMap] = None,
    duration_drop24: Optional[SeriesMap] = None,
    duration_drop08: Optional[SeriesMap] = None,
    duration_xro_early: Optional[SeriesMap] = None,
    duration_ham: Optional[SeriesMap] = None,
    mutate_grid: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    mutate_duration: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    mutate_horizon: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
) -> None:
    base_ham = (
        grid_ham
        if grid_ham is not None
        else _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 0.5)
    )
    base_post = (
        grid_post
        if grid_post is not None
        else _make_constant_series(phase0_coverage.FULL_LEADS, 0.45, 0.55)
    )
    base_xro = (
        horizon_xro
        if horizon_xro is not None
        else _make_constant_series(phase0_coverage.FULL_LEADS, 0.75, 0.25)
    )

    dur_ham = (
        duration_ham
        if duration_ham is not None
        else {
            k: base_ham[k]
            for k in base_ham
            if k[0] in phase0_coverage.DURATION_LEADS
        }
    )
    dur_plain24 = (
        duration_plain24
        if duration_plain24 is not None
        else {
            k: base_post[k]
            for k in base_post
            if k[0] in phase0_coverage.DURATION_LEADS
        }
    )
    dur_win = _make_constant_series(phase0_coverage.DURATION_LEADS, 0.8, 0.2)

    grid_rows = _build_grid_rows(base_post, base_ham)
    if mutate_grid is not None:
        mutate_grid(grid_rows)

    duration_rows = _build_duration_rows(
        {
            ("plain24", "ft"): dur_plain24,
            ("plain08", "ft"): duration_plain08 or dur_win,
            ("drop24", "ft"): duration_drop24 or dur_win,
            ("drop08", "ft"): duration_drop08 or dur_win,
            ("xro_early", "ref"): duration_xro_early or dur_win,
            ("ham", "ref"): dur_ham,
        }
    )
    if mutate_duration is not None:
        mutate_duration(duration_rows)

    horizon_rows = _build_horizon_rows(
        {
            ("xro", "post"): base_xro,
            ("old", "post"): horizon_old if horizon_old is not None else base_post,
            ("ham", "ref"): horizon_ham if horizon_ham is not None else base_ham,
        }
    )
    if mutate_horizon is not None:
        mutate_horizon(horizon_rows)

    _write_csv(
        root_dir / phase0_coverage.GRID_REL_PATH,
        (
            "lead",
            "month",
            "season",
            "target_months",
            "method",
            "n",
            "r",
            "rmse",
            "mae",
            "bias",
            "sd_ratio",
        ),
        grid_rows,
    )
    _write_csv(
        root_dir / phase0_coverage.DURATION_REL_PATH,
        (
            "lead",
            "month",
            "season",
            "method",
            "stage",
            "n_years",
            "r",
            "rmse",
            "bias",
            "sd_ratio",
        ),
        duration_rows,
    )
    _write_csv(
        root_dir / phase0_coverage.HORIZON_REL_PATH,
        (
            "dataset",
            "lead",
            "month",
            "season",
            "method",
            "stage",
            "n_years",
            "r",
            "rmse",
            "bias",
            "mae",
            "sd_ratio",
            "obs_sd",
            "pred_sd",
            "murphy_bias",
            "murphy_scale",
            "murphy_unexplained",
        ),
        horizon_rows,
    )


class TestPhase0Coverage(unittest.TestCase):
    def test_separate_wins_cannot_be_merged(self) -> None:
        ham = _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 0.5)

        # 1. Cell-level separate wins (checkerboard: half r-only, half rmse-only)
        cell_split: SeriesMap = {}
        for lead in phase0_coverage.FULL_LEADS:
            for month in phase0_coverage.MONTHS:
                if (lead + month) % 2 == 0:
                    cell_split[(lead, month)] = (0.75, 0.75)
                else:
                    cell_split[(lead, month)] = (0.25, 0.25)
        res_cell = phase0_coverage.evaluate_comparison(
            "cell_split",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            cell_split,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_cell["r_win_cells"], 132)
        self.assertEqual(res_cell["rmse_win_cells"], 132)
        self.assertEqual(res_cell["joint_win_cells"], 0)
        self.assertEqual(res_cell["joint_win_leads"], 0)
        self.assertEqual(res_cell["joint_win_seasons"], 0)
        self.assertFalse(res_cell["global_joint_improved"])
        self.assertEqual(res_cell["coverage_status"], "NOT_MET")

        # 2. Lead-level separate wins: leads 2..12 win r only, leads 13..23 win rmse only
        lead_split: SeriesMap = {}
        for lead in phase0_coverage.FULL_LEADS:
            for month in phase0_coverage.MONTHS:
                if lead <= 12:
                    lead_split[(lead, month)] = (0.75, 0.625)
                else:
                    lead_split[(lead, month)] = (0.375, 0.25)
        res_lead = phase0_coverage.evaluate_comparison(
            "lead_split",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            lead_split,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertTrue(res_lead["global_joint_improved"])
        self.assertEqual(res_lead["r_win_leads"], 11)
        self.assertEqual(res_lead["rmse_win_leads"], 11)
        self.assertEqual(res_lead["joint_win_leads"], 0)
        self.assertEqual(res_lead["joint_win_seasons"], 12)
        self.assertEqual(res_lead["joint_win_cells"], 0)
        self.assertEqual(res_lead["coverage_status"], "NOT_MET")

        # 3. Season-level separate wins: months 1..6 win r only, months 7..12 win rmse only
        season_split: SeriesMap = {}
        for lead in phase0_coverage.FULL_LEADS:
            for month in phase0_coverage.MONTHS:
                if month <= 6:
                    season_split[(lead, month)] = (0.75, 0.625)
                else:
                    season_split[(lead, month)] = (0.375, 0.25)
        res_season = phase0_coverage.evaluate_comparison(
            "season_split",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            season_split,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertTrue(res_season["global_joint_improved"])
        self.assertEqual(res_season["joint_win_leads"], 22)
        self.assertEqual(res_season["r_win_seasons"], 6)
        self.assertEqual(res_season["rmse_win_seasons"], 6)
        self.assertEqual(res_season["joint_win_seasons"], 0)
        self.assertEqual(res_season["joint_win_cells"], 0)
        self.assertEqual(res_season["coverage_status"], "NOT_MET")

        # 4. Marginal lead counts meet >=20 separately, but disjoint failures yield joint=19
        disjoint_leads = _make_constant_series(
            phase0_coverage.FULL_LEADS, 0.5625, 0.4375
        )
        for month in phase0_coverage.MONTHS:
            disjoint_leads[(21, month)] = (0.4375, 0.4375)
            disjoint_leads[(22, month)] = (0.4375, 0.4375)
            disjoint_leads[(23, month)] = (0.5625, 0.5625)
        res_disjoint = phase0_coverage.evaluate_comparison(
            "disjoint_leads",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            disjoint_leads,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertTrue(res_disjoint["global_joint_improved"])
        self.assertEqual(res_disjoint["r_win_leads"], 20)
        self.assertEqual(res_disjoint["rmse_win_leads"], 21)
        self.assertEqual(res_disjoint["joint_win_leads"], 19)
        self.assertEqual(res_disjoint["joint_win_seasons"], 12)
        self.assertEqual(res_disjoint["joint_win_cells"], 228)
        self.assertEqual(res_disjoint["coverage_status"], "NOT_MET")

    def test_exact_ties_thresholds_and_partial_only(self) -> None:
        ham = _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 0.5)

        # Exact tie in r only
        tie_r = _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 0.25)
        res_tie_r = phase0_coverage.evaluate_comparison(
            "tie_r",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            tie_r,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_tie_r["r_win_cells"], 0)
        self.assertEqual(res_tie_r["rmse_win_cells"], 264)
        self.assertEqual(res_tie_r["joint_win_cells"], 0)
        self.assertFalse(res_tie_r["global_joint_improved"])
        self.assertEqual(res_tie_r["coverage_status"], "NOT_MET")

        # Exact tie in rmse only
        tie_rmse = _make_constant_series(phase0_coverage.FULL_LEADS, 0.75, 0.5)
        res_tie_rmse = phase0_coverage.evaluate_comparison(
            "tie_rmse",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            tie_rmse,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_tie_rmse["r_win_cells"], 264)
        self.assertEqual(res_tie_rmse["rmse_win_cells"], 0)
        self.assertEqual(res_tie_rmse["joint_win_cells"], 0)
        self.assertFalse(res_tie_rmse["global_joint_improved"])
        self.assertEqual(res_tie_rmse["coverage_status"], "NOT_MET")

        # Exact tie in global mean r despite 263 cells, 21 leads, 11 seasons winning
        global_tie_r = _make_constant_series(
            phase0_coverage.FULL_LEADS, 0.5 + 1.0 / 512.0, 0.25
        )
        global_tie_r[(23, 12)] = (0.5 - 263.0 / 512.0, 0.25)
        res_gtie_r = phase0_coverage.evaluate_comparison(
            "gtie_r",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            global_tie_r,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_gtie_r["model_mean_r"], 0.5)
        self.assertEqual(res_gtie_r["ham_mean_r"], 0.5)
        self.assertEqual(res_gtie_r["delta_mean_r"], 0.0)
        self.assertEqual(res_gtie_r["joint_win_cells"], 263)
        self.assertEqual(res_gtie_r["joint_win_leads"], 21)
        self.assertEqual(res_gtie_r["joint_win_seasons"], 11)
        self.assertFalse(res_gtie_r["global_joint_improved"])
        self.assertEqual(res_gtie_r["coverage_status"], "NOT_MET")

        # Exact tie in global mean rmse despite 263 cells, 21 leads, 11 seasons winning
        ham_rmse1 = _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 1.0)
        global_tie_rmse = _make_constant_series(
            phase0_coverage.FULL_LEADS, 0.75, 1.0 - 1.0 / 512.0
        )
        global_tie_rmse[(23, 12)] = (0.75, 1.0 + 263.0 / 512.0)
        res_gtie_rmse = phase0_coverage.evaluate_comparison(
            "gtie_rmse",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            global_tie_rmse,
            ham_rmse1,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_gtie_rmse["model_mean_rmse"], 1.0)
        self.assertEqual(res_gtie_rmse["ham_mean_rmse"], 1.0)
        self.assertEqual(res_gtie_rmse["delta_mean_rmse"], 0.0)
        self.assertEqual(res_gtie_rmse["joint_win_cells"], 263)
        self.assertEqual(res_gtie_rmse["joint_win_leads"], 21)
        self.assertEqual(res_gtie_rmse["joint_win_seasons"], 11)
        self.assertFalse(res_gtie_rmse["global_joint_improved"])
        self.assertEqual(res_gtie_rmse["coverage_status"], "NOT_MET")

        # Threshold boundary A: exactly 212 cells, 20 leads, 11 seasons -> COVERAGE_ONLY
        win_big = (0.75, 0.25)
        loss_small = (0.4375, 0.5625)
        case_212 = _make_constant_series(phase0_coverage.FULL_LEADS, *win_big)
        for month in phase0_coverage.MONTHS:
            case_212[(22, month)] = loss_small
            case_212[(23, month)] = loss_small
        for lead in range(2, 22):
            case_212[(lead, 12)] = loss_small
        for lead in (2, 3, 4, 5):
            case_212[(lead, 1)] = loss_small
            case_212[(lead, 2)] = loss_small
        res_212 = phase0_coverage.evaluate_comparison(
            "case_212",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            case_212,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_212["joint_win_cells"], 212)
        self.assertEqual(res_212["joint_win_leads"], 20)
        self.assertEqual(res_212["joint_win_seasons"], 11)
        self.assertTrue(res_212["global_joint_improved"])
        self.assertEqual(res_212["coverage_status"], "COVERAGE_ONLY")

        # Threshold boundary B: 211 cells, 20 leads, 11 seasons -> NOT_MET
        case_211 = dict(case_212)
        case_211[(6, 3)] = loss_small
        res_211 = phase0_coverage.evaluate_comparison(
            "case_211",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            case_211,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_211["joint_win_cells"], 211)
        self.assertEqual(res_211["joint_win_leads"], 20)
        self.assertEqual(res_211["joint_win_seasons"], 11)
        self.assertTrue(res_211["global_joint_improved"])
        self.assertEqual(res_211["coverage_status"], "NOT_MET")

        # Threshold boundary C: 212 cells, 19 leads, 11 seasons -> NOT_MET
        win_std = (0.5625, 0.4375)
        loss_strong = (-0.5, 1.5)
        loss_mild = (0.5 - 1.0 / 256.0, 0.5 + 1.0 / 256.0)
        case_19l = _make_constant_series(phase0_coverage.FULL_LEADS, *win_std)
        for lead in (21, 22, 23):
            case_19l[(lead, 12)] = loss_strong
        flipped = 0
        for lead in range(2, 19):
            for offset in range(3):
                if flipped >= 49:
                    break
                month = ((lead - 2) * 3 + offset) % 11 + 1
                case_19l[(lead, month)] = loss_mild
                flipped += 1
        res_19l = phase0_coverage.evaluate_comparison(
            "case_19l",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            case_19l,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_19l["joint_win_cells"], 212)
        self.assertEqual(res_19l["joint_win_leads"], 19)
        self.assertEqual(res_19l["joint_win_seasons"], 11)
        self.assertTrue(res_19l["global_joint_improved"])
        self.assertEqual(res_19l["coverage_status"], "NOT_MET")

        # Threshold boundary D: 212 cells, 20 leads, 10 seasons -> NOT_MET
        case_10s = _make_constant_series(phase0_coverage.FULL_LEADS, *win_std)
        for lead in (22, 23):
            case_10s[(lead, 11)] = loss_strong
            case_10s[(lead, 12)] = loss_strong
        flipped = 0
        for lead in range(2, 18):
            for offset in range(3):
                month = ((lead - 2) * 3 + offset) % 10 + 1
                case_10s[(lead, month)] = loss_mild
                flipped += 1
        self.assertEqual(flipped, 48)
        res_10s = phase0_coverage.evaluate_comparison(
            "case_10s",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            case_10s,
            ham,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_10s["joint_win_cells"], 212)
        self.assertEqual(res_10s["joint_win_leads"], 20)
        self.assertEqual(res_10s["joint_win_seasons"], 10)
        self.assertTrue(res_10s["global_joint_improved"])
        self.assertEqual(res_10s["coverage_status"], "NOT_MET")

        # 132-cell comparison is ALWAYS PARTIAL_ONLY even with 132/132 wins
        dur_ham = _make_constant_series(phase0_coverage.DURATION_LEADS, 0.2, 0.8)
        dur_mod = _make_constant_series(phase0_coverage.DURATION_LEADS, 0.9, 0.1)
        res_partial = phase0_coverage.evaluate_comparison(
            "partial_132",
            phase0_coverage.DURATION_REL_PATH,
            "plain08/ft",
            "ham/ref",
            dur_mod,
            dur_ham,
            phase0_coverage.DURATION_LEADS,
        )
        self.assertEqual(res_partial["n_cells"], 132)
        self.assertEqual(res_partial["joint_win_cells"], 132)
        self.assertEqual(res_partial["joint_win_leads"], 11)
        self.assertEqual(res_partial["joint_win_seasons"], 12)
        self.assertTrue(res_partial["global_joint_improved"])
        self.assertEqual(res_partial["coverage_status"], "PARTIAL_ONLY")

    def test_missing_and_extra_rows_rejected(self) -> None:
        cases = [
            (
                "missing_grid_post",
                {
                    "mutate_grid": lambda rows: rows.remove(
                        next(
                            r
                            for r in rows
                            if r["lead"] == "23"
                            and r["month"] == "12"
                            and r["method"] == "post"
                        )
                    )
                },
            ),
            (
                "missing_duration_xro_early",
                {
                    "mutate_duration": lambda rows: rows.remove(
                        next(
                            r
                            for r in rows
                            if r["lead"] == "13"
                            and r["month"] == "1"
                            and r["method"] == "xro_early"
                            and r["stage"] == "ref"
                        )
                    )
                },
            ),
            (
                "missing_horizon_xro",
                {
                    "mutate_horizon": lambda rows: rows.remove(
                        next(
                            r
                            for r in rows
                            if r["lead"] == "2"
                            and r["month"] == "1"
                            and r["method"] == "xro"
                            and r["stage"] == "post"
                        )
                    )
                },
            ),
            (
                "missing_horizon_old",
                {
                    "mutate_horizon": lambda rows: rows.remove(
                        next(
                            r
                            for r in rows
                            if r["lead"] == "2"
                            and r["month"] == "1"
                            and r["method"] == "old"
                            and r["stage"] == "post"
                        )
                    )
                },
            ),
            (
                "extra_grid_lead_24",
                {
                    "mutate_grid": lambda rows: rows.append(
                        {
                            "lead": "24",
                            "month": "1",
                            "season": "JFM",
                            "target_months": "3",
                            "method": "post",
                            "n": "34",
                            "r": "0.5",
                            "rmse": "0.5",
                            "mae": "0.2",
                            "bias": "0.0",
                            "sd_ratio": "1.0",
                        }
                    )
                },
            ),
            (
                "extra_duration_lead_12",
                {
                    "mutate_duration": lambda rows: rows.append(
                        {
                            "lead": "12",
                            "month": "1",
                            "season": "JFM",
                            "method": "plain08",
                            "stage": "ft",
                            "n_years": "34",
                            "r": "0.5",
                            "rmse": "0.5",
                            "bias": "0.0",
                            "sd_ratio": "1.0",
                        }
                    )
                },
            ),
            (
                "extra_horizon_lead_1",
                {
                    "mutate_horizon": lambda rows: rows.append(
                        {
                            "dataset": "godas",
                            "lead": "1",
                            "month": "1",
                            "season": "JFM",
                            "method": "xro",
                            "stage": "post",
                            "n_years": "34",
                            "r": "0.5",
                            "rmse": "0.5",
                            "bias": "0.0",
                            "mae": "0.2",
                            "sd_ratio": "1.0",
                            "obs_sd": "1.0",
                            "pred_sd": "1.0",
                            "murphy_bias": "0.0",
                            "murphy_scale": "0.0",
                            "murphy_unexplained": "0.1",
                        }
                    )
                },
            ),
        ]

        for label, kwargs in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root_dir = Path(tmp) / "root"
                    out_dir = Path(tmp) / "out"
                    _write_synthetic_root(root_dir, **kwargs)
                    with self.assertRaises(ValueError):
                        phase0_coverage.run_phase0_coverage(root_dir, out_dir)
                    self.assertFalse(out_dir.exists())

    def test_duplicate_rows_rejected(self) -> None:
        def _dup_first(
            predicate: Callable[[Dict[str, Any]], bool]
        ) -> Callable[[List[Dict[str, Any]]], None]:
            def _mut(rows: List[Dict[str, Any]]) -> None:
                match = next(r for r in rows if predicate(r))
                rows.append(dict(match))

            return _mut

        cases = [
            (
                "dup_grid_required",
                {
                    "mutate_grid": _dup_first(
                        lambda r: r["lead"] == "2"
                        and r["month"] == "1"
                        and r["method"] == "post"
                    )
                },
            ),
            (
                "dup_grid_nonrequired_zero",
                {
                    "mutate_grid": _dup_first(
                        lambda r: r["lead"] == "1"
                        and r["month"] == "1"
                        and r["method"] == "zero"
                    )
                },
            ),
            (
                "dup_duration",
                {
                    "mutate_duration": _dup_first(
                        lambda r: r["lead"] == "13"
                        and r["month"] == "1"
                        and r["method"] == "plain08"
                        and r["stage"] == "ft"
                    )
                },
            ),
            (
                "dup_horizon",
                {
                    "mutate_horizon": _dup_first(
                        lambda r: r["lead"] == "2"
                        and r["month"] == "1"
                        and r["method"] == "xro"
                        and r["stage"] == "post"
                    )
                },
            ),
        ]

        for label, kwargs in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root_dir = Path(tmp) / "root"
                    out_dir = Path(tmp) / "out"
                    _write_synthetic_root(root_dir, **kwargs)
                    with self.assertRaises(ValueError):
                        phase0_coverage.run_phase0_coverage(root_dir, out_dir)
                    self.assertFalse(out_dir.exists())

    def test_aggregation_direction_non_square_grids(self) -> None:
        # 22x12 asymmetric grid:
        # leads 2..8 (7 leads) win all 12 months (+0.25) -> 7 lead wins
        # leads 9..23 (15 leads) lose mildly (-0.0625) in months 1..4 and
        # lose strongly (-0.25) in months 5..12 -> months 1..4 win season mean (4 season wins)
        ham_full = _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 0.5)
        mod_full: SeriesMap = {}
        for lead in phase0_coverage.FULL_LEADS:
            for month in phase0_coverage.MONTHS:
                if lead <= 8:
                    mod_full[(lead, month)] = (0.75, 0.25)
                elif month <= 4:
                    mod_full[(lead, month)] = (0.4375, 0.5625)
                else:
                    mod_full[(lead, month)] = (0.25, 0.75)

        res_full = phase0_coverage.evaluate_comparison(
            "asym_22x12",
            phase0_coverage.HORIZON_REL_PATH,
            "xro/post",
            "ham/ref",
            mod_full,
            ham_full,
            phase0_coverage.FULL_LEADS,
        )
        self.assertEqual(res_full["n_cells"], 264)
        self.assertEqual(res_full["n_leads"], 22)
        self.assertEqual(res_full["n_seasons"], 12)
        self.assertEqual(res_full["joint_win_cells"], 84)
        self.assertEqual(res_full["joint_win_leads"], 7)
        self.assertEqual(res_full["joint_win_seasons"], 4)
        self.assertEqual(res_full["coverage_status"], "NOT_MET")

        # 11x12 asymmetric grid:
        # leads 13..15 (3 leads) win all 12 months (+0.25) -> 3 lead wins
        # leads 16..23 (8 leads) lose mildly (-0.0625) in months 1..5 and
        # lose strongly (-0.25) in months 6..12 -> months 1..5 win season mean (5 season wins)
        ham_dur = _make_constant_series(phase0_coverage.DURATION_LEADS, 0.5, 0.5)
        mod_dur: SeriesMap = {}
        for lead in phase0_coverage.DURATION_LEADS:
            for month in phase0_coverage.MONTHS:
                if lead <= 15:
                    mod_dur[(lead, month)] = (0.75, 0.25)
                elif month <= 5:
                    mod_dur[(lead, month)] = (0.4375, 0.5625)
                else:
                    mod_dur[(lead, month)] = (0.25, 0.75)

        res_dur = phase0_coverage.evaluate_comparison(
            "asym_11x12",
            phase0_coverage.DURATION_REL_PATH,
            "plain08/ft",
            "ham/ref",
            mod_dur,
            ham_dur,
            phase0_coverage.DURATION_LEADS,
        )
        self.assertEqual(res_dur["n_cells"], 132)
        self.assertEqual(res_dur["n_leads"], 11)
        self.assertEqual(res_dur["n_seasons"], 12)
        self.assertEqual(res_dur["joint_win_cells"], 36)
        self.assertEqual(res_dur["joint_win_leads"], 3)
        self.assertEqual(res_dur["joint_win_seasons"], 5)
        self.assertEqual(res_dur["coverage_status"], "PARTIAL_ONLY")

    def test_invalid_metadata_and_numeric_values_rejected(self) -> None:
        def _set_first(
            predicate: Callable[[Dict[str, Any]], bool], field: str, value: str
        ) -> Callable[[List[Dict[str, Any]]], None]:
            def _mut(rows: List[Dict[str, Any]]) -> None:
                row = next(r for r in rows if predicate(r))
                row[field] = value

            return _mut

        grid_post_l2_m1 = (
            lambda r: r["lead"] == "2"
            and r["month"] == "1"
            and r["method"] == "post"
        )
        grid_post_l1_m1 = (
            lambda r: r["lead"] == "1"
            and r["month"] == "1"
            and r["method"] == "post"
        )
        dur_p08_l13_m1 = (
            lambda r: r["lead"] == "13"
            and r["month"] == "1"
            and r["method"] == "plain08"
            and r["stage"] == "ft"
        )
        hor_xro_l2_m1 = (
            lambda r: r["lead"] == "2"
            and r["month"] == "1"
            and r["method"] == "xro"
            and r["stage"] == "post"
        )
        hor_pers_l2_m1 = (
            lambda r: r["lead"] == "2"
            and r["month"] == "1"
            and r["method"] == "persistence"
            and r["stage"] == "ref"
        )

        cases = [
            ("grid_n_not_34", {"mutate_grid": _set_first(grid_post_l2_m1, "n", "33")}),
            ("grid_float_lead", {"mutate_grid": _set_first(grid_post_l2_m1, "lead", "2.0")}),
            ("grid_season_mismatch", {"mutate_grid": _set_first(grid_post_l2_m1, "season", "FMA")}),
            ("grid_target_months_l2", {"mutate_grid": _set_first(grid_post_l2_m1, "target_months", "2")}),
            ("grid_target_months_l1", {"mutate_grid": _set_first(grid_post_l1_m1, "target_months", "3")}),
            ("grid_season_l1_mismatch", {"mutate_grid": _set_first(grid_post_l1_m1, "season", "FM")}),
            ("grid_r_gt_1", {"mutate_grid": _set_first(grid_post_l2_m1, "r", "1.0001")}),
            ("grid_r_lt_neg1", {"mutate_grid": _set_first(grid_post_l2_m1, "r", "-1.0001")}),
            ("grid_r_nan", {"mutate_grid": _set_first(grid_post_l2_m1, "r", "nan")}),
            ("grid_rmse_neg", {"mutate_grid": _set_first(grid_post_l2_m1, "rmse", "-0.0001")}),
            ("grid_rmse_inf", {"mutate_grid": _set_first(grid_post_l2_m1, "rmse", "inf")}),
            ("duration_n_years_not_34", {"mutate_duration": _set_first(dur_p08_l13_m1, "n_years", "35")}),
            ("duration_season_mismatch", {"mutate_duration": _set_first(dur_p08_l13_m1, "season", "DJF")}),
            ("duration_r_inf", {"mutate_duration": _set_first(dur_p08_l13_m1, "r", "inf")}),
            ("duration_rmse_nan", {"mutate_duration": _set_first(dur_p08_l13_m1, "rmse", "nan")}),
            ("horizon_dataset_required", {"mutate_horizon": _set_first(hor_xro_l2_m1, "dataset", "ersst")}),
            ("horizon_dataset_nonrequired", {"mutate_horizon": _set_first(hor_pers_l2_m1, "dataset", "ersst")}),
            ("horizon_n_years_not_34", {"mutate_horizon": _set_first(hor_xro_l2_m1, "n_years", "30")}),
            ("horizon_season_mismatch", {"mutate_horizon": _set_first(hor_xro_l2_m1, "season", "MAM")}),
            ("horizon_r_gt_1", {"mutate_horizon": _set_first(hor_xro_l2_m1, "r", "1.5")}),
            ("horizon_rmse_neg", {"mutate_horizon": _set_first(hor_xro_l2_m1, "rmse", "-1.0")}),
        ]

        for label, kwargs in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root_dir = Path(tmp) / "root"
                    out_dir = Path(tmp) / "out"
                    _write_synthetic_root(root_dir, **kwargs)
                    with self.assertRaises(ValueError):
                        phase0_coverage.run_phase0_coverage(root_dir, out_dir)
                    self.assertFalse(out_dir.exists())

        # Also reject missing required column in CSV header
        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp) / "root"
            out_dir = Path(tmp) / "out"
            _write_synthetic_root(root_dir)
            bad_grid = root_dir / phase0_coverage.GRID_REL_PATH
            bad_grid.write_text("lead,month,method,n,r,rmse\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                phase0_coverage.run_phase0_coverage(root_dir, out_dir)
            self.assertFalse(out_dir.exists())

    def test_cross_table_consistency_checks(self) -> None:
        base_ham = _make_constant_series(phase0_coverage.FULL_LEADS, 0.5, 0.5)
        base_post = _make_constant_series(phase0_coverage.FULL_LEADS, 0.45, 0.55)
        dur_ham_base = {
            k: base_ham[k]
            for k in base_ham
            if k[0] in phase0_coverage.DURATION_LEADS
        }
        dur_post_base = {
            k: base_post[k]
            for k in base_post
            if k[0] in phase0_coverage.DURATION_LEADS
        }

        def _perturbed(
            series: SeriesMap, key: CellKey, dr: float, drmse: float
        ) -> SeriesMap:
            copy = dict(series)
            r_val, rmse_val = copy[key]
            copy[key] = (r_val + dr, rmse_val + drmse)
            return copy

        mismatch_cases = [
            (
                "horizon_ham_r_mismatch",
                {"horizon_ham": _perturbed(base_ham, (5, 4), 2e-12, 0.0)},
            ),
            (
                "duration_ham_rmse_mismatch",
                {"duration_ham": _perturbed(dur_ham_base, (15, 6), 0.0, 2e-12)},
            ),
            (
                "horizon_old_post_r_mismatch",
                {"horizon_old": _perturbed(base_post, (10, 2), 2e-12, 0.0)},
            ),
            (
                "duration_plain24_rmse_mismatch",
                {
                    "duration_plain24": _perturbed(
                        dur_post_base, (20, 11), 0.0, 2e-12
                    )
                },
            ),
        ]

        for label, kwargs in mismatch_cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root_dir = Path(tmp) / "root"
                    out_dir = Path(tmp) / "out"
                    _write_synthetic_root(
                        root_dir,
                        grid_post=base_post,
                        grid_ham=base_ham,
                        **kwargs,
                    )
                    with self.assertRaises(ValueError):
                        phase0_coverage.run_phase0_coverage(root_dir, out_dir)
                    self.assertFalse(out_dir.exists())

        # Perturbations within 1e-12 tolerance are accepted
        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp) / "root"
            out_dir = Path(tmp) / "out"
            _write_synthetic_root(
                root_dir,
                grid_post=base_post,
                grid_ham=base_ham,
                horizon_ham=_perturbed(base_ham, (5, 4), 5e-13, 0.0),
                duration_ham=_perturbed(dur_ham_base, (15, 6), 0.0, 5e-13),
                horizon_old=_perturbed(base_post, (10, 2), 5e-13, 0.0),
                duration_plain24=_perturbed(dur_post_base, (20, 11), 0.0, 5e-13),
            )
            _, audit = phase0_coverage.run_phase0_coverage(root_dir, out_dir)
            self.assertTrue(audit["cross_table_consistency"]["valid"])
            self.assertEqual(
                len(audit["cross_table_consistency"]["checked_pairs"]), 4
            )

    def test_cli_end_to_end_outputs_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root_dir = tmp_path / "synthetic_root"
            out_dir = tmp_path / "phase0_out"
            _write_synthetic_root(root_dir)

            rc = phase0_coverage.main(
                ["--root", str(root_dir), "--out", str(out_dir)]
            )
            self.assertEqual(rc, 0)

            coverage_path = out_dir / "coverage.csv"
            audit_path = out_dir / "audit.json"
            self.assertTrue(coverage_path.is_file())
            self.assertTrue(audit_path.is_file())

            coverage_text = coverage_path.read_text(encoding="utf-8")
            audit_text = audit_path.read_text(encoding="utf-8")

            # Never emit PASS status anywhere in outputs
            self.assertNotIn("PASS", coverage_text)
            self.assertNotIn("PASS", audit_text)

            # Never leak absolute or local paths into audit.json
            self.assertNotIn(str(root_dir), audit_text)
            self.assertNotIn(str(out_dir), audit_text)
            self.assertNotIn(":\\", audit_text)
            self.assertNotIn(":/", audit_text)
            self.assertNotIn("\\\\", audit_text)

            with coverage_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(
                    tuple(reader.fieldnames or ()),
                    phase0_coverage.COVERAGE_CSV_COLUMNS,
                )
                rows = list(reader)

            self.assertEqual(len(rows), 7)
            by_id = {row["comparison_id"]: row for row in rows}
            self.assertEqual(
                set(by_id.keys()),
                {
                    "grid_post_vs_ham",
                    "horizon_xro_post_vs_ham",
                    "duration_plain24_ft_vs_ham",
                    "duration_plain08_ft_vs_ham",
                    "duration_drop24_ft_vs_ham",
                    "duration_drop08_ft_vs_ham",
                    "duration_xro_early_ref_vs_ham",
                },
            )
            self.assertEqual(by_id["grid_post_vs_ham"]["n_cells"], "264")
            self.assertEqual(by_id["grid_post_vs_ham"]["coverage_status"], "NOT_MET")
            self.assertEqual(by_id["horizon_xro_post_vs_ham"]["n_cells"], "264")
            self.assertEqual(
                by_id["horizon_xro_post_vs_ham"]["coverage_status"],
                "COVERAGE_ONLY",
            )
            for partial_id in (
                "duration_plain24_ft_vs_ham",
                "duration_plain08_ft_vs_ham",
                "duration_drop24_ft_vs_ham",
                "duration_drop08_ft_vs_ham",
                "duration_xro_early_ref_vs_ham",
            ):
                self.assertEqual(by_id[partial_id]["n_cells"], "132")
                self.assertEqual(by_id[partial_id]["n_leads"], "11")
                self.assertEqual(by_id[partial_id]["n_seasons"], "12")
                self.assertEqual(
                    by_id[partial_id]["coverage_status"], "PARTIAL_ONLY"
                )

            audit = json.loads(audit_text)
            self.assertEqual(
                set(audit.keys()),
                {
                    "schema_version",
                    "scope",
                    "formal_pass_issued",
                    "note",
                    "xro_early_full_264_available",
                    "thresholds_full_264",
                    "inputs",
                    "cross_table_consistency",
                    "comparisons_valid",
                    "comparison_count",
                    "outputs",
                },
            )
            self.assertEqual(audit["scope"], "historical_descriptive_coverage_only")
            self.assertIs(audit["formal_pass_issued"], False)
            self.assertIs(audit["xro_early_full_264_available"], False)
            self.assertIs(audit["comparisons_valid"], True)
            self.assertEqual(audit["comparison_count"], 7)
            self.assertEqual(
                audit["outputs"],
                {"coverage_csv": "coverage.csv", "audit_json": "audit.json"},
            )

            expected_inputs = [
                {
                    "relative_path": "grid/cells.csv",
                    "sha256": _file_sha256(root_dir / "grid/cells.csv"),
                    "valid": True,
                },
                {
                    "relative_path": "duration/cells.csv",
                    "sha256": _file_sha256(root_dir / "duration/cells.csv"),
                    "valid": True,
                },
                {
                    "relative_path": "horizon/godas_cells.csv",
                    "sha256": _file_sha256(root_dir / "horizon/godas_cells.csv"),
                    "valid": True,
                },
            ]
            self.assertEqual(audit["inputs"], expected_inputs)

            # No-overwrite check: running again on existing --out raises FileExistsError
            coverage_bytes = coverage_path.read_bytes()
            audit_bytes = audit_path.read_bytes()
            with self.assertRaises(FileExistsError):
                phase0_coverage.main(
                    ["--root", str(root_dir), "--out", str(out_dir)]
                )
            self.assertEqual(coverage_path.read_bytes(), coverage_bytes)
            self.assertEqual(audit_path.read_bytes(), audit_bytes)

            # Failed validation does not create --out
            bad_root = tmp_path / "bad_root"
            failed_out = tmp_path / "never_created"
            _write_synthetic_root(
                bad_root,
                mutate_duration=lambda rows: rows[1].__setitem__("n_years", "33"),
            )
            with self.assertRaises(ValueError):
                phase0_coverage.main(
                    ["--root", str(bad_root), "--out", str(failed_out)]
                )
            self.assertFalse(failed_out.exists())


if __name__ == "__main__":
    unittest.main()
