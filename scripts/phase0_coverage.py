"""Phase 0 reproducible historical coverage audit for Nino3.4 cell tables.

This script computes historical descriptive coverage statistics from existing
cell-level CSV summaries under ``results/nino34/`` (or a custom ``--root``).
It performs strict schema, range, uniqueness, and cross-table consistency
checks before writing ``coverage.csv`` and ``audit.json`` into a new output
directory. It never issues a formal pass verdict.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = "phase0_coverage_v1"
SCOPE = "historical_descriptive_coverage_only"
AUDIT_NOTE = (
    "Historical cell-table descriptive coverage only; formal decisions "
    "require per-year raw forecast values and all remaining validation gates."
)

SEASONS_3M = (
    "JFM",
    "FMA",
    "MAM",
    "AMJ",
    "MJJ",
    "JJA",
    "JAS",
    "ASO",
    "SON",
    "OND",
    "NDJ",
    "DJF",
)
SEASONS_2M = (
    "JF",
    "FM",
    "MA",
    "AM",
    "MJ",
    "JJ",
    "JA",
    "AS",
    "SO",
    "ON",
    "ND",
    "DJ",
)

MONTHS = tuple(range(1, 13))
FULL_LEADS = tuple(range(2, 24))
DURATION_LEADS = tuple(range(13, 24))

EXPECTED_N_YEARS = 34
CROSS_TABLE_ABS_TOL = 1e-12

THRESHOLDS_FULL_264 = {
    "n_leads": 22,
    "n_seasons": 12,
    "n_cells": 264,
    "joint_win_leads_min": 20,
    "joint_win_seasons_min": 11,
    "joint_win_cells_min": 212,
    "global_joint_improved_required": True,
}

GRID_REL_PATH = "grid/cells.csv"
DURATION_REL_PATH = "duration/cells.csv"
HORIZON_REL_PATH = "horizon/godas_cells.csv"

GRID_REQUIRED_COLUMNS = (
    "lead",
    "month",
    "season",
    "target_months",
    "method",
    "n",
    "r",
    "rmse",
)
DURATION_REQUIRED_COLUMNS = (
    "lead",
    "month",
    "season",
    "method",
    "stage",
    "n_years",
    "r",
    "rmse",
)
HORIZON_REQUIRED_COLUMNS = (
    "dataset",
    "lead",
    "month",
    "season",
    "method",
    "stage",
    "n_years",
    "r",
    "rmse",
)

GRID_REQUIRED_METHODS = ("post", "ham")
DURATION_REQUIRED_SERIES = (
    ("plain24", "ft"),
    ("plain08", "ft"),
    ("drop24", "ft"),
    ("drop08", "ft"),
    ("xro_early", "ref"),
    ("ham", "ref"),
)
HORIZON_REQUIRED_SERIES = (
    ("xro", "post"),
    ("old", "post"),
    ("ham", "ref"),
)

COVERAGE_CSV_COLUMNS = (
    "comparison_id",
    "source_csv",
    "model",
    "reference",
    "lead_range",
    "n_cells",
    "n_leads",
    "n_seasons",
    "model_mean_r",
    "ham_mean_r",
    "delta_mean_r",
    "model_mean_rmse",
    "ham_mean_rmse",
    "delta_mean_rmse",
    "global_joint_improved",
    "r_win_cells",
    "rmse_win_cells",
    "joint_win_cells",
    "r_win_leads",
    "rmse_win_leads",
    "joint_win_leads",
    "r_win_seasons",
    "rmse_win_seasons",
    "joint_win_seasons",
    "coverage_status",
)

_INT_RE = re.compile(r"-?[0-9]+")

CellKey = Tuple[int, int]
CellMetrics = Tuple[float, float]
SeriesMap = Dict[CellKey, CellMetrics]


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _parse_strict_int(raw: Optional[str], field: str, ctx: str) -> int:
    if not isinstance(raw, str) or raw == "" or _INT_RE.fullmatch(raw) is None:
        raise ValueError(f"{ctx}: invalid integer for '{field}': {raw!r}")
    return int(raw)


def _parse_strict_label(raw: Optional[str], field: str, ctx: str) -> str:
    if not isinstance(raw, str) or raw == "" or raw != raw.strip():
        raise ValueError(f"{ctx}: invalid label for '{field}': {raw!r}")
    return raw


def _parse_strict_float(raw: Optional[str], field: str, ctx: str) -> float:
    if (
        not isinstance(raw, str)
        or raw == ""
        or raw != raw.strip()
        or "_" in raw
    ):
        raise ValueError(f"{ctx}: invalid float for '{field}': {raw!r}")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{ctx}: invalid float for '{field}': {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{ctx}: non-finite float for '{field}': {raw!r}")
    return value


def _parse_r_and_rmse(
    row: Dict[str, Optional[str]], ctx: str
) -> CellMetrics:
    r_val = _parse_strict_float(row.get("r"), "r", ctx)
    if r_val < -1.0 or r_val > 1.0:
        raise ValueError(f"{ctx}: 'r' out of [-1, 1]: {r_val!r}")
    rmse_val = _parse_strict_float(row.get("rmse"), "rmse", ctx)
    if rmse_val < 0.0:
        raise ValueError(f"{ctx}: 'rmse' must be >= 0: {rmse_val!r}")
    return (r_val, rmse_val)


def _validate_header(
    fieldnames: Optional[Sequence[str]],
    required_columns: Sequence[str],
    rel_path: str,
) -> None:
    if not fieldnames:
        raise ValueError(f"{rel_path}: CSV file is missing a header row")
    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError(f"{rel_path}: duplicate column names in CSV header")
    missing = [col for col in required_columns if col not in fieldnames]
    if missing:
        raise ValueError(f"{rel_path}: missing required columns: {missing}")


def _validate_row_shape(
    row: Dict[Optional[str], Any],
    required_columns: Sequence[str],
    ctx: str,
) -> None:
    if None in row:
        raise ValueError(f"{ctx}: unexpected extra columns in CSV row")
    for col in required_columns:
        if row.get(col) is None:
            raise ValueError(f"{ctx}: missing value for required column '{col}'")


def _expected_cell_keys(leads: Iterable[int]) -> Set[CellKey]:
    return {(lead, month) for lead in leads for month in MONTHS}


def _validate_complete_grid(
    series: SeriesMap,
    expected_leads: Sequence[int],
    series_label: str,
    rel_path: str,
) -> None:
    expected = _expected_cell_keys(expected_leads)
    actual = set(series.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise ValueError(
            f"{rel_path} ({series_label}): missing {len(missing)} required "
            f"(lead, month) cells, first={missing[:5]}"
        )
    if extra:
        raise ValueError(
            f"{rel_path} ({series_label}): unexpected {len(extra)} extra "
            f"(lead, month) cells, first={extra[:5]}"
        )


def load_grid_cells(root_dir: Path) -> Tuple[Dict[str, SeriesMap], str]:
    """Load and strictly validate ``grid/cells.csv``."""
    path = root_dir / GRID_REL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Missing required input CSV: {GRID_REL_PATH}")
    sha256 = compute_sha256(path)

    required_set = set(GRID_REQUIRED_METHODS)
    series: Dict[str, SeriesMap] = {m: {} for m in GRID_REQUIRED_METHODS}
    seen_keys: Set[Tuple[int, int, str]] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_header(reader.fieldnames, GRID_REQUIRED_COLUMNS, GRID_REL_PATH)

        for row_idx, row in enumerate(reader, start=2):
            ctx = f"{GRID_REL_PATH}:row {row_idx}"
            _validate_row_shape(row, GRID_REQUIRED_COLUMNS, ctx)

            lead = _parse_strict_int(row["lead"], "lead", ctx)
            month = _parse_strict_int(row["month"], "month", ctx)
            method = _parse_strict_label(row["method"], "method", ctx)

            key = (lead, month, method)
            if key in seen_keys:
                raise ValueError(f"{ctx}: duplicate key {key}")
            seen_keys.add(key)

            if method not in required_set:
                continue

            if month < 1 or month > 12:
                raise ValueError(f"{ctx}: 'month' out of 1..12: {month}")

            n_val = _parse_strict_int(row["n"], "n", ctx)
            if n_val != EXPECTED_N_YEARS:
                raise ValueError(
                    f"{ctx}: expected n=={EXPECTED_N_YEARS}, got {n_val}"
                )

            target_months = _parse_strict_int(
                row["target_months"], "target_months", ctx
            )
            season = row["season"]

            if lead == 1:
                if target_months != 2:
                    raise ValueError(
                        f"{ctx}: expected target_months==2 for lead=1, "
                        f"got {target_months}"
                    )
                expected_season_2m = SEASONS_2M[month - 1]
                if season != expected_season_2m:
                    raise ValueError(
                        f"{ctx}: season mismatch for lead=1 month={month}: "
                        f"expected {expected_season_2m!r}, got {season!r}"
                    )
                _parse_r_and_rmse(row, ctx)
                continue

            if lead < 2 or lead > 23:
                raise ValueError(
                    f"{ctx}: unexpected lead {lead} for required method {method!r}"
                )
            if target_months != 3:
                raise ValueError(
                    f"{ctx}: expected target_months==3 for lead={lead}, "
                    f"got {target_months}"
                )
            expected_season_3m = SEASONS_3M[month - 1]
            if season != expected_season_3m:
                raise ValueError(
                    f"{ctx}: season mismatch for lead={lead} month={month}: "
                    f"expected {expected_season_3m!r}, got {season!r}"
                )
            series[method][(lead, month)] = _parse_r_and_rmse(row, ctx)

    for method in GRID_REQUIRED_METHODS:
        _validate_complete_grid(series[method], FULL_LEADS, method, GRID_REL_PATH)

    return series, sha256


def load_duration_cells(
    root_dir: Path,
) -> Tuple[Dict[Tuple[str, str], SeriesMap], str]:
    """Load and strictly validate ``duration/cells.csv``."""
    path = root_dir / DURATION_REL_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing required input CSV: {DURATION_REL_PATH}"
        )
    sha256 = compute_sha256(path)

    required_set = set(DURATION_REQUIRED_SERIES)
    series: Dict[Tuple[str, str], SeriesMap] = {
        k: {} for k in DURATION_REQUIRED_SERIES
    }
    seen_keys: Set[Tuple[int, int, str, str]] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_header(
            reader.fieldnames, DURATION_REQUIRED_COLUMNS, DURATION_REL_PATH
        )

        for row_idx, row in enumerate(reader, start=2):
            ctx = f"{DURATION_REL_PATH}:row {row_idx}"
            _validate_row_shape(row, DURATION_REQUIRED_COLUMNS, ctx)

            lead = _parse_strict_int(row["lead"], "lead", ctx)
            month = _parse_strict_int(row["month"], "month", ctx)
            method = _parse_strict_label(row["method"], "method", ctx)
            stage = _parse_strict_label(row["stage"], "stage", ctx)

            key = (lead, month, method, stage)
            if key in seen_keys:
                raise ValueError(f"{ctx}: duplicate key {key}")
            seen_keys.add(key)

            series_id = (method, stage)
            if series_id not in required_set:
                continue

            if lead < 13 or lead > 23:
                raise ValueError(
                    f"{ctx}: unexpected lead {lead} for required series "
                    f"{method}/{stage} (expected 13..23)"
                )
            if month < 1 or month > 12:
                raise ValueError(f"{ctx}: 'month' out of 1..12: {month}")

            n_years = _parse_strict_int(row["n_years"], "n_years", ctx)
            if n_years != EXPECTED_N_YEARS:
                raise ValueError(
                    f"{ctx}: expected n_years=={EXPECTED_N_YEARS}, got {n_years}"
                )

            expected_season = SEASONS_3M[month - 1]
            season = row["season"]
            if season != expected_season:
                raise ValueError(
                    f"{ctx}: season mismatch for lead={lead} month={month}: "
                    f"expected {expected_season!r}, got {season!r}"
                )

            series[series_id][(lead, month)] = _parse_r_and_rmse(row, ctx)

    for method, stage in DURATION_REQUIRED_SERIES:
        _validate_complete_grid(
            series[(method, stage)],
            DURATION_LEADS,
            f"{method}/{stage}",
            DURATION_REL_PATH,
        )

    return series, sha256


def load_horizon_cells(
    root_dir: Path,
) -> Tuple[Dict[Tuple[str, str], SeriesMap], str]:
    """Load and strictly validate ``horizon/godas_cells.csv``."""
    path = root_dir / HORIZON_REL_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing required input CSV: {HORIZON_REL_PATH}"
        )
    sha256 = compute_sha256(path)

    required_set = set(HORIZON_REQUIRED_SERIES)
    series: Dict[Tuple[str, str], SeriesMap] = {
        k: {} for k in HORIZON_REQUIRED_SERIES
    }
    seen_keys: Set[Tuple[str, int, int, str, str]] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_header(
            reader.fieldnames, HORIZON_REQUIRED_COLUMNS, HORIZON_REL_PATH
        )

        for row_idx, row in enumerate(reader, start=2):
            ctx = f"{HORIZON_REL_PATH}:row {row_idx}"
            _validate_row_shape(row, HORIZON_REQUIRED_COLUMNS, ctx)

            dataset = _parse_strict_label(row["dataset"], "dataset", ctx)
            if dataset != "godas":
                raise ValueError(
                    f"{ctx}: expected dataset=='godas', got {dataset!r}"
                )

            lead = _parse_strict_int(row["lead"], "lead", ctx)
            month = _parse_strict_int(row["month"], "month", ctx)
            method = _parse_strict_label(row["method"], "method", ctx)
            stage = _parse_strict_label(row["stage"], "stage", ctx)

            key = (dataset, lead, month, method, stage)
            if key in seen_keys:
                raise ValueError(f"{ctx}: duplicate key {key}")
            seen_keys.add(key)

            series_id = (method, stage)
            if series_id not in required_set:
                continue

            if lead < 2 or lead > 23:
                raise ValueError(
                    f"{ctx}: unexpected lead {lead} for required series "
                    f"{method}/{stage} (expected 2..23)"
                )
            if month < 1 or month > 12:
                raise ValueError(f"{ctx}: 'month' out of 1..12: {month}")

            n_years = _parse_strict_int(row["n_years"], "n_years", ctx)
            if n_years != EXPECTED_N_YEARS:
                raise ValueError(
                    f"{ctx}: expected n_years=={EXPECTED_N_YEARS}, got {n_years}"
                )

            expected_season = SEASONS_3M[month - 1]
            season = row["season"]
            if season != expected_season:
                raise ValueError(
                    f"{ctx}: season mismatch for lead={lead} month={month}: "
                    f"expected {expected_season!r}, got {season!r}"
                )

            series[series_id][(lead, month)] = _parse_r_and_rmse(row, ctx)

    for method, stage in HORIZON_REQUIRED_SERIES:
        _validate_complete_grid(
            series[(method, stage)],
            FULL_LEADS,
            f"{method}/{stage}",
            HORIZON_REL_PATH,
        )

    return series, sha256


def _check_series_pair_consistency(
    pair_id: str,
    lhs_label: str,
    lhs_cells: SeriesMap,
    rhs_label: str,
    rhs_cells: SeriesMap,
    leads: Sequence[int],
    abs_tol: float = CROSS_TABLE_ABS_TOL,
) -> Dict[str, Any]:
    expected_keys = sorted(_expected_cell_keys(leads))
    max_abs_diff_r = 0.0
    max_abs_diff_rmse = 0.0

    for key in expected_keys:
        if key not in lhs_cells:
            raise ValueError(
                f"Cross-table check {pair_id}: missing cell {key} in {lhs_label}"
            )
        if key not in rhs_cells:
            raise ValueError(
                f"Cross-table check {pair_id}: missing cell {key} in {rhs_label}"
            )
        lhs_r, lhs_rmse = lhs_cells[key]
        rhs_r, rhs_rmse = rhs_cells[key]
        diff_r = abs(lhs_r - rhs_r)
        diff_rmse = abs(lhs_rmse - rhs_rmse)
        if diff_r > abs_tol:
            raise ValueError(
                f"Cross-table mismatch in {pair_id} at lead={key[0]} "
                f"month={key[1]}: |r_lhs - r_rhs|={diff_r!r} > {abs_tol!r}"
            )
        if diff_rmse > abs_tol:
            raise ValueError(
                f"Cross-table mismatch in {pair_id} at lead={key[0]} "
                f"month={key[1]}: |rmse_lhs - rmse_rhs|={diff_rmse!r} > "
                f"{abs_tol!r}"
            )
        if diff_r > max_abs_diff_r:
            max_abs_diff_r = diff_r
        if diff_rmse > max_abs_diff_rmse:
            max_abs_diff_rmse = diff_rmse

    return {
        "pair": pair_id,
        "lhs": lhs_label,
        "rhs": rhs_label,
        "lead_range": f"{leads[0]}-{leads[-1]}",
        "n_cells": len(expected_keys),
        "max_abs_diff_r": max_abs_diff_r,
        "max_abs_diff_rmse": max_abs_diff_rmse,
        "valid": True,
    }


def verify_cross_table_consistency(
    grid_series: Dict[str, SeriesMap],
    duration_series: Dict[Tuple[str, str], SeriesMap],
    horizon_series: Dict[Tuple[str, str], SeriesMap],
    abs_tol: float = CROSS_TABLE_ABS_TOL,
) -> Dict[str, Any]:
    """Verify cross-table numeric identity of shared Ham and original model."""
    checked_pairs = [
        _check_series_pair_consistency(
            pair_id="ham_grid_vs_horizon",
            lhs_label=f"{GRID_REL_PATH}:ham",
            lhs_cells=grid_series["ham"],
            rhs_label=f"{HORIZON_REL_PATH}:ham/ref",
            rhs_cells=horizon_series[("ham", "ref")],
            leads=FULL_LEADS,
            abs_tol=abs_tol,
        ),
        _check_series_pair_consistency(
            pair_id="ham_grid_vs_duration",
            lhs_label=f"{GRID_REL_PATH}:ham",
            lhs_cells=grid_series["ham"],
            rhs_label=f"{DURATION_REL_PATH}:ham/ref",
            rhs_cells=duration_series[("ham", "ref")],
            leads=DURATION_LEADS,
            abs_tol=abs_tol,
        ),
        _check_series_pair_consistency(
            pair_id="original_model_grid_vs_horizon",
            lhs_label=f"{GRID_REL_PATH}:post",
            lhs_cells=grid_series["post"],
            rhs_label=f"{HORIZON_REL_PATH}:old/post",
            rhs_cells=horizon_series[("old", "post")],
            leads=FULL_LEADS,
            abs_tol=abs_tol,
        ),
        _check_series_pair_consistency(
            pair_id="original_model_grid_vs_duration",
            lhs_label=f"{GRID_REL_PATH}:post",
            lhs_cells=grid_series["post"],
            rhs_label=f"{DURATION_REL_PATH}:plain24/ft",
            rhs_cells=duration_series[("plain24", "ft")],
            leads=DURATION_LEADS,
            abs_tol=abs_tol,
        ),
    ]
    return {
        "abs_tol": abs_tol,
        "valid": True,
        "checked_pairs": checked_pairs,
    }


def classify_coverage_status(
    leads: Sequence[int],
    n_seasons: int,
    n_cells: int,
    joint_win_leads: int,
    joint_win_seasons: int,
    joint_win_cells: int,
    global_joint_improved: bool,
) -> str:
    """Assign descriptive coverage status; never issues a formal pass label."""
    is_full_264 = (
        tuple(leads) == FULL_LEADS
        and len(leads) == 22
        and n_seasons == 12
        and n_cells == 264
    )
    if not is_full_264:
        return "PARTIAL_ONLY"
    if (
        joint_win_leads >= THRESHOLDS_FULL_264["joint_win_leads_min"]
        and joint_win_seasons >= THRESHOLDS_FULL_264["joint_win_seasons_min"]
        and joint_win_cells >= THRESHOLDS_FULL_264["joint_win_cells_min"]
        and global_joint_improved
    ):
        return "COVERAGE_ONLY"
    return "NOT_MET"


def evaluate_comparison(
    comparison_id: str,
    source_csv: str,
    model_label: str,
    ref_label: str,
    model_cells: SeriesMap,
    ref_cells: SeriesMap,
    leads: Sequence[int],
) -> Dict[str, Any]:
    """Evaluate exact cell, per-lead, per-season, and global coverage stats."""
    lead_tuple = tuple(leads)
    n_leads = len(lead_tuple)
    n_seasons = len(MONTHS)
    n_cells = n_leads * n_seasons

    expected_keys = _expected_cell_keys(lead_tuple)
    if not expected_keys.issubset(model_cells.keys()):
        raise ValueError(
            f"Comparison {comparison_id}: model series missing required cells"
        )
    if not expected_keys.issubset(ref_cells.keys()):
        raise ValueError(
            f"Comparison {comparison_id}: reference series missing required cells"
        )

    model_mean_r = statistics.fmean(
        model_cells[(lead, month)][0]
        for lead in lead_tuple
        for month in MONTHS
    )
    ham_mean_r = statistics.fmean(
        ref_cells[(lead, month)][0]
        for lead in lead_tuple
        for month in MONTHS
    )
    delta_mean_r = model_mean_r - ham_mean_r

    model_mean_rmse = statistics.fmean(
        model_cells[(lead, month)][1]
        for lead in lead_tuple
        for month in MONTHS
    )
    ham_mean_rmse = statistics.fmean(
        ref_cells[(lead, month)][1]
        for lead in lead_tuple
        for month in MONTHS
    )
    delta_mean_rmse = model_mean_rmse - ham_mean_rmse

    global_joint_improved = (
        model_mean_r > ham_mean_r and model_mean_rmse < ham_mean_rmse
    )

    r_win_cells = 0
    rmse_win_cells = 0
    joint_win_cells = 0
    for lead in lead_tuple:
        for month in MONTHS:
            mod_r, mod_rmse = model_cells[(lead, month)]
            ref_r, ref_rmse = ref_cells[(lead, month)]
            r_win = mod_r > ref_r
            rmse_win = mod_rmse < ref_rmse
            if r_win:
                r_win_cells += 1
            if rmse_win:
                rmse_win_cells += 1
            if r_win and rmse_win:
                joint_win_cells += 1

    r_win_leads = 0
    rmse_win_leads = 0
    joint_win_leads = 0
    for lead in lead_tuple:
        mod_lead_r = statistics.fmean(
            model_cells[(lead, month)][0] for month in MONTHS
        )
        ref_lead_r = statistics.fmean(
            ref_cells[(lead, month)][0] for month in MONTHS
        )
        mod_lead_rmse = statistics.fmean(
            model_cells[(lead, month)][1] for month in MONTHS
        )
        ref_lead_rmse = statistics.fmean(
            ref_cells[(lead, month)][1] for month in MONTHS
        )
        r_win = mod_lead_r > ref_lead_r
        rmse_win = mod_lead_rmse < ref_lead_rmse
        if r_win:
            r_win_leads += 1
        if rmse_win:
            rmse_win_leads += 1
        if r_win and rmse_win:
            joint_win_leads += 1

    r_win_seasons = 0
    rmse_win_seasons = 0
    joint_win_seasons = 0
    for month in MONTHS:
        mod_season_r = statistics.fmean(
            model_cells[(lead, month)][0] for lead in lead_tuple
        )
        ref_season_r = statistics.fmean(
            ref_cells[(lead, month)][0] for lead in lead_tuple
        )
        mod_season_rmse = statistics.fmean(
            model_cells[(lead, month)][1] for lead in lead_tuple
        )
        ref_season_rmse = statistics.fmean(
            ref_cells[(lead, month)][1] for lead in lead_tuple
        )
        r_win = mod_season_r > ref_season_r
        rmse_win = mod_season_rmse < ref_season_rmse
        if r_win:
            r_win_seasons += 1
        if rmse_win:
            rmse_win_seasons += 1
        if r_win and rmse_win:
            joint_win_seasons += 1

    coverage_status = classify_coverage_status(
        leads=lead_tuple,
        n_seasons=n_seasons,
        n_cells=n_cells,
        joint_win_leads=joint_win_leads,
        joint_win_seasons=joint_win_seasons,
        joint_win_cells=joint_win_cells,
        global_joint_improved=global_joint_improved,
    )

    return {
        "comparison_id": comparison_id,
        "source_csv": source_csv,
        "model": model_label,
        "reference": ref_label,
        "lead_range": f"{lead_tuple[0]}-{lead_tuple[-1]}",
        "n_cells": n_cells,
        "n_leads": n_leads,
        "n_seasons": n_seasons,
        "model_mean_r": model_mean_r,
        "ham_mean_r": ham_mean_r,
        "delta_mean_r": delta_mean_r,
        "model_mean_rmse": model_mean_rmse,
        "ham_mean_rmse": ham_mean_rmse,
        "delta_mean_rmse": delta_mean_rmse,
        "global_joint_improved": global_joint_improved,
        "r_win_cells": r_win_cells,
        "rmse_win_cells": rmse_win_cells,
        "joint_win_cells": joint_win_cells,
        "r_win_leads": r_win_leads,
        "rmse_win_leads": rmse_win_leads,
        "joint_win_leads": joint_win_leads,
        "r_win_seasons": r_win_seasons,
        "rmse_win_seasons": rmse_win_seasons,
        "joint_win_seasons": joint_win_seasons,
        "coverage_status": coverage_status,
    }


def run_phase0_coverage(
    root_dir: Path, out_dir: Path
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate inputs, compute all 7 comparisons, and write new outputs."""
    grid_series, grid_sha256 = load_grid_cells(root_dir)
    duration_series, duration_sha256 = load_duration_cells(root_dir)
    horizon_series, horizon_sha256 = load_horizon_cells(root_dir)

    cross_table = verify_cross_table_consistency(
        grid_series=grid_series,
        duration_series=duration_series,
        horizon_series=horizon_series,
        abs_tol=CROSS_TABLE_ABS_TOL,
    )

    comparisons = [
        evaluate_comparison(
            comparison_id="grid_post_vs_ham",
            source_csv=GRID_REL_PATH,
            model_label="post",
            ref_label="ham",
            model_cells=grid_series["post"],
            ref_cells=grid_series["ham"],
            leads=FULL_LEADS,
        ),
        evaluate_comparison(
            comparison_id="horizon_xro_post_vs_ham",
            source_csv=HORIZON_REL_PATH,
            model_label="xro/post",
            ref_label="ham/ref",
            model_cells=horizon_series[("xro", "post")],
            ref_cells=horizon_series[("ham", "ref")],
            leads=FULL_LEADS,
        ),
        evaluate_comparison(
            comparison_id="duration_plain24_ft_vs_ham",
            source_csv=DURATION_REL_PATH,
            model_label="plain24/ft",
            ref_label="ham/ref",
            model_cells=duration_series[("plain24", "ft")],
            ref_cells=duration_series[("ham", "ref")],
            leads=DURATION_LEADS,
        ),
        evaluate_comparison(
            comparison_id="duration_plain08_ft_vs_ham",
            source_csv=DURATION_REL_PATH,
            model_label="plain08/ft",
            ref_label="ham/ref",
            model_cells=duration_series[("plain08", "ft")],
            ref_cells=duration_series[("ham", "ref")],
            leads=DURATION_LEADS,
        ),
        evaluate_comparison(
            comparison_id="duration_drop24_ft_vs_ham",
            source_csv=DURATION_REL_PATH,
            model_label="drop24/ft",
            ref_label="ham/ref",
            model_cells=duration_series[("drop24", "ft")],
            ref_cells=duration_series[("ham", "ref")],
            leads=DURATION_LEADS,
        ),
        evaluate_comparison(
            comparison_id="duration_drop08_ft_vs_ham",
            source_csv=DURATION_REL_PATH,
            model_label="drop08/ft",
            ref_label="ham/ref",
            model_cells=duration_series[("drop08", "ft")],
            ref_cells=duration_series[("ham", "ref")],
            leads=DURATION_LEADS,
        ),
        evaluate_comparison(
            comparison_id="duration_xro_early_ref_vs_ham",
            source_csv=DURATION_REL_PATH,
            model_label="xro_early/ref",
            ref_label="ham/ref",
            model_cells=duration_series[("xro_early", "ref")],
            ref_cells=duration_series[("ham", "ref")],
            leads=DURATION_LEADS,
        ),
    ]

    audit_payload = {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "formal_pass_issued": False,
        "note": AUDIT_NOTE,
        "xro_early_full_264_available": False,
        "thresholds_full_264": dict(THRESHOLDS_FULL_264),
        "inputs": [
            {
                "relative_path": GRID_REL_PATH,
                "sha256": grid_sha256,
                "valid": True,
            },
            {
                "relative_path": DURATION_REL_PATH,
                "sha256": duration_sha256,
                "valid": True,
            },
            {
                "relative_path": HORIZON_REL_PATH,
                "sha256": horizon_sha256,
                "valid": True,
            },
        ],
        "cross_table_consistency": cross_table,
        "comparisons_valid": True,
        "comparison_count": len(comparisons),
        "outputs": {
            "coverage_csv": "coverage.csv",
            "audit_json": "audit.json",
        },
    }

    out_dir.mkdir(parents=True, exist_ok=False)

    coverage_path = out_dir / "coverage.csv"
    with coverage_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COVERAGE_CSV_COLUMNS)
        writer.writeheader()
        for row in comparisons:
            writer.writerow(row)

    audit_path = out_dir / "audit.json"
    with audit_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(audit_payload, handle, indent=2)
        handle.write("\n")

    return comparisons, audit_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 0 historical descriptive coverage audit for Nino3.4 "
            "cell-level CSV summaries."
        )
    )
    parser.add_argument(
        "--root",
        default="results/nino34",
        help="Input directory containing grid/, duration/, and horizon/ CSVs.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="New output directory for coverage.csv and audit.json (must not exist).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_phase0_coverage(Path(args.root), Path(args.out))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
