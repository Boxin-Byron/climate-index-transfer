"""Supplementary state-pair heat-memory sensitivity check (Phase 1, exploratory).

Usage:
    python -B -m scripts.ocean_state_pairs --root RUN --data data --out RUN/state
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m scripts.ocean_state_pairs --root RUN --data data --out RUN/state")

import argparse, csv, io, math, sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ocean import analogs, release

if TYPE_CHECKING:
    import numpy as np

PRIMARY_MODEL: str = "B"
SODA_ARCHIVE_NAME, SODA_FIRST, SODA_STOP, SODA_YEARS, INPUT_MONTHS = "SODA", 2, 100, 98, 3
AUDIT_SCHEMA_VERSION, BLOCK_LENGTH = 1, 3
DEFAULT_BOOTSTRAP_DRAWS, DEFAULT_BOOTSTRAP_BATCH_SIZE, DEFAULT_BOOTSTRAP_SEED = 10000, 500, 20261226
OUTPUT_FILENAMES: Tuple[str, ...] = ("points.csv", "stability.csv")
STABILITY_METRICS: Tuple[str, ...] = (
    "warm_truth", "cold_truth", "cmw_truth", "warm_b", "cold_b", "cmw_b", "cmw_b_minus_truth",
)
_EMPTY_VALUE_COLS: Tuple[str, ...] = (
    "warm_s0", "warm_h", "warm_truth", "warm_b", "cold_s0", "cold_h", "cold_truth", "cold_b",
    "cmw_s0", "cmw_h", "cmw_truth", "cmw_b", "cmw_b_minus_truth",
)
POINTS_CSV_COLUMNS: Tuple[str, ...] = (
    "source", "band", "lead_start", "lead_end", "n_cells_total", "n_warm_cells", "n_cold_cells",
    "n_common_cells", "n_warm_pairs", "n_cold_pairs",
) + _EMPTY_VALUE_COLS
STABILITY_CSV_COLUMNS: Tuple[str, ...] = (
    "band", "metric", "point", "boot_n_total", "boot_n_valid", "boot_p025", "boot_p975",
    "n_cells_total", "point_common_cells", "boot_cells_min", "boot_cells_p025", "boot_cells_p50",
    "boot_cells_p975", "boot_cells_max", "l3o_n_total", "l3o_n_valid", "l3o_min", "l3o_max",
    "l3o_cells_min", "l3o_cells_max",
)


def _render_csv_bytes(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        out_row: List[str] = []
        for col in columns:
            val = row[col]
            if val is None:
                out_row.append("")
            elif isinstance(val, int) and not isinstance(val, bool):
                out_row.append(str(val))
            elif isinstance(val, str):
                out_row.append(val)
            else:
                out_row.append(analogs._format_float(val, col))
        writer.writerow(out_row)
    return buf.getvalue().encode("utf-8")


def _validate_cube(arr: Any, expected_shape: Tuple[int, int, int], label: str) -> np.ndarray:
    import numpy as np

    raw = np.asarray(arr)
    if raw.dtype.kind not in ("f", "i", "u"):
        raise analogs.AnalogError(f"Non-numeric dtype for {label}: {raw.dtype}")
    out = np.ascontiguousarray(raw, dtype=np.float64)
    if out.shape != expected_shape:
        raise analogs.AnalogError(f"Invalid shape for {label}: expected {expected_shape}, got {out.shape}")
    if not bool(np.isfinite(out).all()):
        raise analogs.AnalogError(f"Non-finite values detected in {label}")
    return out


def _require_pos_ints(*pairs: Tuple[Any, str]) -> None:
    for val, name in pairs:
        if not analogs._is_strict_int(val) or val < 1:
            raise analogs.AnalogError(f"{name} must be a positive integer")


def _validate_audit(run_root: Path, neural_models: Tuple[str, ...], pred_sha: str) -> None:
    label = "metadata/audit.json"
    try:
        release._require_regular_dir(run_root / "metadata", "metadata")
        audit_path = run_root / "metadata" / "audit.json"
        release._require_regular_file(audit_path, label)
        audit, _ = analogs._load_json_strict(audit_path, label)

        if "schema_version" in audit and release._require_pos_int(audit["schema_version"], f"{label}.schema_version") != AUDIT_SCHEMA_VERSION:
            raise analogs.AnalogError(f"{label}.schema_version mismatch")
        if not isinstance(audit.get("primary"), str) or audit["primary"] != PRIMARY_MODEL:
            raise analogs.AnalogError(f"{label} primary must strictly equal 'B'")
        expected_models = list(neural_models)
        release._require_str_list(audit.get("models"), expected_models, f"{label}.models")
        if PRIMARY_MODEL not in expected_models:
            raise analogs.AnalogError(f"{label}.models missing primary 'B'")
        if "models_scored" in audit:
            release._require_str_list(audit["models_scored"], expected_models + [analogs.HAM_MODEL], f"{label}.models_scored")
        release._require_int_list(audit.get("seeds"), analogs.SEEDS, f"{label}.seeds")
        static_flag = audit.get("static_required")
        if not analogs._is_strict_bool(static_flag) or static_flag is not (analogs.STATIC_MODEL in neural_models):
            raise analogs.AnalogError(f"{label}.static_required mismatch")
        if "advance_authorized" in audit and audit["advance_authorized"] is not False:
            raise analogs.AnalogError(f"{label}.advance_authorized must be False")
        reviews = release._require_dict(audit.get("reviews"), f"{label}.reviews")
        for key in ("selection_passed", "final_passed", "scores_pass", "physics_pass"):
            if reviews.get(key) is not True:
                raise analogs.AnalogError(f"{label}.reviews.{key} must strictly be True")
        expected_states = len(neural_models) * len(analogs.SEEDS)
        replay = release._require_dict(audit.get("replay"), f"{label}.replay")
        for key in ("refit_states_verified", "model_seed_states_replayed"):
            if release._require_pos_int(replay.get(key), f"{label}.replay.{key}") != expected_states:
                raise analogs.AnalogError(f"{label}.replay.{key} mismatch")
        tol = release._require_nonneg_float(replay.get("tolerance"), f"{label}.replay.tolerance")
        if tol <= 0.0:
            raise analogs.AnalogError(f"{label}.replay.tolerance must be positive")
        max_errors = release._require_dict(audit.get("max_errors"), f"{label}.max_errors")
        if release._require_nonneg_float(max_errors.get("replay_max_abs_err"), f"{label}.replay_max_abs_err") > tol:
            raise analogs.AnalogError(f"{label}.replay_max_abs_err exceeds tolerance")
        for key in ("scores_nonfinite_error", "physics_nonfinite_error"):
            if max_errors.get(key) is not False:
                raise analogs.AnalogError(f"{label}.max_errors.{key} must be False")
        if "checks_counts" in audit:
            cc = release._require_dict(audit["checks_counts"], f"{label}.checks_counts")
            for p in ("scores", "physics"):
                if release._require_nonneg_int(cc.get(f"{p}_failed"), f"{label}.{p}_failed") != 0:
                    raise analogs.AnalogError(f"{label}.checks_counts.{p}_failed must be 0")
                tot = release._require_pos_int(cc.get(f"{p}_total"), f"{label}.{p}_total")
                if release._require_nonneg_int(cc.get(f"{p}_passed"), f"{label}.{p}_passed") != tot:
                    raise analogs.AnalogError(f"{label}.checks_counts.{p}_passed mismatch")
            if release._require_pos_int(cc.get("physical_artifacts_verified"), f"{label}.physical_artifacts_verified") != expected_states:
                raise analogs.AnalogError(f"{label}.checks_counts.physical_artifacts_verified mismatch")
        digests = release._require_dict(audit.get("artifact_digests"), f"{label}.artifact_digests")
        if analogs._validate_sha256(digests.get("predictions_sha256"), f"{label}.predictions_sha256") != pred_sha:
            raise analogs.AnalogError(f"{label}.predictions_sha256 mismatch")
        if "truth_sha256" in digests:
            analogs._validate_sha256(digests["truth_sha256"], f"{label}.truth_sha256")
    except release.ReleaseError as exc:
        raise analogs.AnalogError(str(exc)) from exc


def _load_soda_cubes(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not data_dir.is_dir():
        raise analogs.AnalogError("Data directory does not exist or is not a directory")
    from ocean import data as ocean_data
    from ocean import perturb as ocean_perturb

    archive = ocean_data.load_archive(data_dir, SODA_ARCHIVE_NAME)
    if archive.name != SODA_ARCHIVE_NAME:
        raise analogs.AnalogError("Loaded archive name mismatch for SODA")
    issues = ocean_data.make_issues(archive, SODA_FIRST, SODA_STOP, INPUT_MONTHS)
    masks = ocean_perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
    s0_f32, h_f32 = ocean_perturb.compute_hydrographic_proxies(archive, issues, ocean_data.batch, ocean_data.cube, masks["s0_weights"], masks["h_weights"], batch_size=64)
    shape = (SODA_YEARS, analogs.SEASONS, analogs.LEADS)
    return _validate_cube(s0_f32, shape, "SODA.S0"), _validate_cube(h_f32, shape, "SODA.H"), _validate_cube(ocean_data.cube(issues, issues.y), shape, "SODA.truth")


def _qualify_cell_pairs(
    s0_vec: np.ndarray, h_vec: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    s0_i, s0_j, h_i, h_j = s0_vec[idx_i], s0_vec[idx_j], h_vec[idx_i], h_vec[idx_j]
    qual = (np.abs(s0_i - s0_j) <= analogs.S0_MAX_DIFF) & (np.abs(h_i - h_j) >= analogs.H_MIN_DIFF)
    warm = qual & (s0_i >= analogs.WARM_MIN_S0) & (s0_j >= analogs.WARM_MIN_S0)
    cold = qual & (s0_i <= analogs.COLD_MAX_S0) & (s0_j <= analogs.COLD_MAX_S0)
    i_gt_j = h_i > h_j
    hi = np.where(i_gt_j, idx_i, idx_j)
    lo = np.where(i_gt_j, idx_j, idx_i)
    if bool(np.any(qual)) and not bool(np.all(h_vec[hi[qual]] > h_vec[lo[qual]])):
        raise analogs.AnalogError("Pair orientation invariant violated")
    return warm, cold, hi, lo


def compute_point_rows(
    source: str,
    s0: np.ndarray,
    h: np.ndarray,
    truth: np.ndarray,
    pred_b: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Compute common-cell two-stage state-pair point summaries in float64."""
    import numpy as np

    if s0.ndim != 3 or s0.shape[1:] != (analogs.SEASONS, analogs.LEADS) or int(s0.shape[0]) < 2:
        raise analogs.AnalogError(f"Invalid cube shape for {source}")
    n_years = int(s0.shape[0])
    shape = (n_years, analogs.SEASONS, analogs.LEADS)
    s0_c = _validate_cube(s0, shape, f"{source}.S0")
    h_c = _validate_cube(h, shape, f"{source}.H")
    t_c = _validate_cube(truth, shape, f"{source}.truth")
    b_c = None if pred_b is None else _validate_cube(pred_b, shape, f"{source}.B")
    cubes = (s0_c, h_c, t_c) if b_c is None else (s0_c, h_c, t_c, b_c)

    idx_i, idx_j = np.triu_indices(n_years, k=1)
    has_warm = np.zeros((analogs.SEASONS, analogs.LEADS), dtype=bool)
    has_cold = np.zeros((analogs.SEASONS, analogs.LEADS), dtype=bool)
    common_w_pairs = np.zeros((analogs.SEASONS, analogs.LEADS), dtype=np.int64)
    common_c_pairs = np.zeros((analogs.SEASONS, analogs.LEADS), dtype=np.int64)
    warm_means = np.full((analogs.SEASONS, analogs.LEADS, len(cubes)), np.nan, dtype=np.float64)
    cold_means = np.full((analogs.SEASONS, analogs.LEADS, len(cubes)), np.nan, dtype=np.float64)

    for k in range(analogs.SEASONS):
        for l_idx in range(analogs.LEADS):
            warm, cold, hi, lo = _qualify_cell_pairs(s0_c[:, k, l_idx], h_c[:, k, l_idx], idx_i, idx_j)
            nw, nc = int(np.sum(warm)), int(np.sum(cold))
            has_warm[k, l_idx], has_cold[k, l_idx] = nw > 0, nc > 0
            if nw == 0 or nc == 0:
                continue
            common_w_pairs[k, l_idx], common_c_pairs[k, l_idx] = nw, nc
            for f_idx, cube in enumerate(cubes):
                vec = cube[:, k, l_idx]
                w_diff, c_diff = vec[hi[warm]] - vec[lo[warm]], vec[hi[cold]] - vec[lo[cold]]
                if not (bool(np.isfinite(w_diff).all()) and bool(np.isfinite(c_diff).all())):
                    raise analogs.AnalogError(f"Non-finite pair difference in {source}")
                warm_means[k, l_idx, f_idx] = analogs._clean_float(float(np.mean(w_diff, dtype=np.float64)), source)
                cold_means[k, l_idx, f_idx] = analogs._clean_float(float(np.mean(c_diff, dtype=np.float64)), source)

    rows: List[Dict[str, Any]] = []
    for band_name, lead_start, lead_end in analogs.BANDS:
        sl = slice(lead_start - analogs.LEAD_START, lead_end - analogs.LEAD_START + 1)
        w_mask, c_mask = has_warm[:, sl], has_cold[:, sl]
        common = w_mask & c_mask
        n_common = int(np.sum(common))
        row: Dict[str, Any] = {
            "source": source, "band": band_name, "lead_start": int(lead_start), "lead_end": int(lead_end),
            "n_cells_total": int(common.size), "n_warm_cells": int(np.sum(w_mask)),
            "n_cold_cells": int(np.sum(c_mask)), "n_common_cells": n_common,
            "n_warm_pairs": int(np.sum(common_w_pairs[:, sl])), "n_cold_pairs": int(np.sum(common_c_pairs[:, sl])),
        }
        if n_common == 0:
            row.update({col: None for col in _EMPTY_VALUE_COLS})
        else:
            wm = np.mean(warm_means[:, sl, :][common], axis=0, dtype=np.float64)
            cm = np.mean(cold_means[:, sl, :][common], axis=0, dtype=np.float64)
            field_keys = ("s0", "h", "truth") if b_c is None else ("s0", "h", "truth", "b")
            for f_idx, key in enumerate(field_keys):
                wv = analogs._clean_float(float(wm[f_idx]), f"{source}.{band_name}.warm_{key}")
                cv = analogs._clean_float(float(cm[f_idx]), f"{source}.{band_name}.cold_{key}")
                row[f"warm_{key}"], row[f"cold_{key}"] = wv, cv
                row[f"cmw_{key}"] = analogs._clean_float(cv - wv, f"{source}.{band_name}.cmw_{key}")
            if b_c is None:
                row.update({"warm_b": None, "cold_b": None, "cmw_b": None, "cmw_b_minus_truth": None})
            else:
                row["cmw_b_minus_truth"] = analogs._clean_float(row["cmw_b"] - row["cmw_truth"], f"{source}.{band_name}.cmw_b_minus_truth")
        rows.append(row)
    return rows


def _band_column_indices(n_seasons: int, n_leads: int) -> Tuple[np.ndarray, ...]:
    import numpy as np

    return tuple(
        np.array(
            [k * n_leads + l_idx for k in range(n_seasons) for l_idx in range(ls - analogs.LEAD_START, le - analogs.LEAD_START + 1)],
            dtype=np.int64,
        )
        for _name, ls, le in analogs.BANDS
    )


def make_block_bootstrap_indices(
    n_years: int, n_draws: int = DEFAULT_BOOTSTRAP_DRAWS, *,
    block_length: int = BLOCK_LENGTH, seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generate synchronous circular block bootstrap target-year indices."""
    import numpy as np

    _require_pos_ints((n_years, "n_years"), (n_draws, "n_draws"), (block_length, "block_length"))
    if not analogs._is_strict_int(seed) or seed < 0:
        raise analogs.AnalogError("seed must be a non-negative integer")
    n_blocks = (n_years + block_length - 1) // block_length
    starts = np.random.default_rng(seed).integers(0, n_years, size=(n_draws, n_blocks))
    offsets = np.arange(block_length, dtype=np.int64)
    return ((starts[:, :, None] + offsets) % n_years).reshape(n_draws, n_blocks * block_length)[:, :n_years]


def make_leave_block_out_weights(n_years: int, block_length: int = BLOCK_LENGTH) -> np.ndarray:
    """Build non-circular leave-block-out binary year weights [n_windows, n_years]."""
    import numpy as np

    if not (analogs._is_strict_int(n_years) and analogs._is_strict_int(block_length)):
        raise analogs.AnalogError("n_years and block_length must be integers")
    if block_length < 1 or n_years < block_length:
        raise analogs.AnalogError("Invalid n_years / block_length for leave-block-out")
    n_windows = n_years - block_length + 1
    weights = np.ones((n_windows, n_years), dtype=np.int64)
    for start in range(n_windows):
        weights[start, start : start + block_length] = 0
    return weights


def _build_pair_matrices(s0: np.ndarray, h: np.ndarray, truth: np.ndarray, pred_b: np.ndarray) -> Dict[str, np.ndarray]:
    import numpy as np
    n_years, n_seasons, n_leads = s0.shape
    idx_i, idx_j = np.triu_indices(n_years, k=1)
    mats = {k: np.zeros((int(idx_i.size), n_seasons * n_leads), dtype=np.float64) for k in ("w_m", "c_m", "w_dt", "c_dt", "w_db", "c_db")}
    for k in range(n_seasons):
        for l_idx in range(n_leads):
            col = k * n_leads + l_idx
            warm, cold, hi, lo = _qualify_cell_pairs(s0[:, k, l_idx], h[:, k, l_idx], idx_i, idx_j)
            for tag, mask in (("w", warm), ("c", cold)):
                if not bool(np.any(mask)):
                    continue
                dt, db = truth[hi[mask], k, l_idx] - truth[lo[mask], k, l_idx], pred_b[hi[mask], k, l_idx] - pred_b[lo[mask], k, l_idx]
                if not (bool(np.isfinite(dt).all()) and bool(np.isfinite(db).all())):
                    raise analogs.AnalogError("Non-finite pair difference")
                mats[f"{tag}_m"][mask, col], mats[f"{tag}_dt"][mask, col], mats[f"{tag}_db"][mask, col] = 1.0, dt, db
    mats.update({"n_years": np.array(n_years, dtype=np.int64), "idx_i": idx_i, "idx_j": idx_j})
    return mats


def _evaluate_weighted_bands(
    pair_data: Mapping[str, np.ndarray], year_weights: np.ndarray, band_cols: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    import numpy as np

    n_years = int(pair_data["n_years"])
    if (
        year_weights.ndim != 2 or year_weights.shape[1] != n_years
        or year_weights.dtype == np.bool_ or not np.issubdtype(year_weights.dtype, np.integer)
    ):
        raise analogs.AnalogError("year_weights must be a 2D integer matrix")
    n_batch, n_bands, n_metrics = int(year_weights.shape[0]), len(band_cols), len(STABILITY_METRICS)
    if n_batch == 0:
        return np.empty((n_metrics, n_bands, 0), dtype=np.float64), np.empty((n_bands, 0), dtype=np.int64)
    if int(np.min(year_weights)) < 0:
        raise analogs.AnalogError("year_weights must be non-negative")
    max_w, n_pairs = int(np.max(year_weights)), int(pair_data["idx_i"].size)
    if max_w > 0 and max_w * max_w * max(n_pairs, 1) > (1 << 52):
        raise analogs.AnalogError("year_weights too large for exact float64 pair-weight sums")

    m_f = year_weights.astype(np.float64, copy=False)
    w_pairs = m_f[:, pair_data["idx_i"]] * m_f[:, pair_data["idx_j"]]
    den_w, den_c = w_pairs @ pair_data["w_m"], w_pairs @ pair_data["c_m"]
    common = (den_w > 0.0) & (den_c > 0.0)
    safe_w, safe_c = np.where(common, den_w, 1.0), np.where(common, den_c, 1.0)
    cell = [
        np.where(common, (w_pairs @ pair_data[key]) / den, 0.0)
        for key, den in (("w_dt", safe_w), ("c_dt", safe_c), ("w_db", safe_w), ("c_db", safe_c))
    ]
    if not all(bool(np.isfinite(a).all()) for a in cell):
        raise analogs.AnalogError("Non-finite weighted cell mean encountered")
    metrics = np.full((n_metrics, n_bands, n_batch), np.nan, dtype=np.float64)
    counts = np.zeros((n_bands, n_batch), dtype=np.int64)
    for b_idx, cols in enumerate(band_cols):
        cnt = np.sum(common[:, cols], axis=1, dtype=np.int64)
        counts[b_idx] = cnt
        valid = cnt > 0
        if not bool(np.any(valid)):
            continue
        safe_cnt = np.where(valid, cnt, 1).astype(np.float64)
        wt, ct, wb, cb = (np.sum(a[:, cols], axis=1, dtype=np.float64) / safe_cnt for a in cell)
        cmw_t, cmw_b = ct - wt, cb - wb
        for m_idx, vec in enumerate((wt, ct, cmw_t, wb, cb, cmw_b, cmw_b - cmw_t)):
            if not bool(np.isfinite(vec[valid]).all()):
                raise analogs.AnalogError("Non-finite weighted band metric encountered")
            metrics[m_idx, b_idx, valid] = vec[valid]
    return metrics, counts


def compute_godas_stability(
    s0: np.ndarray, h: np.ndarray, truth: np.ndarray, pred_b: np.ndarray,
    point_rows: Sequence[Mapping[str, Any]], *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS, batch_size: int = DEFAULT_BOOTSTRAP_BATCH_SIZE,
    block_length: int = BLOCK_LENGTH, boot_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> List[Dict[str, Any]]:
    """Compute GODAS synchronous circular block bootstrap and non-circular L3O stability."""
    import numpy as np

    _require_pos_ints((n_draws, "n_draws"), (batch_size, "batch_size"), (block_length, "block_length"))
    if not analogs._is_strict_int(boot_seed) or boot_seed < 0:
        raise analogs.AnalogError("boot_seed must be a non-negative integer")
    if s0.ndim != 3:
        raise analogs.AnalogError("Invalid GODAS.S0 cube shape")
    n_years = int(s0.shape[0])
    shape = (n_years, analogs.SEASONS, analogs.LEADS)
    pair_data = _build_pair_matrices(
        _validate_cube(s0, shape, "GODAS.S0"), _validate_cube(h, shape, "GODAS.H"),
        _validate_cube(truth, shape, "GODAS.truth"), _validate_cube(pred_b, shape, "GODAS.B"),
    )
    band_cols = _band_column_indices(analogs.SEASONS, analogs.LEADS)
    point_by_band = {str(r["band"]): r for r in point_rows}

    boot_idx = make_block_bootstrap_indices(n_years, n_draws, block_length=block_length, seed=boot_seed)
    boot_m = np.empty((len(STABILITY_METRICS), len(analogs.BANDS), n_draws), dtype=np.float64)
    boot_c = np.empty((len(analogs.BANDS), n_draws), dtype=np.int64)
    for start in range(0, n_draws, batch_size):
        stop = min(start + batch_size, n_draws)
        k_batch = stop - start
        mult = np.zeros((k_batch, n_years), dtype=np.int64)
        np.add.at(mult, (np.arange(k_batch, dtype=np.int64)[:, None], boot_idx[start:stop]), 1)
        boot_m[:, :, start:stop], boot_c[:, start:stop] = _evaluate_weighted_bands(pair_data, mult, band_cols)

    l3o_w = make_leave_block_out_weights(n_years, block_length=block_length)
    l3o_m, l3o_c = _evaluate_weighted_bands(pair_data, l3o_w, band_cols)

    rows: List[Dict[str, Any]] = []
    for b_idx, (band_name, _ls, _le) in enumerate(analogs.BANDS):
        prow = point_by_band[band_name]
        b_cnt, l_cnt = boot_c[b_idx], l3o_c[b_idx]
        b_valid, l_valid = b_cnt > 0, l_cnt > 0
        b_n_valid, l_n_valid = int(np.sum(b_valid)), int(np.sum(l_valid))
        b_pct = np.percentile(b_cnt.astype(np.float64), [2.5, 50.0, 97.5])
        for m_idx, metric_name in enumerate(STABILITY_METRICS):
            if b_n_valid == 0:
                p025 = p975 = None
            else:
                bp = np.percentile(boot_m[m_idx, b_idx, b_valid], [2.5, 97.5])
                p025 = analogs._clean_float(float(bp[0]), f"{band_name}.{metric_name}.boot_p025")
                p975 = analogs._clean_float(float(bp[1]), f"{band_name}.{metric_name}.boot_p975")
            if l_n_valid == 0:
                l_min = l_max = None
            else:
                lv = l3o_m[m_idx, b_idx, l_valid]
                l_min = analogs._clean_float(float(np.min(lv)), f"{band_name}.{metric_name}.l3o_min")
                l_max = analogs._clean_float(float(np.max(lv)), f"{band_name}.{metric_name}.l3o_max")
            rows.append({
                "band": band_name, "metric": metric_name, "point": prow[metric_name],
                "boot_n_total": int(n_draws), "boot_n_valid": b_n_valid, "boot_p025": p025, "boot_p975": p975,
                "n_cells_total": int(prow["n_cells_total"]), "point_common_cells": int(prow["n_common_cells"]),
                "boot_cells_min": int(np.min(b_cnt)), "boot_cells_max": int(np.max(b_cnt)),
                "boot_cells_p025": analogs._clean_float(float(b_pct[0]), f"{band_name}.boot_cells_p025"),
                "boot_cells_p50": analogs._clean_float(float(b_pct[1]), f"{band_name}.boot_cells_p50"),
                "boot_cells_p975": analogs._clean_float(float(b_pct[2]), f"{band_name}.boot_cells_p975"),
                "l3o_n_total": int(l3o_w.shape[0]), "l3o_n_valid": l_n_valid, "l3o_min": l_min, "l3o_max": l_max,
                "l3o_cells_min": int(np.min(l_cnt)), "l3o_cells_max": int(np.max(l_cnt)),
            })
    return rows


def run_state_pairs(
    root: Union[Path, str], data: Union[Path, str], out: Union[Path, str], *,
    base_tol: float = analogs.DEFAULT_BASE_TOL, n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    batch_size: int = DEFAULT_BOOTSTRAP_BATCH_SIZE, boot_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate inputs, compute GODAS+SODA state-pair tables, and write two CSVs."""
    if not analogs._is_finite_number(base_tol) or float(base_tol) < 0.0:
        raise analogs.AnalogError("base_tol must be a non-negative finite number")
    _require_pos_ints((n_draws, "n_draws"), (batch_size, "batch_size"))
    if not analogs._is_strict_int(boot_seed) or boot_seed < 0:
        raise analogs.AnalogError("boot_seed must be a non-negative integer")

    run_root, data_dir, out_dir = Path(root), Path(data), Path(out)
    if not run_root.is_dir():
        raise analogs.AnalogError("Run root does not exist or is not a directory")
    try:
        release._ensure_out_absent(out_dir)
    except release.ReleaseError as exc:
        raise analogs.AnalogError(str(exc)) from exc
    for rel in (run_root / "eval" / "predictions.npz", run_root / "eval" / "summary.json", run_root / "physical"):
        if rel.is_symlink():
            raise analogs.AnalogError("Symlink rejected for required run artifact")

    import numpy as np

    truth_f64, _, neural_preds, neural_models, pred_sha, _, _ = analogs._load_predictions(run_root)
    _validate_audit(run_root, neural_models, pred_sha)
    if PRIMARY_MODEL not in neural_preds:
        raise analogs.AnalogError("Primary model 'B' missing from predictions")
    s0_godas, h_godas, _, _, _, _ = analogs._validate_and_load_physical(run_root, neural_models, truth_f64, neural_preds, float(base_tol))
    b_ens = _validate_cube(np.mean(neural_preds[PRIMARY_MODEL], axis=0, dtype=np.float64), (analogs.YEARS, analogs.SEASONS, analogs.LEADS), "GODAS.B")
    s0_soda, h_soda, truth_soda = _load_soda_cubes(data_dir)
    godas_points = compute_point_rows("GODAS", s0_godas, h_godas, truth_f64, pred_b=b_ens)
    point_rows = godas_points + compute_point_rows("SODA", s0_soda, h_soda, truth_soda, pred_b=None)
    stability_rows = compute_godas_stability(s0_godas, h_godas, truth_f64, b_ens, godas_points, n_draws=n_draws, batch_size=batch_size, block_length=BLOCK_LENGTH, boot_seed=boot_seed)
    try:
        release._write_release_bundle(out_dir, {"points.csv": _render_csv_bytes(POINTS_CSV_COLUMNS, point_rows), "stability.csv": _render_csv_bytes(STABILITY_CSV_COLUMNS, stability_rows)})
    except release.ReleaseError as exc:
        raise analogs.AnalogError(str(exc)) from exc
    return point_rows, stability_rows


def _nonneg_finite_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected float, got {raw!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(f"Value must be finite and >= 0, got {raw!r}")
    return value


def _bounded_int(raw: str, minimum: int) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}") from exc
    if value < minimum:
        raise argparse.ArgumentTypeError(f"Value must be >= {minimum}, got {raw!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -B -m scripts.ocean_state_pairs", description="Phase 1 warm/cold state-pair sensitivity check.")
    for flag, hlp in (("--root", "Verified run dir."), ("--data", "SODA NetCDF3 dir."), ("--out", "New output dir.")):
        p.add_argument(flag, type=Path, required=True, help=hlp)
    p.add_argument("--base-tol", type=_nonneg_finite_float, default=analogs.DEFAULT_BASE_TOL)
    p.add_argument("--n-draws", type=lambda s: _bounded_int(s, 1), default=DEFAULT_BOOTSTRAP_DRAWS)
    p.add_argument("--batch-size", type=lambda s: _bounded_int(s, 1), default=DEFAULT_BOOTSTRAP_BATCH_SIZE)
    p.add_argument("--boot-seed", type=lambda s: _bounded_int(s, 0), default=DEFAULT_BOOTSTRAP_SEED)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m scripts.ocean_state_pairs`."""
    args = _build_parser().parse_args(argv)
    try:
        pts, stab = run_state_pairs(
            args.root, args.data, args.out, base_tol=args.base_tol,
            n_draws=args.n_draws, batch_size=args.batch_size, boot_seed=args.boot_seed,
        )
    except Exception as exc:
        print(f"ocean_state_pairs error: {release._sanitize_error(str(exc), (args.root, args.data, args.out))}", file=sys.stderr)
        return analogs.EXIT_ERROR
    print(f"state_pairs completed: points={len(pts)} stability={len(stab)}")
    return analogs.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "PRIMARY_MODEL", "DEFAULT_BOOTSTRAP_DRAWS", "DEFAULT_BOOTSTRAP_BATCH_SIZE", "DEFAULT_BOOTSTRAP_SEED",
    "BLOCK_LENGTH", "OUTPUT_FILENAMES", "STABILITY_METRICS", "POINTS_CSV_COLUMNS", "STABILITY_CSV_COLUMNS",
    "compute_point_rows", "make_block_bootstrap_indices", "make_leave_block_out_weights",
    "compute_godas_stability", "run_state_pairs", "main",
]
