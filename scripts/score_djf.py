"""Frozen DJF Niño3.4 evaluation for the 18-run 3x2x3 factorial matrix.

Reads the 18 completed factorial runs (3 spatial x 2 temporal x 3 seeds) and the
read-only 12-member midterm CNN winter baseline, computes per-seed and
ensemble-then-scored metrics, paired circular block bootstrap confidence
intervals, strong El Nino diagnostics, and writes publishable summary tables
only (no per-year raw forecasts).

Python 3.9 compatible. Uses NumPy for vectorized bootstrap scoring when
installed, with a pure-standard-library fallback sharing the exact same
random.Random(bootstrap_seed) circular block indices and equivalent linear
quantile formulas for high-precision numerical agreement across both backends.
"""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - stdlib-only environment
    np = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = "djf_v1"
SPATIALS = ("cnn", "unet", "fno")
TEMPORALS = ("lstm", "transformer")
SEEDS = (42, 43, 44)
STAGES = ("pre", "post", "scratch")
ELAPSED_KEYS = ("pre", "post", "scratch", "eval", "total")
MIDTERM_STAGE_KEYS = (("pre", "CMIP5"), ("post", "SODA"))

FIRST_YEAR = 1984
LAST_YEAR = 2017
YEARS = tuple(range(FIRST_YEAR, LAST_YEAR + 1))
N_YEARS = len(YEARS)
STRONG_EVENTS = ((1997, "1997/98"), (2015, "2015/16"))

EXPECTED_CSV_HEADER = ["year", "truth", "pre", "post", "scratch"]
EXPECTED_SEASON = "DJF"
EXPECTED_TARGET_COLUMN = 12
EXPECTED_INPUT_SLICE = [27, 30]
EXPECTED_MONTHS = 3
EXPECTED_LEAD = 7
EXPECTED_N_TRAIN = {"CMIP5": 2961, "SODA": 100}
EXPECTED_WEIGHT_FILENAMES = {
    "pre": "pre.pt",
    "post": "post.pt",
    "scratch": "scratch.pt",
}
EXPECTED_INT_HYPERPARAMS = {
    "pre_epochs": 24,
    "ft_epochs": 10,
    "pre_batch_size": 128,
    "ft_batch_size": 20,
}
EXPECTED_FLOAT_HYPERPARAMS = {
    "pre_lr": 0.002,
    "ft_lr": 0.0005,
    "weight_decay": 0.0001,
    "grad_clip": 1.0,
}
EXPECTED_CODE_HASH_KEYS = ("train_djf.py", "factorial.py")
EXPECTED_VERSION_KEYS = ("python", "torch", "numpy", "scipy")

EXPECTED_MIDTERM_C = (30, 50)
EXPECTED_MIDTERM_H = (30, 50)
EXPECTED_MIDTERM_SEEDS = (42, 43, 44)
EXPECTED_MIDTERM_KEYS = frozenset(
    (c, h, s)
    for c in EXPECTED_MIDTERM_C
    for h in EXPECTED_MIDTERM_H
    for s in EXPECTED_MIDTERM_SEEDS
)
EXPECTED_MIDTERM_MEMBERS = len(EXPECTED_MIDTERM_KEYS)

HYPERPARAM_ABS_TOL = 1e-12
TRUTH_ABS_TOL = 1e-7

DEFAULT_BLOCKS = (3, 2, 5)
DEFAULT_DRAWS = 10000
DEFAULT_BOOTSTRAP_SEED = 20261224

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_INT_STR_RE = re.compile(r"^[+-]?[0-9]+$")

OCEAN_STAGE_HEADER = [
    "spatial",
    "temporal",
    "method",
    "stage",
    "member",
    "n_years",
    "first_year",
    "last_year",
    "r",
    "rmse_C",
    "mae_C",
    "bias_C",
    "sd_ratio",
    "err_1997_C",
    "err_2015_C",
]

SEED_METRICS_HEADER = [
    "spatial",
    "temporal",
    "method",
    "stage",
    "seed",
    "n_years",
    "first_year",
    "last_year",
    "r",
    "rmse_C",
    "mae_C",
    "bias_C",
    "sd_ratio",
    "err_1997_C",
    "err_2015_C",
]

PAIRED_COMPARISONS_HEADER = [
    "comparison_group",
    "a",
    "b",
    "block_years",
    "draws",
    "n_years",
    "delta_r",
    "r_ci_low",
    "r_ci_high",
    "r_crosses_zero",
    "delta_rmse_C",
    "rmse_ci_low",
    "rmse_ci_high",
    "rmse_crosses_zero",
    "delta_mae_C",
    "mae_ci_low",
    "mae_ci_high",
    "mae_crosses_zero",
]

STRONG_EVENTS_HEADER = [
    "year",
    "winter",
    "spatial",
    "temporal",
    "method",
    "stage",
    "member",
    "observed_C",
    "predicted_C",
    "error_C",
]

OUTPUT_FILENAMES = (
    "ocean_stage_methods.csv",
    "ensemble_metrics.csv",
    "seed_metrics.csv",
    "paired_comparisons.csv",
    "strong_events.csv",
    "run_config.json",
)


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_safe_version_value(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    if not value or value.strip() == "":
        return False
    if "/" in value or "\\" in value or "\n" in value or "\r" in value:
        return False
    return True


def _parse_strict_int(raw: str, field: str, context: str) -> int:
    if not isinstance(raw, str) or not _INT_STR_RE.match(raw):
        raise ValueError(f"{context}: invalid integer for '{field}': {raw!r}")
    return int(raw)


def _parse_finite_float(raw: str, field: str, context: str) -> float:
    if not isinstance(raw, str) or raw == "":
        raise ValueError(f"{context}: empty float for '{field}'")
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{context}: invalid float for '{field}': {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{context}: non-finite value for '{field}': {raw!r}")
    return val


def expected_task_id(spatial: str, temporal: str, seed: int) -> int:
    """Return canonical task_id (0..17) with seed varying fastest."""
    return (
        SPATIALS.index(spatial) * (len(TEMPORALS) * len(SEEDS))
        + TEMPORALS.index(temporal) * len(SEEDS)
        + SEEDS.index(seed)
    )


def canonical_run_specs() -> List[Tuple[int, str, str, int]]:
    """Return the 18 canonical (task_id, spatial, temporal, seed) tuples."""
    specs: List[Tuple[int, str, str, int]] = []
    for spatial in SPATIALS:
        for temporal in TEMPORALS:
            for seed in SEEDS:
                specs.append((expected_task_id(spatial, temporal, seed), spatial, temporal, seed))
    return specs


def paired_comparison_specs() -> List[Tuple[str, str, str]]:
    """Return all 40 locked paired comparisons across the 9 comparison groups."""
    methods = [f"{s}_{t}" for s in SPATIALS for t in TEMPORALS]
    specs: List[Tuple[str, str, str]] = []

    # 1. vs_midterm_post (6 pairs)
    for m in methods:
        specs.append(("vs_midterm_post", f"{m}_post", "midterm_cnn_post"))

    # 2. midterm_transfer (1 pair)
    specs.append(("midterm_transfer", "midterm_cnn_post", "midterm_cnn_pre"))

    # 3-5. temporal_within_spatial_{post,pre,scratch} (3 x 3 = 9 pairs)
    for stage in ("post", "pre", "scratch"):
        group = f"temporal_within_spatial_{stage}"
        for spatial in SPATIALS:
            specs.append((group, f"{spatial}_transformer_{stage}", f"{spatial}_lstm_{stage}"))

    # 6. spatial_within_temporal_post (6 pairs)
    for temporal in TEMPORALS:
        specs.append(("spatial_within_temporal_post", f"unet_{temporal}_post", f"cnn_{temporal}_post"))
        specs.append(("spatial_within_temporal_post", f"fno_{temporal}_post", f"cnn_{temporal}_post"))
        specs.append(("spatial_within_temporal_post", f"fno_{temporal}_post", f"unet_{temporal}_post"))

    # 7. transfer_post_vs_pre (6 pairs)
    for m in methods:
        specs.append(("transfer_post_vs_pre", f"{m}_post", f"{m}_pre"))

    # 8. transfer_post_vs_scratch (6 pairs)
    for m in methods:
        specs.append(("transfer_post_vs_scratch", f"{m}_post", f"{m}_scratch"))

    # 9. transfer_pre_vs_scratch (6 pairs)
    for m in methods:
        specs.append(("transfer_pre_vs_scratch", f"{m}_pre", f"{m}_scratch"))

    return specs


def compute_ensemble(member_series: Sequence[Sequence[float]]) -> List[float]:
    """Average member forecasts per year prior to scoring."""
    if not member_series:
        raise ValueError("Cannot compute ensemble of zero members")
    length = len(member_series[0])
    if length == 0:
        raise ValueError("Cannot compute ensemble of empty series")
    for idx, series in enumerate(member_series):
        if len(series) != length:
            raise ValueError(f"Ensemble member {idx} length {len(series)} != {length}")
        for val in series:
            if not _is_finite_number(val):
                raise ValueError(f"Non-finite or non-numeric value in ensemble member {idx}")
    n_members = float(len(member_series))
    return [
        sum(float(series[i]) for series in member_series) / n_members
        for i in range(length)
    ]


def compute_metrics(
    pred: Sequence[float],
    truth: Sequence[float],
    allow_zero_variance_pred: bool = False,
) -> Dict[str, float]:
    """Compute population (ddof=0) r, rmse_C, mae_C, bias_C, and sd_ratio.

    Matches scripts/evaluate.py conventions:
    - bias_C = mean(pred - truth)
    - rmse_C = sqrt(mean((pred - truth)^2))
    - mae_C = mean(|pred - truth|)
    - sd_ratio = std(pred, ddof=0) / std(truth, ddof=0)
    - r = cov(pred, truth) / (std(pred) * std(truth))
    """
    n = len(truth)
    if n < 2 or len(pred) != n:
        raise ValueError(f"Series length mismatch or too short: pred={len(pred)}, truth={n}")

    if not (all(_is_finite_number(x) for x in pred) and all(_is_finite_number(x) for x in truth)):
        raise ValueError("Non-finite or non-numeric value encountered in compute_metrics")

    p = [float(x) for x in pred]
    y = [float(x) for x in truth]

    inv_n = 1.0 / float(n)
    mean_p = sum(p) * inv_n
    mean_y = sum(y) * inv_n

    sum_d = 0.0
    sum_sq_d = 0.0
    sum_abs_d = 0.0
    ss_p = 0.0
    ss_y = 0.0
    cov_py = 0.0

    for pi, yi in zip(p, y):
        d = pi - yi
        sum_d += d
        sum_sq_d += d * d
        sum_abs_d += abs(d)
        cp = pi - mean_p
        cy = yi - mean_y
        ss_p += cp * cp
        ss_y += cy * cy
        cov_py += cp * cy

    if ss_y <= 0.0:
        raise ValueError("Zero-variance observations: correlation and sd_ratio are undefined")

    sd_y = math.sqrt(ss_y * inv_n)
    sd_p = math.sqrt(ss_p * inv_n)

    if ss_p <= 0.0:
        if not allow_zero_variance_pred:
            raise ValueError("Zero-variance forecast: correlation r is undefined")
        r_val = math.nan
    else:
        r_val = cov_py / math.sqrt(ss_p * ss_y)

    result = {
        "r": r_val,
        "rmse_C": math.sqrt(sum_sq_d * inv_n),
        "mae_C": sum_abs_d * inv_n,
        "bias_C": sum_d * inv_n,
        "sd_ratio": sd_p / sd_y,
    }
    if not allow_zero_variance_pred and not all(math.isfinite(v) for v in result.values()):
        raise ValueError(f"Non-finite metric computed: {result}")
    return result


def linear_quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile equivalent to numpy.quantile(..., method='linear')."""
    if not sorted_values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    m = len(sorted_values)
    if m == 1:
        return float(sorted_values[0])
    pos = q * float(m - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    v_lo = float(sorted_values[lo])
    v_hi = float(sorted_values[hi])
    return v_lo + frac * (v_hi - v_lo)


def generate_circular_block_indices(
    n: int,
    block: int,
    draws: int,
    bootstrap_seed: int,
) -> List[List[int]]:
    """Generate shared circular block bootstrap year indices using stdlib Random."""
    if not _is_exact_int(n) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    if not _is_exact_int(block) or not (1 <= block <= n):
        raise ValueError(f"block must be an integer in [1, {n}], got {block!r}")
    if not _is_exact_int(draws) or draws < 1:
        raise ValueError(f"draws must be an integer >= 1, got {draws!r}")
    if not _is_exact_int(bootstrap_seed):
        raise ValueError(f"bootstrap_seed must be an integer, got {bootstrap_seed!r}")

    rng = random.Random(bootstrap_seed)
    n_blocks = (n + block - 1) // block
    indices: List[List[int]] = []
    for _ in range(draws):
        row: List[int] = []
        for _ in range(n_blocks):
            start = rng.randrange(n)
            for offset in range(block):
                row.append((start + offset) % n)
        indices.append(row[:n])
    return indices


def _validate_bootstrap_indices_list(indices: Sequence[Sequence[int]], n: int) -> None:
    if not indices:
        raise ValueError("Bootstrap indices must be non-empty")
    for row_idx, row in enumerate(indices):
        if len(row) != n:
            raise ValueError(
                f"Bootstrap indices row {row_idx} width {len(row)} != {n}"
            )
        for k in row:
            if not _is_exact_int(k) or not (0 <= k < n):
                raise ValueError(
                    f"Bootstrap index out of range [0, {n - 1}] at row {row_idx}: {k!r}"
                )


def resolve_compute_backend(backend: str = "auto") -> str:
    if backend == "auto":
        return "numpy" if np is not None else "stdlib"
    if backend == "numpy":
        if np is None:
            raise RuntimeError("NumPy backend requested but numpy is not installed")
        return "numpy"
    if backend == "stdlib":
        return "stdlib"
    raise ValueError(f"Unknown compute backend: {backend!r}")


def _paired_bootstrap_numpy(
    a: Sequence[float],
    b: Sequence[float],
    y: Sequence[float],
    indices_arr: Any,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    draws = int(indices_arr.shape[0])

    dr_chunks: List[Any] = []
    drmse_chunks: List[Any] = []
    dmae_chunks: List[Any] = []

    chunk_size = 1000
    for start in range(0, draws, chunk_size):
        pick = indices_arr[start : start + chunk_size]
        yt = y_arr[pick]
        yz = yt - yt.mean(axis=-1, keepdims=True)
        ss_y = np.sum(yz * yz, axis=-1)
        if np.any(ss_y <= 0.0):
            raise ValueError("Degenerate bootstrap sample: zero-variance observations")

        ap = a_arr[pick]
        az = ap - ap.mean(axis=-1, keepdims=True)
        ss_a = np.sum(az * az, axis=-1)

        bp = b_arr[pick]
        bz = bp - bp.mean(axis=-1, keepdims=True)
        ss_b = np.sum(bz * bz, axis=-1)

        if np.any(ss_a <= 0.0) or np.any(ss_b <= 0.0):
            raise ValueError("Degenerate bootstrap sample: zero-variance forecast")

        r_a = np.sum(az * yz, axis=-1) / np.sqrt(ss_a * ss_y)
        r_b = np.sum(bz * yz, axis=-1) / np.sqrt(ss_b * ss_y)
        da = ap - yt
        db = bp - yt
        rmse_a = np.sqrt(np.mean(da * da, axis=-1))
        rmse_b = np.sqrt(np.mean(db * db, axis=-1))
        mae_a = np.mean(np.abs(da), axis=-1)
        mae_b = np.mean(np.abs(db), axis=-1)

        dr = r_a - r_b
        drmse = rmse_a - rmse_b
        dmae = mae_a - mae_b
        if not (np.isfinite(dr).all() and np.isfinite(drmse).all() and np.isfinite(dmae).all()):
            raise ValueError("Degenerate bootstrap sample: non-finite metric")

        dr_chunks.append(dr)
        drmse_chunks.append(drmse)
        dmae_chunks.append(dmae)

    all_dr = np.concatenate(dr_chunks)
    all_drmse = np.concatenate(drmse_chunks)
    all_dmae = np.concatenate(dmae_chunks)

    q_r = np.quantile(all_dr, [0.025, 0.975])
    q_rmse = np.quantile(all_drmse, [0.025, 0.975])
    q_mae = np.quantile(all_dmae, [0.025, 0.975])
    return (
        (float(q_r[0]), float(q_r[1])),
        (float(q_rmse[0]), float(q_rmse[1])),
        (float(q_mae[0]), float(q_mae[1])),
    )


def _paired_bootstrap_stdlib(
    a: Sequence[float],
    b: Sequence[float],
    y: Sequence[float],
    indices: Sequence[Sequence[int]],
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    a_list = [float(x) for x in a]
    b_list = [float(x) for x in b]
    y_list = [float(x) for x in y]
    n = len(y_list)
    inv_n = 1.0 / float(n)

    dr_vals: List[float] = []
    drmse_vals: List[float] = []
    dmae_vals: List[float] = []

    for row in indices:
        sum_y = 0.0
        sum_a = 0.0
        sum_b = 0.0
        sq_a = 0.0
        sq_b = 0.0
        abs_a = 0.0
        abs_b = 0.0
        for k in row:
            yk = y_list[k]
            ak = a_list[k]
            bk = b_list[k]
            sum_y += yk
            sum_a += ak
            sum_b += bk
            da = ak - yk
            db = bk - yk
            sq_a += da * da
            sq_b += db * db
            abs_a += abs(da)
            abs_b += abs(db)

        mean_y = sum_y * inv_n
        mean_a = sum_a * inv_n
        mean_b = sum_b * inv_n

        ss_y = 0.0
        ss_a = 0.0
        ss_b = 0.0
        cov_a = 0.0
        cov_b = 0.0
        for k in row:
            zy = y_list[k] - mean_y
            za = a_list[k] - mean_a
            zb = b_list[k] - mean_b
            ss_y += zy * zy
            ss_a += za * za
            ss_b += zb * zb
            cov_a += za * zy
            cov_b += zb * zy

        if ss_y <= 0.0:
            raise ValueError("Degenerate bootstrap sample: zero-variance observations")
        if ss_a <= 0.0 or ss_b <= 0.0:
            raise ValueError("Degenerate bootstrap sample: zero-variance forecast")

        r_a = cov_a / math.sqrt(ss_a * ss_y)
        r_b = cov_b / math.sqrt(ss_b * ss_y)
        dr = r_a - r_b
        drmse = math.sqrt(sq_a * inv_n) - math.sqrt(sq_b * inv_n)
        dmae = (abs_a - abs_b) * inv_n
        if not (math.isfinite(dr) and math.isfinite(drmse) and math.isfinite(dmae)):
            raise ValueError("Degenerate bootstrap sample: non-finite metric")

        dr_vals.append(dr)
        drmse_vals.append(drmse)
        dmae_vals.append(dmae)

    dr_vals.sort()
    drmse_vals.sort()
    dmae_vals.sort()
    return (
        (linear_quantile(dr_vals, 0.025), linear_quantile(dr_vals, 0.975)),
        (linear_quantile(drmse_vals, 0.025), linear_quantile(drmse_vals, 0.975)),
        (linear_quantile(dmae_vals, 0.025), linear_quantile(dmae_vals, 0.975)),
    )


def paired_circular_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    y: Sequence[float],
    block: int = 3,
    draws: int = DEFAULT_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    indices: Optional[Sequence[Sequence[int]]] = None,
    indices_arr: Any = None,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Compute paired (a - b) point differences and 95% circular block bootstrap CIs."""
    n = len(y)
    if len(a) != n or len(b) != n:
        raise ValueError(f"Series length mismatch: a={len(a)}, b={len(b)}, y={n}")

    metrics_a = compute_metrics(a, y)
    metrics_b = compute_metrics(b, y)
    delta_r = metrics_a["r"] - metrics_b["r"]
    delta_rmse = metrics_a["rmse_C"] - metrics_b["rmse_C"]
    delta_mae = metrics_a["mae_C"] - metrics_b["mae_C"]

    active_backend = resolve_compute_backend(backend)
    if active_backend == "numpy":
        if indices_arr is None:
            if indices is not None:
                _validate_bootstrap_indices_list(indices, n)
                idx_list = indices
            else:
                idx_list = generate_circular_block_indices(n, block, draws, bootstrap_seed)
            indices_arr = np.asarray(idx_list, dtype=np.intp)
        else:
            indices_arr = np.asarray(indices_arr)
            if (
                indices_arr.dtype == np.bool_
                or not np.issubdtype(indices_arr.dtype, np.integer)
            ):
                raise ValueError(
                    f"Bootstrap indices array must have integer dtype, got {indices_arr.dtype}"
                )
        if (
            indices_arr.ndim != 2
            or int(indices_arr.shape[0]) < 1
            or int(indices_arr.shape[1]) != n
        ):
            raise ValueError(f"Invalid bootstrap indices array shape: {indices_arr.shape}")
        if int(indices_arr.min()) < 0 or int(indices_arr.max()) >= n:
            raise ValueError(
                f"Bootstrap indices out of range [0, {n - 1}]: "
                f"min={int(indices_arr.min())}, max={int(indices_arr.max())}"
            )
        n_draws = int(indices_arr.shape[0])
        r_ci, rmse_ci, mae_ci = _paired_bootstrap_numpy(a, b, y, indices_arr)
    else:
        if indices is not None:
            _validate_bootstrap_indices_list(indices, n)
            idx_list = indices
        else:
            idx_list = generate_circular_block_indices(n, block, draws, bootstrap_seed)
        n_draws = len(idx_list)
        r_ci, rmse_ci, mae_ci = _paired_bootstrap_stdlib(a, b, y, idx_list)

    return {
        "block_years": block,
        "draws": n_draws,
        "n_years": n,
        "delta_r": delta_r,
        "r_ci_low": r_ci[0],
        "r_ci_high": r_ci[1],
        "r_crosses_zero": (r_ci[0] <= 0.0 <= r_ci[1]),
        "delta_rmse_C": delta_rmse,
        "rmse_ci_low": rmse_ci[0],
        "rmse_ci_high": rmse_ci[1],
        "rmse_crosses_zero": (rmse_ci[0] <= 0.0 <= rmse_ci[1]),
        "delta_mae_C": delta_mae,
        "mae_ci_low": mae_ci[0],
        "mae_ci_high": mae_ci[1],
        "mae_crosses_zero": (mae_ci[0] <= 0.0 <= mae_ci[1]),
    }


def _validate_run_json(
    run_dir: Path,
    expected_tid: int,
    expected_spatial: str,
    expected_temporal: str,
    expected_seed: int,
) -> Dict[str, Any]:
    json_path = run_dir / "run.json"
    context = str(json_path)
    if not json_path.is_file():
        raise ValueError(f"Missing run.json: {json_path}")

    try:
        info = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{context}: failed to parse JSON: {exc}") from exc

    if not isinstance(info, dict):
        raise ValueError(f"{context}: top-level JSON must be an object")

    if info.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{context}: expected schema_version={SCHEMA_VERSION!r}, got {info.get('schema_version')!r}"
        )
    if info.get("status") != "completed":
        raise ValueError(f"{context}: run status is not 'completed': {info.get('status')!r}")
    if info.get("smoke") is not False:
        raise ValueError(f"{context}: smoke runs are rejected (smoke={info.get('smoke')!r})")
    if info.get("synthetic") is not False:
        raise ValueError(
            f"{context}: synthetic runs are rejected (synthetic={info.get('synthetic')!r})"
        )
    if info.get("weights_saved_before_eval") is not True:
        raise ValueError(
            f"{context}: weights_saved_before_eval must be True, got {info.get('weights_saved_before_eval')!r}"
        )
    if "error" not in info or info["error"] is not None:
        raise ValueError(f"{context}: error must be null, got {info.get('error')!r}")

    if not _is_exact_int(info.get("task_id")) or info["task_id"] != expected_tid:
        raise ValueError(
            f"{context}: expected task_id={expected_tid}, got {info.get('task_id')!r}"
        )
    if info.get("spatial") != expected_spatial:
        raise ValueError(
            f"{context}: expected spatial={expected_spatial!r}, got {info.get('spatial')!r}"
        )
    if info.get("temporal") != expected_temporal:
        raise ValueError(
            f"{context}: expected temporal={expected_temporal!r}, got {info.get('temporal')!r}"
        )
    if not _is_exact_int(info.get("seed")) or info["seed"] != expected_seed:
        raise ValueError(
            f"{context}: expected seed={expected_seed}, got {info.get('seed')!r}"
        )

    if info.get("season") != EXPECTED_SEASON:
        raise ValueError(
            f"{context}: expected season={EXPECTED_SEASON!r}, got {info.get('season')!r}"
        )
    if not _is_exact_int(info.get("target_column")) or info["target_column"] != EXPECTED_TARGET_COLUMN:
        raise ValueError(
            f"{context}: expected target_column={EXPECTED_TARGET_COLUMN}, got {info.get('target_column')!r}"
        )
    input_slice = info.get("input_slice")
    if (
        not isinstance(input_slice, list)
        or len(input_slice) != 2
        or not all(_is_exact_int(x) for x in input_slice)
        or input_slice != EXPECTED_INPUT_SLICE
    ):
        raise ValueError(
            f"{context}: expected input_slice={EXPECTED_INPUT_SLICE}, got {input_slice!r}"
        )
    if not _is_exact_int(info.get("months")) or info["months"] != EXPECTED_MONTHS:
        raise ValueError(
            f"{context}: expected months={EXPECTED_MONTHS}, got {info.get('months')!r}"
        )
    if not _is_exact_int(info.get("lead")) or info["lead"] != EXPECTED_LEAD:
        raise ValueError(
            f"{context}: expected lead={EXPECTED_LEAD}, got {info.get('lead')!r}"
        )

    for key, expected_val in EXPECTED_INT_HYPERPARAMS.items():
        val = info.get(key)
        if not _is_exact_int(val) or val != expected_val:
            raise ValueError(f"{context}: expected {key}={expected_val}, got {val!r}")

    for key, expected_val in EXPECTED_FLOAT_HYPERPARAMS.items():
        val = info.get(key)
        if not _is_finite_number(val) or abs(float(val) - expected_val) > HYPERPARAM_ABS_TOL:
            raise ValueError(f"{context}: expected {key}={expected_val}, got {val!r}")

    n_train = info.get("n_train")
    if (
        not isinstance(n_train, dict)
        or set(n_train.keys()) != set(EXPECTED_N_TRAIN.keys())
        or not all(
            _is_exact_int(n_train[k]) and n_train[k] == expected_v
            for k, expected_v in EXPECTED_N_TRAIN.items()
        )
    ):
        raise ValueError(f"{context}: expected n_train={EXPECTED_N_TRAIN}, got {n_train!r}")

    train_mse = info.get("train_mse")
    expected_mse_lengths = {
        "pre": EXPECTED_INT_HYPERPARAMS["pre_epochs"],
        "post": EXPECTED_INT_HYPERPARAMS["ft_epochs"],
        "scratch": EXPECTED_INT_HYPERPARAMS["ft_epochs"],
    }
    if not isinstance(train_mse, dict) or set(train_mse.keys()) != set(STAGES):
        raise ValueError(f"{context}: train_mse must be a dict with keys {list(STAGES)}")
    for stage, req_len in expected_mse_lengths.items():
        curve = train_mse[stage]
        if (
            not isinstance(curve, list)
            or len(curve) != req_len
            or not all(_is_finite_number(v) and float(v) >= 0.0 for v in curve)
        ):
            raise ValueError(
                f"{context}: train_mse[{stage!r}] must be a list of {req_len} non-negative finite floats"
            )

    weights = info.get("weights")
    if not isinstance(weights, dict) or weights != EXPECTED_WEIGHT_FILENAMES:
        raise ValueError(
            f"{context}: expected weights={EXPECTED_WEIGHT_FILENAMES!r}, got {weights!r}"
        )
    for stage, fname in EXPECTED_WEIGHT_FILENAMES.items():
        weight_path = run_dir / fname
        if not weight_path.is_file():
            raise ValueError(f"{context}: missing weight file for {stage}: {weight_path}")
        if weight_path.stat().st_size <= 0:
            raise ValueError(f"{context}: empty weight file for {stage}: {weight_path}")

    parameters = info.get("parameters")
    if not _is_exact_int(parameters) or parameters <= 0:
        raise ValueError(f"{context}: parameters must be a positive int, got {parameters!r}")

    elapsed = info.get("elapsed_seconds")
    if not isinstance(elapsed, dict) or set(elapsed.keys()) != set(ELAPSED_KEYS):
        raise ValueError(
            f"{context}: elapsed_seconds must be a dict with exact keys {list(ELAPSED_KEYS)}, "
            f"got {elapsed!r}"
        )
    for key in ELAPSED_KEYS:
        val = elapsed[key]
        if not _is_finite_number(val) or float(val) < 0.0:
            raise ValueError(
                f"{context}: elapsed_seconds[{key!r}] must be a finite non-negative number, got {val!r}"
            )

    code_sha = info.get("code_sha256")
    if not isinstance(code_sha, dict) or set(code_sha.keys()) != set(EXPECTED_CODE_HASH_KEYS):
        raise ValueError(
            f"{context}: code_sha256 must be a dict with exact keys {list(EXPECTED_CODE_HASH_KEYS)}"
        )
    for key in EXPECTED_CODE_HASH_KEYS:
        digest = code_sha[key]
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            raise ValueError(
                f"{context}: code_sha256[{key!r}] must be a 64-char lowercase hex digest"
            )

    versions = info.get("versions")
    if not isinstance(versions, dict) or set(versions.keys()) != set(EXPECTED_VERSION_KEYS):
        raise ValueError(
            f"{context}: versions must be a dict with exact keys {list(EXPECTED_VERSION_KEYS)}"
        )
    for key in EXPECTED_VERSION_KEYS:
        ver_val = versions[key]
        if not _is_safe_version_value(ver_val):
            raise ValueError(
                f"{context}: versions[{key!r}] must be null or a non-empty string without "
                f"path separators or newlines, got {ver_val!r}"
            )

    return info


def _load_predictions_csv(run_dir: Path) -> Tuple[List[float], Dict[str, List[float]]]:
    csv_path = run_dir / "predictions.csv"
    context = str(csv_path)
    if not csv_path.is_file():
        raise ValueError(f"Missing predictions.csv: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        rows = list(reader)

    if not rows:
        raise ValueError(f"{context}: empty predictions.csv")
    header = rows[0]
    if header != EXPECTED_CSV_HEADER:
        raise ValueError(f"{context}: expected header {EXPECTED_CSV_HEADER}, got {header}")

    data_rows = rows[1:]
    if len(data_rows) != N_YEARS:
        raise ValueError(f"{context}: expected {N_YEARS} data rows, got {len(data_rows)}")

    years_seen: List[int] = []
    seen_set = set()
    truth: List[float] = []
    stage_preds: Dict[str, List[float]] = {stage: [] for stage in STAGES}

    for row_idx, row in enumerate(data_rows, start=2):
        if len(row) != len(EXPECTED_CSV_HEADER):
            raise ValueError(
                f"{context}: line {row_idx} expected {len(EXPECTED_CSV_HEADER)} columns, got {len(row)}"
            )
        year = _parse_strict_int(row[0], "year", f"{context}:line {row_idx}")
        if year in seen_set:
            raise ValueError(f"{context}: duplicate year {year} at line {row_idx}")
        if years_seen and year <= years_seen[-1]:
            raise ValueError(
                f"{context}: years not strictly ascending at line {row_idx} ({years_seen[-1]} -> {year})"
            )
        seen_set.add(year)
        years_seen.append(year)

        truth.append(_parse_finite_float(row[1], "truth", f"{context}:line {row_idx}"))
        stage_preds["pre"].append(_parse_finite_float(row[2], "pre", f"{context}:line {row_idx}"))
        stage_preds["post"].append(_parse_finite_float(row[3], "post", f"{context}:line {row_idx}"))
        stage_preds["scratch"].append(
            _parse_finite_float(row[4], "scratch", f"{context}:line {row_idx}")
        )

    if tuple(years_seen) != YEARS:
        raise ValueError(
            f"{context}: expected years {FIRST_YEAR}..{LAST_YEAR}, got {years_seen[0]}..{years_seen[-1]}"
        )

    return truth, stage_preds


def load_factorial_runs(runs_root: Path) -> Dict[str, Any]:
    """Validate and load all 18 canonical factorial runs."""
    if not runs_root.is_dir():
        raise ValueError(f"Runs root directory does not exist: {runs_root}")

    ref_truth: Optional[List[float]] = None
    ref_code_sha: Optional[Dict[str, str]] = None
    params_by_method: Dict[str, int] = {}
    runs_meta: List[Dict[str, Any]] = []
    # predictions[(spatial, temporal)][stage][seed] -> List[float]
    predictions: Dict[Tuple[str, str], Dict[str, Dict[int, List[float]]]] = {}

    for tid, spatial, temporal, seed in canonical_run_specs():
        run_dir = runs_root / f"{spatial}-{temporal}-{seed}"
        if not run_dir.is_dir():
            raise ValueError(f"Missing required run directory: {run_dir}")

        info = _validate_run_json(run_dir, tid, spatial, temporal, seed)
        truth, stage_preds = _load_predictions_csv(run_dir)

        method = f"{spatial}_{temporal}"
        parameters = int(info["parameters"])
        if method not in params_by_method:
            params_by_method[method] = parameters
        elif params_by_method[method] != parameters:
            raise ValueError(
                f"Parameter count mismatch for {method}: "
                f"expected {params_by_method[method]}, got {parameters} in {run_dir}"
            )

        code_sha = {k: str(info["code_sha256"][k]) for k in EXPECTED_CODE_HASH_KEYS}
        if ref_code_sha is None:
            ref_code_sha = code_sha
        elif code_sha != ref_code_sha:
            raise ValueError(f"Inconsistent code_sha256 across runs at {run_dir}")

        if ref_truth is None:
            ref_truth = truth
        else:
            for yr, t_val, r_val in zip(YEARS, truth, ref_truth):
                if abs(t_val - r_val) > TRUTH_ABS_TOL:
                    raise ValueError(
                        f"Truth mismatch in {run_dir} at year {yr}: "
                        f"{t_val} vs {r_val} (tol={TRUTH_ABS_TOL})"
                    )

        key = (spatial, temporal)
        if key not in predictions:
            predictions[key] = {stage: {} for stage in STAGES}
        for stage in STAGES:
            predictions[key][stage][seed] = stage_preds[stage]

        elapsed_dict = {k: float(info["elapsed_seconds"][k]) for k in ELAPSED_KEYS}
        versions_dict = {k: info["versions"][k] for k in EXPECTED_VERSION_KEYS}

        runs_meta.append(
            {
                "task_id": tid,
                "spatial": spatial,
                "temporal": temporal,
                "method": method,
                "seed": seed,
                "parameters": parameters,
                "elapsed_seconds": elapsed_dict,
                "final_train_mse": {
                    stage: float(info["train_mse"][stage][-1]) for stage in STAGES
                },
                "weights_saved_before_eval": True,
                "versions": versions_dict,
            }
        )

    assert ref_truth is not None and ref_code_sha is not None
    return {
        "truth": ref_truth,
        "predictions": predictions,
        "parameters_by_method": params_by_method,
        "train_code_sha256": ref_code_sha,
        "runs_meta": runs_meta,
    }


def load_midterm_baseline(midterm_dir: Path, ref_truth: Sequence[float]) -> Dict[str, List[float]]:
    """Validate and load the 12-member read-only midterm CNN DJF baseline."""
    djf_dir = midterm_dir / EXPECTED_SEASON
    if not djf_dir.is_dir():
        raise ValueError(f"Midterm DJF directory does not exist: {djf_dir}")

    files = sorted(djf_dir.glob("C*H*_seed*.json"))
    if len(files) != EXPECTED_MIDTERM_MEMBERS:
        raise ValueError(
            f"Expected {EXPECTED_MIDTERM_MEMBERS} midterm files in {djf_dir}, found {len(files)}"
        )

    seen_keys = set()
    members_by_stage: Dict[str, List[List[float]]] = {"pre": [], "post": []}
    expected_years = list(YEARS)

    for path in files:
        context = str(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"{context}: failed to parse JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"{context}: top-level JSON must be an object")

        c_val = data.get("c")
        h_val = data.get("h")
        s_val = data.get("seed")
        if not (_is_exact_int(c_val) and _is_exact_int(h_val) and _is_exact_int(s_val)):
            raise ValueError(f"{context}: c, h, seed must be exact integers")
        member_key = (c_val, h_val, s_val)
        if member_key not in EXPECTED_MIDTERM_KEYS:
            raise ValueError(
                f"{context}: midterm (c, h, seed) key {member_key} is outside expected grid "
                f"C={EXPECTED_MIDTERM_C}, H={EXPECTED_MIDTERM_H}, seed={EXPECTED_MIDTERM_SEEDS}"
            )
        expected_filename = f"C{c_val}H{h_val}_seed{s_val}.json"
        if path.name != expected_filename:
            raise ValueError(
                f"{context}: filename {path.name!r} does not match content key {member_key} "
                f"(expected {expected_filename!r})"
            )
        if member_key in seen_keys:
            raise ValueError(f"{context}: duplicate midterm (c, h, seed) key {member_key}")
        seen_keys.add(member_key)

        if data.get("season") != EXPECTED_SEASON:
            raise ValueError(
                f"{context}: expected season={EXPECTED_SEASON!r}, got {data.get('season')!r}"
            )
        if not _is_exact_int(data.get("lead")) or data["lead"] != EXPECTED_LEAD:
            raise ValueError(
                f"{context}: expected lead={EXPECTED_LEAD}, got {data.get('lead')!r}"
            )

        years = data.get("years")
        if (
            not isinstance(years, list)
            or len(years) != N_YEARS
            or not all(_is_exact_int(yr) for yr in years)
            or years != expected_years
        ):
            raise ValueError(f"{context}: expected years {FIRST_YEAR}..{LAST_YEAR}")

        for key in ("truth", "CMIP5", "SODA"):
            series = data.get(key)
            if (
                not isinstance(series, list)
                or len(series) != N_YEARS
                or not all(_is_finite_number(v) for v in series)
            ):
                raise ValueError(
                    f"{context}: field {key!r} must be a list of {N_YEARS} finite numbers"
                )

        m_truth = [float(v) for v in data["truth"]]
        for yr, t_val, r_val in zip(YEARS, m_truth, ref_truth):
            if abs(t_val - r_val) > TRUTH_ABS_TOL:
                raise ValueError(
                    f"{context}: truth mismatch at year {yr}: {t_val} vs {r_val} (tol={TRUTH_ABS_TOL})"
                )

        for stage, raw_key in MIDTERM_STAGE_KEYS:
            members_by_stage[stage].append([float(v) for v in data[raw_key]])

    if seen_keys != EXPECTED_MIDTERM_KEYS:
        missing = sorted(EXPECTED_MIDTERM_KEYS - seen_keys)
        raise ValueError(f"Incomplete midterm ensemble grid in {djf_dir}; missing {missing}")

    return {
        stage: compute_ensemble(member_list)
        for stage, member_list in members_by_stage.items()
    }


def validate_out_dir(out_dir: Path) -> None:
    """Ensure output directory is either nonexistent or an empty directory."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty (refusing to overwrite): {out_dir}")


def _validate_blocks(blocks: Sequence[int]) -> Tuple[int, ...]:
    if not blocks:
        raise ValueError("blocks must contain at least one block length")
    seen = set()
    validated: List[int] = []
    for block in blocks:
        if not _is_exact_int(block) or not (1 <= block <= N_YEARS):
            raise ValueError(f"Block size must be an integer in [1, {N_YEARS}], got {block!r}")
        if block in seen:
            raise ValueError(f"Duplicate block size: {block}")
        seen.add(block)
        validated.append(block)
    return tuple(validated)


def _format_csv_cell(value: Any) -> Any:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Refusing to write non-finite float to CSV: {value!r}")
        return f"{value:.9f}"
    return value


def _write_csv_exclusive(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([_format_csv_cell(v) for v in row])


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False, allow_nan=False)
        fh.write("\n")


def _self_sha256() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def score_djf(
    runs_root: Path,
    midterm_dir: Path,
    out_dir: Path,
    blocks: Sequence[int] = DEFAULT_BLOCKS,
    draws: int = DEFAULT_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Run full DJF validation, scoring, paired bootstrap, and exclusive summary export."""
    runs_root = Path(runs_root)
    midterm_dir = Path(midterm_dir)
    out_dir = Path(out_dir)

    validated_blocks = _validate_blocks(blocks)
    if not _is_exact_int(draws) or draws < 1:
        raise ValueError(f"draws must be an integer >= 1, got {draws!r}")
    if not _is_exact_int(bootstrap_seed):
        raise ValueError(f"bootstrap_seed must be an integer, got {bootstrap_seed!r}")
    active_backend = resolve_compute_backend(backend)

    # Fail fast before expensive work if target output directory is occupied.
    validate_out_dir(out_dir)

    factorial_data = load_factorial_runs(runs_root)
    truth: List[float] = factorial_data["truth"]
    predictions = factorial_data["predictions"]
    midterm_ensembles = load_midterm_baseline(midterm_dir, truth)

    # Verify non-zero variance of truth once up front before scoring.
    mean_truth = sum(truth) / float(N_YEARS)
    if sum((y - mean_truth) ** 2 for y in truth) <= 0.0:
        raise ValueError("Zero-variance observations across 1984..2017")

    idx_1997 = YEARS.index(1997)
    idx_2015 = YEARS.index(2015)

    ocean_rows: List[List[Any]] = []
    ensemble_rows: List[List[Any]] = []
    seed_rows: List[List[Any]] = []
    event_entries: List[Tuple[str, str, str, str, str, List[float]]] = []
    ensemble_series: Dict[str, List[float]] = {}

    def _record_series(
        spatial: str,
        temporal: str,
        method: str,
        stage: str,
        member: str,
        series: List[float],
        seed_int: Optional[int] = None,
    ) -> None:
        m = compute_metrics(series, truth)
        err_1997 = series[idx_1997] - truth[idx_1997]
        err_2015 = series[idx_2015] - truth[idx_2015]
        ocean_row = [
            spatial,
            temporal,
            method,
            stage,
            member,
            N_YEARS,
            FIRST_YEAR,
            LAST_YEAR,
            m["r"],
            m["rmse_C"],
            m["mae_C"],
            m["bias_C"],
            m["sd_ratio"],
            err_1997,
            err_2015,
        ]
        ocean_rows.append(ocean_row)
        if member == "ensemble":
            ensemble_rows.append(ocean_row)
        if seed_int is not None:
            seed_rows.append(
                [
                    spatial,
                    temporal,
                    method,
                    stage,
                    seed_int,
                    N_YEARS,
                    FIRST_YEAR,
                    LAST_YEAR,
                    m["r"],
                    m["rmse_C"],
                    m["mae_C"],
                    m["bias_C"],
                    m["sd_ratio"],
                    err_1997,
                    err_2015,
                ]
            )
        event_entries.append((spatial, temporal, method, stage, member, series))

    for spatial in SPATIALS:
        for temporal in TEMPORALS:
            method = f"{spatial}_{temporal}"
            for stage in STAGES:
                per_seed_map = predictions[(spatial, temporal)][stage]
                ens = compute_ensemble([per_seed_map[s] for s in SEEDS])
                ensemble_series[f"{method}_{stage}"] = ens
                _record_series(spatial, temporal, method, stage, "ensemble", ens)
                for seed in SEEDS:
                    _record_series(
                        spatial,
                        temporal,
                        method,
                        stage,
                        f"seed_{seed}",
                        per_seed_map[seed],
                        seed_int=seed,
                    )

    for stage, _raw_key in MIDTERM_STAGE_KEYS:
        ens = midterm_ensembles[stage]
        ensemble_series[f"midterm_cnn_{stage}"] = ens
        _record_series("midterm_cnn", "none", "midterm_cnn", stage, "ensemble", ens)

    # Strong events table (148 rows: 2 winters x 74 series)
    strong_event_rows: List[List[Any]] = []
    for event_year, winter_label in STRONG_EVENTS:
        ev_idx = YEARS.index(event_year)
        obs = truth[ev_idx]
        for spatial, temporal, method, stage, member, series in event_entries:
            pred_val = series[ev_idx]
            strong_event_rows.append(
                [
                    event_year,
                    winter_label,
                    spatial,
                    temporal,
                    method,
                    stage,
                    member,
                    obs,
                    pred_val,
                    pred_val - obs,
                ]
            )

    # Pre-generate one shared circular block index matrix per block length so
    # every comparison for a given block_years uses identical resampled years.
    block_indices_map: Dict[int, List[List[int]]] = {}
    block_indices_arr_map: Dict[int, Any] = {}
    for block in validated_blocks:
        idx_list = generate_circular_block_indices(N_YEARS, block, draws, bootstrap_seed)
        block_indices_map[block] = idx_list
        if active_backend == "numpy":
            block_indices_arr_map[block] = np.asarray(idx_list, dtype=np.intp)

    paired_rows: List[List[Any]] = []
    for group, a_name, b_name in paired_comparison_specs():
        a_series = ensemble_series[a_name]
        b_series = ensemble_series[b_name]
        for block in validated_blocks:
            res = paired_circular_bootstrap(
                a_series,
                b_series,
                truth,
                block=block,
                draws=draws,
                bootstrap_seed=bootstrap_seed,
                indices=block_indices_map[block],
                indices_arr=block_indices_arr_map.get(block),
                backend=active_backend,
            )
            paired_rows.append(
                [
                    group,
                    a_name,
                    b_name,
                    res["block_years"],
                    res["draws"],
                    res["n_years"],
                    res["delta_r"],
                    res["r_ci_low"],
                    res["r_ci_high"],
                    res["r_crosses_zero"],
                    res["delta_rmse_C"],
                    res["rmse_ci_low"],
                    res["rmse_ci_high"],
                    res["rmse_crosses_zero"],
                    res["delta_mae_C"],
                    res["mae_ci_low"],
                    res["mae_ci_high"],
                    res["mae_crosses_zero"],
                ]
            )

    # Build run_config.json (publishable audit summary only; no per-year data or file paths)
    runs_meta = factorial_data["runs_meta"]
    elapsed_all = [r["elapsed_seconds"]["total"] for r in runs_meta]
    elapsed_by_method: Dict[str, Dict[str, float]] = {}
    for spatial in SPATIALS:
        for temporal in TEMPORALS:
            method = f"{spatial}_{temporal}"
            m_times = [r["elapsed_seconds"]["total"] for r in runs_meta if r["method"] == method]
            elapsed_by_method[method] = {
                "total": sum(m_times),
                "mean": sum(m_times) / float(len(m_times)),
                "min": min(m_times),
                "max": max(m_times),
            }

    all_train_versions = [
        {k: r["versions"][k] for k in EXPECTED_VERSION_KEYS}
        for r in runs_meta
    ]
    if all(v == all_train_versions[0] for v in all_train_versions):
        train_versions_summary: Any = dict(all_train_versions[0])
    else:
        train_versions_summary = {
            f"{r['spatial']}-{r['temporal']}-{r['seed']}": {
                k: r["versions"][k] for k in EXPECTED_VERSION_KEYS
            }
            for r in runs_meta
        }

    run_config: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "season": EXPECTED_SEASON,
        "target_column": EXPECTED_TARGET_COLUMN,
        "input_slice": list(EXPECTED_INPUT_SLICE),
        "months": EXPECTED_MONTHS,
        "lead": EXPECTED_LEAD,
        "n_years": N_YEARS,
        "first_year": FIRST_YEAR,
        "last_year": LAST_YEAR,
        "n_runs": len(runs_meta),
        "midterm_members": EXPECTED_MIDTERM_MEMBERS,
        "blocks": list(validated_blocks),
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "rng_backend": "stdlib.random.Random",
        "compute_backend": active_backend,
        "truth_alignment_abs_tol": TRUTH_ABS_TOL,
        "hyperparameters": {
            **EXPECTED_INT_HYPERPARAMS,
            **EXPECTED_FLOAT_HYPERPARAMS,
        },
        "n_train": dict(EXPECTED_N_TRAIN),
        "parameters_by_method": dict(factorial_data["parameters_by_method"]),
        "elapsed_seconds_summary": {
            "total": sum(elapsed_all),
            "mean": sum(elapsed_all) / float(len(elapsed_all)),
            "min": min(elapsed_all),
            "max": max(elapsed_all),
            "by_method": elapsed_by_method,
        },
        "runs": [
            {
                "task_id": r["task_id"],
                "spatial": r["spatial"],
                "temporal": r["temporal"],
                "method": r["method"],
                "seed": r["seed"],
                "parameters": r["parameters"],
                "elapsed_seconds": {k: float(r["elapsed_seconds"][k]) for k in ELAPSED_KEYS},
                "final_train_mse": r["final_train_mse"],
                "weights_saved_before_eval": r["weights_saved_before_eval"],
            }
            for r in runs_meta
        ],
        "code_sha256": {
            k: factorial_data["train_code_sha256"][k] for k in EXPECTED_CODE_HASH_KEYS
        },
        "score_code_sha256": {"score_djf.py": _self_sha256()},
        "train_versions": train_versions_summary,
        "score_versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__) if np is not None else None,
        },
        "outputs": list(OUTPUT_FILENAMES),
    }

    # Re-verify directory is empty/new right before writing, then create all outputs exclusively.
    validate_out_dir(out_dir)
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=False)

    _write_csv_exclusive(out_dir / "ocean_stage_methods.csv", OCEAN_STAGE_HEADER, ocean_rows)
    _write_csv_exclusive(out_dir / "ensemble_metrics.csv", OCEAN_STAGE_HEADER, ensemble_rows)
    _write_csv_exclusive(out_dir / "seed_metrics.csv", SEED_METRICS_HEADER, seed_rows)
    _write_csv_exclusive(out_dir / "paired_comparisons.csv", PAIRED_COMPARISONS_HEADER, paired_rows)
    _write_csv_exclusive(out_dir / "strong_events.csv", STRONG_EVENTS_HEADER, strong_event_rows)
    _write_json_exclusive(out_dir / "run_config.json", run_config)

    return {
        "out_dir": str(out_dir),
        "compute_backend": active_backend,
        "counts": {
            "ocean_stage_methods": len(ocean_rows),
            "ensemble_metrics": len(ensemble_rows),
            "seed_metrics": len(seed_rows),
            "paired_comparisons": len(paired_rows),
            "strong_events": len(strong_event_rows),
        },
        "run_config": run_config,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the 18-run DJF Niño3.4 factorial matrix against the read-only "
            "midterm CNN winter baseline and write publishable summary tables."
        )
    )
    parser.add_argument("--runs-root", required=True, type=Path, help="Directory containing the 18 factorial runs.")
    parser.add_argument(
        "--midterm-dir",
        default=ROOT / "results" / "lead07_ensemble",
        type=Path,
        help="Read-only midterm CNN ensemble directory containing DJF/C*H*_seed*.json.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New or empty output directory for publishable summary tables.",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        type=int,
        default=list(DEFAULT_BLOCKS),
        help="Circular block lengths in years for paired bootstrap (default: 3 2 5).",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=DEFAULT_DRAWS,
        help="Number of bootstrap resamples per block length (default: 10000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Seed for deterministic circular block bootstrap (default: 20261224).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = score_djf(
        runs_root=args.runs_root,
        midterm_dir=args.midterm_dir,
        out_dir=args.out,
        blocks=args.blocks,
        draws=args.draws,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(
        f"SCORE_DJF_COMPLETE out={summary['out_dir']} "
        f"backend={summary['compute_backend']} "
        f"rows={summary['counts']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
