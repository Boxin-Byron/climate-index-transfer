"""Score the 162 seasonal-residual Nino3.4 adapter runs against pooled baselines.

Protocol: docs/seasonal-residual.md.
Residual batch: 162 tasks (Y2000-S42-A101..Y2017-S44-A103), 5 variants x 3 steps + raw.
Pooled batch: 162 tasks (25 variants x 3 steps + raw); only the 5 target variants at step 60
are extracted for difference-in-differences interaction contrasts.
Reference baseline: 36 explicit L07-M##-S## ocean reference directories.

CLI:
    python -B scripts/score_seasonal_residual.py --runs-root runs/residual-v1 \\
        --pooled-runs runs/mm-v1 --reference runs/lead-v1 --out runs/residual-scores-v1

Python 3.9 compatible; depends only on numpy and the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import multimodal_score as ms  # noqa: E402

SCRIPT_VERSION = "score_seasonal_residual_v1"

RESIDUAL_SCHEMA_VERSION = "seasonal-residual-run-v1"
RESIDUAL_ADAPTERS_SCHEMA = "seasonal-residual-adapters-v1"
POOLED_CODE_KEYS = frozenset(ms.CODE_FILES.keys())
RESIDUAL_CODE_KEYS = POOLED_CODE_KEYS | frozenset(("seasonal_residual.py", "score_grid.py"))
BACKBONE_FROZEN_STAGES = frozenset(("loaded", "pre_save", "post_save", "post_replay"))
_ZERO_INIT_KEYS = frozenset(("max_z_abs_diff", "max_delta_abs_diff", "max_pred_abs_diff"))
_STEP_KEYS = frozenset(str(s) for s in ms.STEPS)

RESIDUAL_VARIANTS: Tuple[str, ...] = ("ocean", "joint", "both", "shift", "both_shift")
_RESIDUAL_VARIANT_SET = frozenset(RESIDUAL_VARIANTS)
_POOLED_VARIANT_SET = frozenset(ms.VARIANTS)
_STEP_SET = frozenset(ms.STEPS)

EXPECTED_RESIDUAL_PRED_ROWS = 12 * (1 + len(RESIDUAL_VARIANTS) * len(ms.STEPS))  # 192
TRAINABLE_PARAMS: Dict[str, int] = {
    "ocean": 292,
    "joint": 520,
    "both": 746,
    "shift": 520,
    "both_shift": 746,
    "raw": 0,
}

BLOCK_YEARS = 3

PAIRED_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("joint", "ocean"),
    ("both", "joint"),
    ("both", "ocean"),
    ("ocean", "raw"),
    ("joint", "raw"),
    ("both", "raw"),
    ("joint", "shift"),
    ("both", "both_shift"),
)
INTERACTION_PAIRS: Tuple[Tuple[str, str], ...] = PAIRED_PAIRS[:3]
_INTERACTION_MODELS: Tuple[str, ...] = ("ocean", "joint", "both")

METRICS_HEADER = ms.METRICS_HEADER
PAIRED_HEADER = [
    "a",
    "b",
    "season",
    "block_years",
    "delta_rmse",
    "rmse_low",
    "rmse_high",
    "delta_r",
    "r_low",
    "r_high",
]
INTERACTION_HEADER = [
    "a",
    "b",
    "season",
    "block_years",
    "residual_delta_rmse",
    "pooled_delta_rmse",
    "delta_rmse",
    "rmse_low",
    "rmse_high",
]


# --------------------------------------------------------- run validation ---


def _validate_param_counts(pcounts: Any) -> Dict[str, Dict[str, int]]:
    if not isinstance(pcounts, dict) or set(pcounts.keys()) != _RESIDUAL_VARIANT_SET:
        raise ValueError("param_counts must have exact keys for the 5 residual variants")
    out: Dict[str, Dict[str, int]] = {}
    for var, entry in pcounts.items():
        if not isinstance(entry, dict) or set(entry.keys()) != {"total", "trainable"}:
            raise ValueError(f"param_counts[{var!r}] must have exact keys total and trainable")
        tot, trn = entry["total"], entry["trainable"]
        if not (ms._is_int(tot) and ms._is_int(trn)):
            raise ValueError(f"param_counts[{var!r}] values must be exact integers")
        want = TRAINABLE_PARAMS[var]
        if trn != want or tot < trn:
            raise ValueError(
                f"param_counts[{var!r}] invalid: total={tot}, trainable={trn} (expected {want})"
            )
        out[var] = {"total": int(tot), "trainable": int(trn)}
    return out


def _validate_residual_extras(
    info: Mapping[str, Any],
    ocean_seed: int,
    adapter_seed: int,
) -> Dict[str, Any]:
    """Validate required seasonal-residual-run-v1 manifest sections."""
    pcounts = _validate_param_counts(info.get("param_counts"))

    opt = info.get("optimizer")
    if not isinstance(opt, dict):
        raise ValueError("optimizer must be a dict")
    if opt.get("name") != "AdamW":
        raise ValueError(f"optimizer.name must be 'AdamW', got {opt.get('name')!r}")
    if not ms._close(opt.get("lr"), ms.OPT_LR):
        raise ValueError(f"optimizer.lr must be {ms.OPT_LR}, got {opt.get('lr')!r}")
    if not ms._close(opt.get("weight_decay"), ms.OPT_WEIGHT_DECAY):
        raise ValueError(
            f"optimizer.weight_decay must be {ms.OPT_WEIGHT_DECAY}, got {opt.get('weight_decay')!r}"
        )
    if not ms._close(opt.get("grad_clip_norm"), ms.OPT_GRAD_CLIP):
        raise ValueError(
            f"optimizer.grad_clip_norm must be {ms.OPT_GRAD_CLIP}, got {opt.get('grad_clip_norm')!r}"
        )
    if opt.get("full_batch_equivalent") is not True:
        raise ValueError("optimizer.full_batch_equivalent must be true")
    mbs = opt.get("micro_batch_size")
    if not ms._is_int(mbs) or mbs < 0:
        raise ValueError(f"optimizer.micro_batch_size must be int >= 0, got {mbs!r}")

    seeds = info.get("seeds")
    if not isinstance(seeds, dict):
        raise ValueError("seeds must be a dict")
    if not ms._is_int(seeds.get("ocean_seed")) or seeds["ocean_seed"] != ocean_seed:
        raise ValueError("seeds.ocean_seed mismatch")
    if not ms._is_int(seeds.get("adapter_seed")) or seeds["adapter_seed"] != adapter_seed:
        raise ValueError("seeds.adapter_seed mismatch")
    if not ms._is_int(seeds.get("threads")) or seeds["threads"] < 1:
        raise ValueError("seeds.threads must be int >= 1")
    if seeds.get("deterministic_algorithms") is not True:
        raise ValueError("seeds.deterministic_algorithms must be true")

    losses = info.get("train_losses")
    if not isinstance(losses, dict) or set(losses.keys()) != _RESIDUAL_VARIANT_SET:
        raise ValueError("train_losses must have exact keys for the 5 residual variants")
    for var, lmap in losses.items():
        if not isinstance(lmap, dict) or set(lmap.keys()) != _STEP_KEYS:
            raise ValueError(f"train_losses[{var!r}] must have keys {sorted(_STEP_KEYS)}")
        for sk, lv in lmap.items():
            if not ms._is_num(lv) or float(lv) < 0.0:
                raise ValueError(f"invalid train_losses[{var!r}][{sk!r}]: {lv!r}")

    zchecks = info.get("zero_init_checks")
    if not isinstance(zchecks, dict) or set(zchecks.keys()) != _RESIDUAL_VARIANT_SET:
        raise ValueError("zero_init_checks must have exact keys for the 5 residual variants")
    max_z = max_d = max_p = 0.0
    for var, entry in zchecks.items():
        if not isinstance(entry, dict) or set(entry.keys()) != _ZERO_INIT_KEYS:
            raise ValueError(
                f"zero_init_checks[{var!r}] must have exact keys {sorted(_ZERO_INIT_KEYS)}"
            )
        zd, dd, pd = (
            entry["max_z_abs_diff"],
            entry["max_delta_abs_diff"],
            entry["max_pred_abs_diff"],
        )
        if not ms._is_num(zd) or float(zd) != 0.0:
            raise ValueError(f"zero_init_checks[{var!r}].max_z_abs_diff must be 0.0, got {zd!r}")
        if not ms._is_num(dd) or not (0.0 <= float(dd) <= ms.ZERO_INIT_PRED_TOL):
            raise ValueError(f"zero_init_checks[{var!r}].max_delta_abs_diff out of range: {dd!r}")
        if not ms._is_num(pd) or not (0.0 <= float(pd) <= ms.ZERO_INIT_PRED_TOL):
            raise ValueError(f"zero_init_checks[{var!r}].max_pred_abs_diff out of range: {pd!r}")
        max_z = max(max_z, float(zd))
        max_d = max(max_d, float(dd))
        max_p = max(max_p, float(pd))

    frozen = info.get("backbone_frozen_checks")
    if (
        not isinstance(frozen, dict)
        or set(frozen.keys()) != BACKBONE_FROZEN_STAGES
        or any(frozen[s] is not True for s in BACKBONE_FROZEN_STAGES)
    ):
        raise ValueError("backbone_frozen_checks must be all true for exact 4 stages")

    ref_tdiff = info.get("reference_truth_max_abs_diff")
    if not ms._is_num(ref_tdiff) or not (0.0 <= float(ref_tdiff) <= ms.TRUTH_TOL):
        raise ValueError(f"reference_truth_max_abs_diff out of range: {ref_tdiff!r}")

    ref_sha = info.get("reference_sha256")
    want_ref_keys = {ms.ref_name(m, ocean_seed) for m in range(1, 13)}
    if (
        not isinstance(ref_sha, dict)
        or set(ref_sha.keys()) != want_ref_keys
        or not all(ms._is_hex64(v) for v in ref_sha.values())
    ):
        raise ValueError(f"reference_sha256 must have exact 12 hex digests for S{ocean_seed}")

    return {
        "param_counts": pcounts,
        "optimizer": dict(opt),
        "reference_sha256": dict(ref_sha),
        "max_z": max_z,
        "max_d": max_d,
        "max_p": max_p,
        "ref_tdiff": float(ref_tdiff),
    }


def _validate_manifest(
    info: Mapping[str, Any],
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    tid: int,
    tname: str,
    is_residual: bool,
) -> Dict[str, Any]:
    """Strictly validate run.json fields for residual and pooled batches."""
    want_schema = RESIDUAL_SCHEMA_VERSION if is_residual else ms.MM_SCHEMA_VERSION
    want_adap_schema = RESIDUAL_ADAPTERS_SCHEMA if is_residual else ms.MM_ADAPTERS_SCHEMA
    want_code_keys = RESIDUAL_CODE_KEYS if is_residual else POOLED_CODE_KEYS
    want_variants = _RESIDUAL_VARIANT_SET if is_residual else _POOLED_VARIANT_SET
    want_rows = EXPECTED_RESIDUAL_PRED_ROWS if is_residual else ms.EXPECTED_PRED_ROWS

    if info.get("schema_version") != want_schema:
        raise ValueError(
            f"schema_version must be {want_schema!r}, got {info.get('schema_version')!r}"
        )
    if info.get("adapters_schema") != want_adap_schema:
        raise ValueError(
            f"adapters_schema must be {want_adap_schema!r}, got {info.get('adapters_schema')!r}"
        )
    if info.get("status") != "completed":
        raise ValueError(f"status must be 'completed', got {info.get('status')!r}")
    if info.get("smoke") is not False:
        raise ValueError("smoke must be false")
    if "error" in info and info["error"] is not None:
        raise ValueError("error must be null if present")
    if "synthetic" in info and info["synthetic"] is not False:
        raise ValueError("synthetic must be false if present")

    required_ints = (
        ("task_id", tid),
        ("year", year),
        ("ocean_seed", ocean_seed),
        ("adapter_seed", adapter_seed),
        ("lead", ms.LEAD),
        ("primary_step", ms.PRIMARY_STEP),
        ("n_train", 12 * (year - 1985)),
        ("n_test", 12),
        ("train_end_year", year - 2),
        ("prediction_rows", want_rows),
    )
    for key, want in required_ints:
        val = info.get(key)
        if not ms._is_int(val) or val != want:
            raise ValueError(f"{key} must be {want}, got {val!r}")

    if info.get("task_name") != tname:
        raise ValueError(f"task_name must be {tname!r}, got {info.get('task_name')!r}")

    steps = info.get("steps")
    if (
        not isinstance(steps, list)
        or len(steps) != len(ms.STEPS)
        or not all(ms._is_int(x) for x in steps)
        or steps != list(ms.STEPS)
    ):
        raise ValueError(f"steps must be {list(ms.STEPS)}, got {steps!r}")

    variants = info.get("variants")
    if (
        not isinstance(variants, list)
        or len(variants) != len(want_variants)
        or not all(isinstance(v, str) for v in variants)
        or set(variants) != want_variants
    ):
        raise ValueError(
            f"variants must be a duplicate-free list of exact {len(want_variants)} names"
        )

    code_sha = info.get("code_sha256")
    if (
        not isinstance(code_sha, dict)
        or set(code_sha.keys()) != want_code_keys
        or not all(ms._is_hex64(v) for v in code_sha.values())
    ):
        raise ValueError(
            f"code_sha256 must have exact {len(want_code_keys)} 64-char lowercase hex digests"
        )

    for hkey in (
        "fields_sha256",
        "physical_fields_sha256",
        "post_sha256",
        "adapters_sha256",
        "predictions_sha256",
    ):
        if not ms._is_hex64(info.get(hkey)):
            raise ValueError(f"{hkey} must be 64-char lowercase hex")

    if is_residual:
        return _validate_residual_extras(info, ocean_seed, adapter_seed)
    return {}


def _read_residual_predictions(
    path: Path,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, Dict[str, np.ndarray]]]:
    """Read and strictly validate one 192-row residual predictions.csv (order-independent)."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != ms.PRED_HEADER:
        raise ValueError(f"predictions.csv header must be {','.join(ms.PRED_HEADER)}")
    body = rows[1:]
    if len(body) != EXPECTED_RESIDUAL_PRED_ROWS:
        raise ValueError(
            f"predictions.csv needs exactly {EXPECTED_RESIDUAL_PRED_ROWS} data rows, "
            f"got {len(body)}"
        )

    seen: Set[Tuple[int, str, int]] = set()
    truth_min = np.full(12, np.inf, dtype=np.float64)
    truth_max = np.full(12, -np.inf, dtype=np.float64)
    truth_sum = np.zeros(12, dtype=np.float64)
    raw_vals = np.full(12, np.nan, dtype=np.float64)
    var_preds: Dict[int, Dict[str, np.ndarray]] = {
        s: {v: np.full(12, np.nan, dtype=np.float64) for v in RESIDUAL_VARIANTS} for s in ms.STEPS
    }

    for row in body:
        if len(row) != len(ms.PRED_HEADER):
            raise ValueError("predictions.csv row has wrong column count")
        r_year = ms._parse_int(row[0], "year")
        r_month = ms._parse_int(row[1], "month")
        r_oseed = ms._parse_int(row[2], "ocean_seed")
        r_aseed = ms._parse_int(row[3], "adapter_seed")
        r_var = row[4]
        r_step = ms._parse_int(row[5], "step")
        r_truth = ms._parse_float(row[6], "truth")
        r_pred = ms._parse_float(row[7], "pred")

        if (r_year, r_oseed, r_aseed) != (year, ocean_seed, adapter_seed):
            raise ValueError("predictions.csv row metadata mismatch")
        if not 1 <= r_month <= 12:
            raise ValueError(f"month out of range 1..12: {r_month}")
        if r_var == "raw":
            if r_step != 0:
                raise ValueError(f"variant 'raw' requires step 0, got {r_step}")
        elif r_var in _RESIDUAL_VARIANT_SET:
            if r_step not in _STEP_SET:
                raise ValueError(f"variant {r_var!r} has invalid step {r_step}")
        else:
            raise ValueError(f"unknown residual variant {r_var!r}")

        key = (r_month, r_var, r_step)
        if key in seen:
            raise ValueError(f"duplicate prediction key: {key}")
        seen.add(key)

        m_idx = r_month - 1
        truth_min[m_idx] = min(truth_min[m_idx], r_truth)
        truth_max[m_idx] = max(truth_max[m_idx], r_truth)
        truth_sum[m_idx] += r_truth
        if r_var == "raw":
            raw_vals[m_idx] = r_pred
        else:
            var_preds[r_step][r_var][m_idx] = r_pred

    if len(seen) != EXPECTED_RESIDUAL_PRED_ROWS:
        raise ValueError(f"expected {EXPECTED_RESIDUAL_PRED_ROWS} unique keys, got {len(seen)}")

    span = float((truth_max - truth_min).max())
    if not (span <= ms.TRUTH_TOL):
        raise ValueError(f"truth varies within task by {span:.3g} (> {ms.TRUTH_TOL})")
    truth_mean = truth_sum / float(1 + len(RESIDUAL_VARIANTS) * len(ms.STEPS))
    return truth_mean, truth_min, truth_max, raw_vals, var_preds


def _load_batch(
    runs_root: Path,
    is_residual: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Dict[str, np.ndarray]], Dict[str, Any]]:
    """Validate and load all 162 tasks of either the residual or pooled batch."""
    label = "residual" if is_residual else "pooled"
    runs_root = Path(runs_root)
    tasks = ms.expected_tasks()
    ms.check_runs_listing(runs_root, tasks)

    n_y = ms.N_YEARS
    n_o, n_a = len(ms.OCEAN_SEEDS), len(ms.ADAPTER_SEEDS)
    keep_steps: Tuple[int, ...] = ms.STEPS if is_residual else (ms.PRIMARY_STEP,)

    truth_min = np.full((12, n_y), np.inf, dtype=np.float64)
    truth_max = np.full((12, n_y), -np.inf, dtype=np.float64)
    truth_sum = np.zeros((12, n_y), dtype=np.float64)
    raw_members = np.full((12, n_y, n_o, n_a), np.nan, dtype=np.float64)
    preds_by_step: Dict[int, Dict[str, np.ndarray]] = {
        st: {v: np.full((12, n_y, n_o, n_a), np.nan, dtype=np.float64) for v in RESIDUAL_VARIANTS}
        for st in keep_steps
    }

    first_code_sha: Optional[Dict[str, str]] = None
    first_fields_sha: Optional[str] = None
    first_phys_sha: Optional[str] = None
    first_pcounts: Optional[Dict[str, Dict[str, int]]] = None
    first_optimizer: Optional[Dict[str, Any]] = None
    post_sha_by_ocean: Dict[int, str] = {}
    ref_sha_by_ocean: Dict[int, Dict[str, str]] = {}
    max_z = max_d = max_p = max_ref_tdiff = 0.0
    fp_items: List[Tuple[str, str, str, str]] = []

    for year, oseed, aseed, tid, tname in tasks:
        tdir = runs_root / tname
        try:
            ms._check_task_contents(tdir, tname)
            run_path = tdir / "run.json"
            pred_path = tdir / "predictions.csv"
            adap_path = tdir / "adapters.pt"

            info = ms._load_json_strict(run_path)
            extras = _validate_manifest(info, year, oseed, aseed, tid, tname, is_residual)

            actual_adap_sha = ms._sha256_file(adap_path)
            if actual_adap_sha != info["adapters_sha256"]:
                raise ValueError("adapters.pt SHA-256 mismatch")
            actual_pred_sha = ms._sha256_file(pred_path)
            if actual_pred_sha != info["predictions_sha256"]:
                raise ValueError("predictions.csv SHA-256 mismatch")
            actual_run_sha = ms._sha256_file(run_path)

            if first_code_sha is None:
                first_code_sha = info["code_sha256"]
                first_fields_sha = info["fields_sha256"]
                first_phys_sha = info["physical_fields_sha256"]
                if is_residual:
                    first_pcounts = extras["param_counts"]
                    first_optimizer = extras["optimizer"]
            else:
                if info["code_sha256"] != first_code_sha:
                    raise ValueError("code_sha256 differs across tasks")
                if info["fields_sha256"] != first_fields_sha:
                    raise ValueError("fields_sha256 differs across tasks")
                if info["physical_fields_sha256"] != first_phys_sha:
                    raise ValueError("physical_fields_sha256 differs across tasks")
                if is_residual:
                    if extras["param_counts"] != first_pcounts:
                        raise ValueError("param_counts differs across tasks")
                    if extras["optimizer"] != first_optimizer:
                        raise ValueError("optimizer differs across tasks")

            prev_post = post_sha_by_ocean.get(oseed)
            if prev_post is None:
                post_sha_by_ocean[oseed] = info["post_sha256"]
            elif info["post_sha256"] != prev_post:
                raise ValueError(f"post_sha256 differs across tasks for ocean_seed={oseed}")

            if is_residual:
                prev_ref = ref_sha_by_ocean.get(oseed)
                if prev_ref is None:
                    ref_sha_by_ocean[oseed] = extras["reference_sha256"]
                elif extras["reference_sha256"] != prev_ref:
                    raise ValueError(
                        f"reference_sha256 differs across tasks for ocean_seed={oseed}"
                    )
                max_z = max(max_z, extras["max_z"])
                max_d = max(max_d, extras["max_d"])
                max_p = max(max_p, extras["max_p"])
                max_ref_tdiff = max(max_ref_tdiff, extras["ref_tdiff"])

            if is_residual:
                t_mean, t_min, t_max, raw_vals, var_preds = _read_residual_predictions(
                    pred_path, year, oseed, aseed
                )
            else:
                t_mean, t_min, t_max, raw_vals, var_preds = ms.read_task_predictions(
                    pred_path, year, oseed, aseed
                )
        except ValueError as exc:
            raise ValueError(f"{label} {tname}: {exc}") from exc

        y_idx = year - ms.FIRST_YEAR
        s_idx = ms.OCEAN_SEEDS.index(oseed)
        a_idx = ms.ADAPTER_SEEDS.index(aseed)
        truth_min[:, y_idx] = np.minimum(truth_min[:, y_idx], t_min)
        truth_max[:, y_idx] = np.maximum(truth_max[:, y_idx], t_max)
        truth_sum[:, y_idx] += t_mean
        raw_members[:, y_idx, s_idx, a_idx] = raw_vals
        for st in keep_steps:
            for v in RESIDUAL_VARIANTS:
                preds_by_step[st][v][:, y_idx, s_idx, a_idx] = var_preds[st][v]
        fp_items.append((tname, actual_run_sha, actual_pred_sha, actual_adap_sha))

    max_truth_dev = float((truth_max - truth_min).max())
    if not (max_truth_dev <= ms.TRUTH_TOL):
        raise ValueError(
            f"{label} truth differs across tasks by {max_truth_dev:.3g} (> {ms.TRUTH_TOL})"
        )
    truth = truth_sum / float(n_o * n_a)

    raw_span = raw_members.max(axis=3) - raw_members.min(axis=3)
    max_raw_diff = float(raw_span.max())
    if not (max_raw_diff <= ms.RAW_TOL):
        raise ValueError(
            f"{label} raw step 0 differs across adapter seeds by {max_raw_diff:.3g} (> {ms.RAW_TOL})"
        )

    fp = hashlib.sha256()
    for item in sorted(fp_items):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))

    assert (
        first_code_sha is not None and first_fields_sha is not None and first_phys_sha is not None
    )
    meta: Dict[str, Any] = {
        "schema_version": RESIDUAL_SCHEMA_VERSION if is_residual else ms.MM_SCHEMA_VERSION,
        "adapters_schema": RESIDUAL_ADAPTERS_SCHEMA if is_residual else ms.MM_ADAPTERS_SCHEMA,
        "code_sha256": first_code_sha,
        "fields_sha256": first_fields_sha,
        "physical_fields_sha256": first_phys_sha,
        "post_sha256_by_ocean_seed": {f"S{s}": post_sha_by_ocean[s] for s in ms.OCEAN_SEEDS},
        "input_fingerprint": fp.hexdigest(),
        "max_truth_dev": max_truth_dev,
        "max_raw_adapter_diff": max_raw_diff,
    }
    if is_residual:
        meta["param_counts"] = first_pcounts
        meta["optimizer"] = first_optimizer
        meta["reference_sha256_by_ocean_seed"] = {
            f"S{s}": ref_sha_by_ocean[s] for s in ms.OCEAN_SEEDS
        }
        meta["max_zero_init_z_diff"] = max_z
        meta["max_zero_init_delta_diff"] = max_d
        meta["max_zero_init_pred_diff"] = max_p
        meta["max_reported_reference_truth_diff"] = max_ref_tdiff
    return truth, raw_members, preds_by_step, meta


def _collect_reference_extras(ref_root: Path) -> Tuple[Dict[str, Dict[str, str]], np.ndarray]:
    """Read reference predictions.csv SHA-256s and truth slices for the 36 explicit L07 dirs."""
    ref_root = Path(ref_root)
    ref_pred_shas: Dict[str, Dict[str, str]] = {f"S{s}": {} for s in ms.OCEAN_SEEDS}
    ref_truth = np.full((12, ms.N_YEARS, len(ms.OCEAN_SEEDS)), np.nan, dtype=np.float64)
    for month in range(1, 13):
        for s_idx, seed in enumerate(ms.OCEAN_SEEDS):
            rname = ms.ref_name(month, seed)
            pred_path = ref_root / rname / "predictions.csv"
            ref_pred_shas[f"S{seed}"][rname] = ms._sha256_file(pred_path)
            ref_truth[month - 1, :, s_idx] = ms._read_reference_predictions(pred_path)[0]
    return ref_pred_shas, ref_truth


# --------------------------------------------------------- table builders ---


def _build_metrics_rows(
    truth: np.ndarray,
    raw_ens: np.ndarray,
    preds_by_step: Mapping[int, Mapping[str, np.ndarray]],
) -> List[List[Any]]:
    specs: List[Tuple[str, int, np.ndarray, int]] = []
    for var in RESIDUAL_VARIANTS:
        for step in ms.STEPS:
            specs.append((var, step, preds_by_step[step][var].mean(axis=(2, 3)), 9))
    specs.append(("raw", 0, raw_ens, 3))

    rows: List[List[Any]] = []
    for var, step, ens, members in specs:
        trainable = TRAINABLE_PARAMS[var]
        m = ms.metrics(ens, truth)
        for col in ("rmse", "mae", "bias", "sd_ratio"):
            if not np.isfinite(m[col]).all():
                raise ValueError(f"non-finite {col} for {var} step {step}")
        for k, season in enumerate(ms.SEASONS):
            rows.append(
                [
                    var,
                    step,
                    season,
                    ms.N_YEARS,
                    ms.N_YEARS,
                    members,
                    trainable,
                    float(m["rmse"][k]),
                    float(m["r"][k]),
                    float(m["mae"][k]),
                    float(m["bias"][k]),
                    float(m["sd_ratio"][k]),
                ]
            )
        rows.append(
            [
                var,
                step,
                "ALL",
                ms.N_YEARS,
                ms.N_YEARS * 12,
                members,
                trainable,
                float(m["rmse"].mean()),
                float(m["r"].mean()),
                float(m["mae"].mean()),
                float(m["bias"].mean()),
                float(m["sd_ratio"].mean()),
            ]
        )
    return rows


def _build_paired_and_interaction_rows(
    res_ens: Mapping[str, np.ndarray],
    res_truth: np.ndarray,
    pool_ens: Mapping[str, np.ndarray],
    pool_truth: np.ndarray,
    draws: int,
    seed: int,
    chunk: int,
) -> Tuple[List[List[Any]], List[List[Any]]]:
    idx = ms.block_indices(ms.N_YEARS, BLOCK_YEARS, draws, seed)
    pt_res = {k: ms.metrics(v, res_truth) for k, v in res_ens.items()}
    pt_pool = {k: ms.metrics(v, pool_truth) for k, v in pool_ens.items()}
    boot_res = {k: ms.boot_metrics(v, res_truth, idx, chunk) for k, v in res_ens.items()}
    boot_pool = {k: ms.boot_metrics(v, pool_truth, idx, chunk) for k, v in pool_ens.items()}

    season_labels = ms.SEASONS + ("ALL",)
    paired_rows: List[List[Any]] = []
    for a, b in PAIRED_PAIRS:
        ra, rma = boot_res[a]
        rb, rmb = boot_res[b]
        for k, season in enumerate(season_labels):
            if k < 12:
                d_rmse = float(pt_res[a]["rmse"][k] - pt_res[b]["rmse"][k])
                d_r_pt = float(pt_res[a]["r"][k] - pt_res[b]["r"][k])
                rmse_draws = rma[:, k] - rmb[:, k]
                r_draws = ra[:, k] - rb[:, k]
            else:
                d_rmse = float(pt_res[a]["rmse"].mean() - pt_res[b]["rmse"].mean())
                d_r_pt = float(pt_res[a]["r"].mean() - pt_res[b]["r"].mean())
                rmse_draws = (rma - rmb).mean(axis=1)
                r_draws = (ra - rb).mean(axis=1)
            ml, mh = ms._ci(rmse_draws)
            if not all(math.isfinite(x) for x in (d_rmse, ml, mh)):
                raise ValueError(f"non-finite paired RMSE stat for {a} vs {b} ({season})")
            dr, rl, rh = ms._r_interval(d_r_pt, r_draws)
            paired_rows.append([a, b, season, BLOCK_YEARS, d_rmse, ml, mh, dr, rl, rh])

    interaction_rows: List[List[Any]] = []
    for a, b in INTERACTION_PAIRS:
        rma_res, rmb_res = boot_res[a][1], boot_res[b][1]
        rma_pool, rmb_pool = boot_pool[a][1], boot_pool[b][1]
        for k, season in enumerate(season_labels):
            if k < 12:
                res_d = float(pt_res[a]["rmse"][k] - pt_res[b]["rmse"][k])
                pool_d = float(pt_pool[a]["rmse"][k] - pt_pool[b]["rmse"][k])
                inter_draws = (rma_res[:, k] - rmb_res[:, k]) - (rma_pool[:, k] - rmb_pool[:, k])
            else:
                res_d = float(pt_res[a]["rmse"].mean() - pt_res[b]["rmse"].mean())
                pool_d = float(pt_pool[a]["rmse"].mean() - pt_pool[b]["rmse"].mean())
                inter_draws = (rma_res - rmb_res).mean(axis=1) - (rma_pool - rmb_pool).mean(axis=1)
            inter = res_d - pool_d
            lo, hi = ms._ci(inter_draws)
            if not all(math.isfinite(x) for x in (res_d, pool_d, inter, lo, hi)):
                raise ValueError(f"non-finite interaction stat for {a} vs {b} ({season})")
            interaction_rows.append([a, b, season, BLOCK_YEARS, res_d, pool_d, inter, lo, hi])

    return paired_rows, interaction_rows


# -------------------------------------------------------- output & runner ---


def _validate_out_dir(
    out: Path,
    runs_root: Path,
    pooled_runs: Path,
    reference: Path,
    repo_root: Path,
) -> Path:
    resolved = ms._validate_out_dir(out, repo_root=repo_root)
    repo_resolved = Path(repo_root).resolve()
    data_dir = repo_resolved / "data"
    if resolved == data_dir or data_dir in resolved.parents:
        raise ValueError("output directory must not be inside data")
    for label, inp in (
        ("runs_root", runs_root),
        ("pooled_runs", pooled_runs),
        ("reference", reference),
    ):
        inp_res = Path(inp).resolve()
        if resolved == inp_res or inp_res in resolved.parents or resolved in inp_res.parents:
            raise ValueError(f"output directory overlaps {label}")
    return resolved


def run_scoring(
    runs_root: Path,
    pooled_runs: Path,
    reference: Path,
    out: Path,
    draws: int = ms.DEFAULT_DRAWS,
    seed: int = ms.BOOTSTRAP_SEED,
    chunk: int = ms.CHUNK_DRAWS,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate residual, pooled, and reference batches, score, and publish atomically."""
    if not ms._is_int(draws) or draws < 1:
        raise ValueError(f"draws must be an int >= 1, got {draws!r}")
    if not ms._is_int(seed) or not (0 <= seed < 2**32):
        raise ValueError(f"seed must be an int in [0, 2**32), got {seed!r}")
    if not ms._is_int(chunk) or chunk < 1:
        raise ValueError(f"chunk must be an int >= 1, got {chunk!r}")

    out_path = _validate_out_dir(
        Path(out), Path(runs_root), Path(pooled_runs), Path(reference), Path(repo_root)
    )
    partial = out_path.with_name(out_path.name + ".partial")

    res_truth, res_raw_members, res_preds, res_meta = _load_batch(Path(runs_root), is_residual=True)
    pool_truth, _, pool_preds, pool_meta = _load_batch(Path(pooled_runs), is_residual=False)
    ref_ocean, ref_fp, max_ref_truth_diff, ref_code_sha = ms._load_reference(
        Path(reference), res_truth
    )
    ref_pred_sha_by_ocean, ref_truth = _collect_reference_extras(Path(reference))
    if res_meta["reference_sha256_by_ocean_seed"] != ref_pred_sha_by_ocean:
        raise ValueError("reference_sha256 mismatch against reference predictions.csv files")

    if res_meta["fields_sha256"] != pool_meta["fields_sha256"]:
        raise ValueError("fields_sha256 mismatch between residual and pooled batches")
    if res_meta["physical_fields_sha256"] != pool_meta["physical_fields_sha256"]:
        raise ValueError("physical_fields_sha256 mismatch between residual and pooled batches")
    if res_meta["post_sha256_by_ocean_seed"] != pool_meta["post_sha256_by_ocean_seed"]:
        raise ValueError("post_sha256 mismatch between residual and pooled batches")

    max_truth_res_pool = float(np.abs(res_truth - pool_truth).max())
    if not (max_truth_res_pool <= ms.TRUTH_TOL):
        raise ValueError(
            f"truth mismatch between residual and pooled batches: "
            f"{max_truth_res_pool:.3g} (> {ms.TRUTH_TOL})"
        )
    max_truth_pool_ref = float(np.abs(ref_truth - pool_truth[:, :, None]).max())
    if not (max_truth_pool_ref <= ms.TRUTH_TOL):
        raise ValueError(
            f"truth mismatch between pooled batch and reference: "
            f"{max_truth_pool_ref:.3g} (> {ms.TRUTH_TOL})"
        )

    max_raw_vs_ref = float(np.abs(res_raw_members - ref_ocean[:, :, :, None]).max())
    if not (max_raw_vs_ref <= ms.RAW_TOL):
        raise ValueError(
            f"residual raw step 0 differs from reference post by "
            f"{max_raw_vs_ref:.3g} (> {ms.RAW_TOL})"
        )

    raw_ens = res_raw_members.mean(axis=3).mean(axis=2)
    res_ens = {v: res_preds[ms.PRIMARY_STEP][v].mean(axis=(2, 3)) for v in RESIDUAL_VARIANTS}
    res_ens["raw"] = raw_ens
    pool_ens = {v: pool_preds[ms.PRIMARY_STEP][v].mean(axis=(2, 3)) for v in _INTERACTION_MODELS}

    m_rows = _build_metrics_rows(res_truth, raw_ens, res_preds)
    p_rows, i_rows = _build_paired_and_interaction_rows(
        res_ens, res_truth, pool_ens, pool_truth, draws, seed, chunk
    )

    csv_files = {
        "metrics.csv": ms._csv_text(METRICS_HEADER, m_rows, "metrics.csv"),
        "paired.csv": ms._csv_text(PAIRED_HEADER, p_rows, "paired.csv"),
        "interaction.csv": ms._csv_text(INTERACTION_HEADER, i_rows, "interaction.csv"),
    }
    output_sha = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in csv_files.items()
    }

    audit: Dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "script_sha256": ms._sha256_file(Path(__file__).resolve()),
        "residual_schema_version": res_meta["schema_version"],
        "residual_adapters_schema": res_meta["adapters_schema"],
        "pooled_schema_version": pool_meta["schema_version"],
        "pooled_adapters_schema": pool_meta["adapters_schema"],
        "n_tasks": ms.NUM_TASKS,
        "n_pooled_tasks": ms.NUM_TASKS,
        "n_reference_tasks": 12 * len(ms.OCEAN_SEEDS),
        "n_years": ms.N_YEARS,
        "first_year": ms.FIRST_YEAR,
        "last_year": ms.LAST_YEAR,
        "ocean_seeds": list(ms.OCEAN_SEEDS),
        "adapter_seeds": list(ms.ADAPTER_SEEDS),
        "residual_variants": list(RESIDUAL_VARIANTS),
        "steps": list(ms.STEPS),
        "primary_step": ms.PRIMARY_STEP,
        "trainable_params": dict(TRAINABLE_PARAMS),
        "residual_optimizer": res_meta["optimizer"],
        "residual_param_counts": res_meta["param_counts"],
        "residual_code_sha256": res_meta["code_sha256"],
        "pooled_code_sha256": pool_meta["code_sha256"],
        "reference_code_sha256": ref_code_sha,
        "fields_sha256": res_meta["fields_sha256"],
        "physical_fields_sha256": res_meta["physical_fields_sha256"],
        "post_sha256_by_ocean_seed": res_meta["post_sha256_by_ocean_seed"],
        "residual_input_fingerprint": res_meta["input_fingerprint"],
        "pooled_input_fingerprint": pool_meta["input_fingerprint"],
        "reference_fingerprint": ref_fp,
        "output_sha256": output_sha,
        "rows": {
            "metrics.csv": len(m_rows),
            "paired.csv": len(p_rows),
            "interaction.csv": len(i_rows),
        },
        "checks": {
            "max_residual_truth_dev": res_meta["max_truth_dev"],
            "max_pooled_truth_dev": pool_meta["max_truth_dev"],
            "max_truth_residual_vs_pooled": max_truth_res_pool,
            "max_truth_dev_vs_reference": max_ref_truth_diff,
            "max_truth_pooled_vs_reference": max_truth_pool_ref,
            "max_reported_reference_truth_diff": res_meta["max_reported_reference_truth_diff"],
            "truth_tol": ms.TRUTH_TOL,
            "max_residual_raw_adapter_diff": res_meta["max_raw_adapter_diff"],
            "max_pooled_raw_adapter_diff": pool_meta["max_raw_adapter_diff"],
            "max_residual_raw_vs_reference": max_raw_vs_ref,
            "raw_tol": ms.RAW_TOL,
            "max_zero_init_z_diff": res_meta["max_zero_init_z_diff"],
            "max_zero_init_delta_diff": res_meta["max_zero_init_delta_diff"],
            "max_zero_init_pred_diff": res_meta["max_zero_init_pred_diff"],
            "zero_init_pred_tol": ms.ZERO_INIT_PRED_TOL,
            "reference_sha256_verified": True,
            "backbone_frozen_verified": True,
            "undefined_r_metrics": sum(1 for r in m_rows if math.isnan(r[8])),
            "undefined_r_paired": sum(1 for r in p_rows if math.isnan(r[7])),
        },
        "bootstrap": {
            "generator": "numpy.random.RandomState([seed, block_years])",
            "seed": seed,
            "draws": draws,
            "block_years": BLOCK_YEARS,
            "chunk_draws": chunk,
            "ci": "percentile 2.5 and 97.5 (linear)",
            "season_aggregation": "mean of 12 seasonal diffs before percentile",
            "paired_pairs": [list(p) for p in PAIRED_PAIRS],
            "interaction_pairs": [list(p) for p in INTERACTION_PAIRS],
        },
    }
    ms.check_json_clean(audit)
    audit_text = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"

    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        for name, text in csv_files.items():
            with (partial / name).open("x", encoding="utf-8", newline="") as fh:
                fh.write(text)
        with (partial / "audit.json").open("x", encoding="utf-8", newline="") as fh:
            fh.write(audit_text)
        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError("output directory appeared during scoring")
        os.rename(str(partial), str(out_path))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--pooled-runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = run_scoring(args.runs_root, args.pooled_runs, args.reference, args.out)
    print(f"wrote 4 files to {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
