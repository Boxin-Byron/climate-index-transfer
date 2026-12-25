"""Score the 162 multimodal + physical Nino3.4 adapter runs (25 variants + 2 baselines).

Protocols: docs/multimodal.md and docs/physical-sources.md.
Run records: scripts/multimodal_train.py (schema mm-run-v1).
Reference baseline: L07 monthly ocean runs (36 explicit dirs, no directory scan).

CLI:
    python -B scripts/multimodal_score.py --runs-root runs/mm-v1 \\
        --reference runs/lead-v1 --out runs/mm-scores-v1

Python 3.9 compatible; depends only on numpy and the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_VERSION = "multimodal_score_v1"

FIRST_YEAR = 2000
N_YEARS = 18
TEST_YEARS = tuple(range(FIRST_YEAR, FIRST_YEAR + N_YEARS))
LAST_YEAR = TEST_YEARS[-1]

REF_YEARS = tuple(range(1984, 2018))
REF_N_YEARS = len(REF_YEARS)
REF_SLICE_START = FIRST_YEAR - REF_YEARS[0]  # 16
REF_SLICE_END = REF_SLICE_START + N_YEARS  # 34

MM_SCHEMA_VERSION = "mm-run-v1"
MM_ADAPTERS_SCHEMA = "mm-adapters-v1"
REF_SCHEMA_VERSION = "grid_v1"
REF_SPATIAL = "fno"
REF_TEMPORAL = "transformer"
REF_MONTHS = 3
REF_LABEL_KIND = "3mv"
REF_POST_FILENAME = "post.pt"
REF_CODE_KEYS = frozenset((
    "factorial.py", "train_djf.py", "train_grid.py", "climate_indices.py",
))

OCEAN_SEEDS = (42, 43, 44)
ADAPTER_SEEDS = (101, 102, 103)
NUM_TASKS = len(TEST_YEARS) * len(OCEAN_SEEDS) * len(ADAPTER_SEEDS)  # 162

STEPS = (20, 60, 120)
PRIMARY_STEP = 60
LEAD = 7

SEASONS = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)

VARIANTS = (
    "ocean", "joint", "no_slp", "no_olr", "no_soi",
    "slp_only", "olr_only", "soi_only", "shift",
    "joint5", "shared5", "separate5", "swapped5", "uniform",
    "wind_month", "wind_daily", "wind_shuffled", "wind_shift",
    "salt_surface", "salt_depth", "salt_shift",
    "both", "both_mean", "both_surface", "both_shift",
)
_VARIANT_SET = frozenset(VARIANTS)
_STEP_SET = frozenset(STEPS)

CODE_FILES = {
    "multimodal_train.py": "scripts/multimodal_train.py",
    "multimodal_fields.py": "scripts/multimodal_fields.py",
    "pooled_ocean.py": "scripts/pooled_ocean.py",
    "multimodal.py": "models/multimodal.py",
    "factorial.py": "models/factorial.py",
    "physical.py": "models/physical.py",
    "physical_fields.py": "scripts/physical_fields.py",
}

TASK_FILES = frozenset(("predictions.csv", "adapters.pt", "run.json"))
EXPECTED_PRED_ROWS = 12 * (1 + len(VARIANTS) * len(STEPS))  # 912
PRED_HEADER = [
    "year", "month", "ocean_seed", "adapter_seed",
    "variant", "step", "truth", "pred",
]
REF_HEADER = ["year", "truth", "pre", "post", "scratch"]

METRICS_HEADER = [
    "variant", "step", "season", "n_years", "windows", "members",
    "trainable", "rmse", "r", "mae", "bias", "sd_ratio",
]
PAIRED_HEADER = [
    "a", "b", "season", "block_years", "delta_rmse", "rmse_low", "rmse_high",
    "delta_r", "r_low", "r_high", "loo_min", "loo_max", "excl_2015", "excl_2015_16",
]
STABILITY_HEADER = [
    "variant", "step", "group_type", "group_id", "ocean_seed", "adapter_seed",
    "members", "season", "n_years", "rmse", "r",
]

PAIRED_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("joint", "ocean"),
    ("joint", "raw"),
    ("joint", "monthly_ocean"),
    ("ocean", "raw"),
    ("joint", "no_slp"),
    ("joint", "no_olr"),
    ("joint", "no_soi"),
    ("joint", "shift"),
    ("joint", "uniform"),
    ("joint", "joint5"),
    ("joint5", "swapped5"),
    ("joint5", "shared5"),
    ("joint5", "separate5"),
    ("separate5", "shared5"),
    ("both", "joint"),
    ("both", "raw"),
    ("both", "ocean"),
    ("both", "monthly_ocean"),
    ("both", "wind_daily"),
    ("both", "salt_depth"),
    ("both", "both_mean"),
    ("both", "both_surface"),
    ("both", "both_shift"),
    ("wind_daily", "wind_month"),
    ("wind_daily", "wind_shuffled"),
    ("wind_daily", "wind_shift"),
    ("wind_daily", "joint"),
    ("salt_depth", "salt_surface"),
    ("salt_depth", "salt_shift"),
    ("salt_depth", "joint"),
)

OPT_LR = 0.005
OPT_WEIGHT_DECAY = 0.01
OPT_GRAD_CLIP = 1.0
ZERO_INIT_PRED_TOL = 1e-5
TRUTH_TOL = 1e-6
RAW_TOL = 1e-6
TINY = 1e-12

BOOTSTRAP_SEED = 20261225
DEFAULT_DRAWS = 10000
CHUNK_DRAWS = 500
BLOCKS = (2, 3, 5)

IGNORED_DIRS = ("smoke", "logs")
PROTECTED_DIRS = ("scripts", "models", "tests", ".git", "results")

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_INT_RE = re.compile(r"^-?\d+$")
_PATHLIKE_RE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")


# ---------------------------------------------------------------- helpers ---

def task_id(year: int, ocean_seed: int, adapter_seed: int) -> int:
    """Encode (year, ocean_seed, adapter_seed) to task_id in [0, 161]."""
    return (year - FIRST_YEAR) * 9 + (ocean_seed - OCEAN_SEEDS[0]) * 3 + (
        adapter_seed - ADAPTER_SEEDS[0]
    )


def task_name(year: int, ocean_seed: int, adapter_seed: int) -> str:
    return f"Y{year}-S{ocean_seed}-A{adapter_seed}"


def ref_name(month: int, seed: int) -> str:
    return f"L{LEAD:02d}-M{month:02d}-S{seed:02d}"


def ref_task_id(month: int, seed: int) -> int:
    return ((LEAD - 1) * 12 + (month - 1)) * len(OCEAN_SEEDS) + OCEAN_SEEDS.index(seed)


def ref_target_months(month: int) -> List[int]:
    return [((month - 1) + i) % 12 + 1 for i in range(REF_MONTHS)]


def ref_input_slice(month: int) -> List[int]:
    return [23 - LEAD + (month - 1), 26 - LEAD + (month - 1)]


def _is_int_list(v: Any, want: Sequence[int]) -> bool:
    return (
        isinstance(v, list)
        and len(v) == len(want)
        and all(_is_int(x) for x in v)
        and v == list(want)
    )


def expected_tasks() -> List[Tuple[int, int, int, int, str]]:
    """All 162 (year, ocean_seed, adapter_seed, task_id, dirname) tuples."""
    return [
        (y, s, a, task_id(y, s, a), task_name(y, s, a))
        for y in TEST_YEARS
        for s in OCEAN_SEEDS
        for a in ADAPTER_SEEDS
    ]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _close(v: Any, target: float, tol: float = 1e-12) -> bool:
    return _is_num(v) and abs(float(v) - target) <= tol


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(_HEX64_RE.fullmatch(v))


def _parse_int(s: str, label: str) -> int:
    if not _INT_RE.fullmatch(s):
        raise ValueError(f"invalid integer for {label}: {s!r}")
    return int(s)


def _parse_float(s: str, label: str) -> float:
    if s != s.strip() or "_" in s:
        raise ValueError(f"invalid float for {label}: {s!r}")
    try:
        val = float(s)
    except ValueError as exc:
        raise ValueError(f"invalid float for {label}: {s!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite float for {label}: {s!r}")
    return val


def _require_regular_file(path: Path, label: str) -> None:
    try:
        st = path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"missing {label}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{label} must not be a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} must be a regular file")
    if st.st_size <= 0:
        raise ValueError(f"{label} is empty")


def _require_real_dir(path: Path, label: str) -> None:
    try:
        st = path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"missing {label}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{label} must not be a symlink")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} must be a directory")


def _reject_if_failed(directory: Path, label: str) -> None:
    failed = directory / "failed.json"
    if failed.is_symlink() or failed.exists():
        raise ValueError(f"{label}: failed task (failed.json present)")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json_strict(path: Path) -> Dict[str, Any]:
    def bad_const(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {token}")

    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=bad_const)
    if not isinstance(data, dict):
        raise ValueError("run.json must be a JSON object")
    return data


def _disk_code_hashes(repo_root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    root = Path(repo_root)
    for key, rel in CODE_FILES.items():
        src = root / rel
        if not src.is_file():
            raise FileNotFoundError(f"missing source file for code hash: {key}")
        out[key] = _sha256_file(src)
    return out


# ------------------------------------------------------- run validation -----

def check_runs_listing(runs_root: Path, tasks: Sequence[Tuple[int, int, int, int, str]]) -> None:
    """Require exactly the 162 task dirs (ignoring only real non-symlink smoke/logs dirs)."""
    if not runs_root.is_dir():
        raise FileNotFoundError("runs-root is not a directory")
    want = {t[4] for t in tasks}
    have: Set[str] = set()
    for entry in runs_root.iterdir():
        if entry.name in IGNORED_DIRS:
            st = entry.lstat()
            if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                continue
        have.add(entry.name)
    missing = sorted(want - have)
    extra = sorted(have - want)
    if missing or extra:
        raise ValueError(
            f"runs-root mismatch: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )
    for name in sorted(want):
        _require_real_dir(runs_root / name, name)


def _check_task_contents(task_dir: Path, name: str) -> None:
    _reject_if_failed(task_dir, name)
    entries = {entry.name for entry in task_dir.iterdir()}
    if entries != TASK_FILES:
        missing = sorted(TASK_FILES - entries)
        extra = sorted(entries - TASK_FILES)
        raise ValueError(f"{name}: directory entries mismatch (missing={missing}, extra={extra})")
    for fname in sorted(TASK_FILES):
        _require_regular_file(task_dir / fname, f"{name}/{fname}")


def validate_task_manifest(
    info: Mapping[str, Any],
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    tid: int,
    tname: str,
) -> Tuple[float, float]:
    """Validate one task's run.json and return (max_zero_init_z_diff, max_zero_init_pred_diff)."""
    if info.get("schema_version") != MM_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {MM_SCHEMA_VERSION!r}, got {info.get('schema_version')!r}"
        )
    if info.get("adapters_schema") != MM_ADAPTERS_SCHEMA:
        raise ValueError(
            f"adapters_schema must be {MM_ADAPTERS_SCHEMA!r}, got {info.get('adapters_schema')!r}"
        )
    if info.get("status") != "completed":
        raise ValueError(f"status must be 'completed', got {info.get('status')!r}")
    if info.get("smoke") is not False:
        raise ValueError("smoke must be false")
    if "error" in info and info["error"] is not None:
        raise ValueError("error must be null if present")
    if "synthetic" in info and info["synthetic"] is not False:
        raise ValueError("synthetic must be false if present")

    int_checks = (
        ("task_id", tid),
        ("year", year),
        ("ocean_seed", ocean_seed),
        ("adapter_seed", adapter_seed),
        ("lead", LEAD),
        ("primary_step", PRIMARY_STEP),
        ("n_train", 12 * (year - 1985)),
        ("n_test", 12),
        ("train_end_year", year - 2),
        ("prediction_rows", EXPECTED_PRED_ROWS),
    )
    for key, want in int_checks:
        val = info.get(key)
        if not _is_int(val) or val != want:
            raise ValueError(f"{key} must be {want}, got {val!r}")

    if info.get("task_name") != tname:
        raise ValueError(f"task_name must be {tname!r}, got {info.get('task_name')!r}")

    variants = info.get("variants")
    if (
        not isinstance(variants, list)
        or len(variants) != len(VARIANTS)
        or not all(isinstance(v, str) for v in variants)
        or set(variants) != _VARIANT_SET
    ):
        raise ValueError("variants must be a duplicate-free list of the exact 25 variant names")

    steps = info.get("steps")
    if (
        not isinstance(steps, list)
        or len(steps) != len(STEPS)
        or not all(_is_int(x) for x in steps)
        or steps != list(STEPS)
    ):
        raise ValueError(f"steps must be {list(STEPS)}, got {steps!r}")

    pcounts = info.get("param_counts")
    if not isinstance(pcounts, dict) or set(pcounts.keys()) != _VARIANT_SET:
        raise ValueError("param_counts must have the exact 25 variant keys")
    for var, entry in pcounts.items():
        if not isinstance(entry, dict) or set(entry.keys()) != {"total", "trainable"}:
            raise ValueError(f"param_counts[{var!r}] must have exact keys total and trainable")
        tot, trn = entry["total"], entry["trainable"]
        if not (_is_int(tot) and _is_int(trn) and trn > 0 and tot >= trn):
            raise ValueError(f"invalid param_counts for {var!r}: {entry!r}")

    opt = info.get("optimizer")
    if not isinstance(opt, dict):
        raise ValueError("optimizer must be a dict")
    if opt.get("name") != "AdamW":
        raise ValueError(f"optimizer.name must be 'AdamW', got {opt.get('name')!r}")
    if not _close(opt.get("lr"), OPT_LR):
        raise ValueError(f"optimizer.lr must be {OPT_LR}, got {opt.get('lr')!r}")
    if not _close(opt.get("weight_decay"), OPT_WEIGHT_DECAY):
        raise ValueError(
            f"optimizer.weight_decay must be {OPT_WEIGHT_DECAY}, got {opt.get('weight_decay')!r}"
        )
    if not _close(opt.get("grad_clip_norm"), OPT_GRAD_CLIP):
        raise ValueError(
            f"optimizer.grad_clip_norm must be {OPT_GRAD_CLIP}, got {opt.get('grad_clip_norm')!r}"
        )
    if opt.get("full_batch_equivalent") is not True:
        raise ValueError("optimizer.full_batch_equivalent must be true")
    mbs = opt.get("micro_batch_size")
    if not _is_int(mbs) or mbs < 0:
        raise ValueError(f"optimizer.micro_batch_size must be int >= 0, got {mbs!r}")

    seeds = info.get("seeds")
    if not isinstance(seeds, dict):
        raise ValueError("seeds must be a dict")
    if not _is_int(seeds.get("ocean_seed")) or seeds["ocean_seed"] != ocean_seed:
        raise ValueError("seeds.ocean_seed mismatch")
    if not _is_int(seeds.get("adapter_seed")) or seeds["adapter_seed"] != adapter_seed:
        raise ValueError("seeds.adapter_seed mismatch")
    if seeds.get("deterministic_algorithms") is not True:
        raise ValueError("seeds.deterministic_algorithms must be true")
    if not _is_int(seeds.get("threads")) or seeds["threads"] < 1:
        raise ValueError("seeds.threads must be int >= 1")

    step_keys = {str(s) for s in STEPS}
    losses = info.get("train_losses")
    if not isinstance(losses, dict) or set(losses.keys()) != _VARIANT_SET:
        raise ValueError("train_losses must have the exact 25 variant keys")
    for var, lmap in losses.items():
        if not isinstance(lmap, dict) or set(lmap.keys()) != step_keys:
            raise ValueError(f"train_losses[{var!r}] must have keys {sorted(step_keys)}")
        for sk, lv in lmap.items():
            if not _is_num(lv) or float(lv) < 0.0:
                raise ValueError(f"invalid train_losses[{var!r}][{sk!r}]: {lv!r}")

    zchecks = info.get("zero_init_checks")
    if not isinstance(zchecks, dict) or set(zchecks.keys()) != _VARIANT_SET:
        raise ValueError("zero_init_checks must have the exact 25 variant keys")
    max_z = 0.0
    max_p = 0.0
    for var, entry in zchecks.items():
        if not isinstance(entry, dict):
            raise ValueError(f"zero_init_checks[{var!r}] must be a dict")
        zd = entry.get("max_z_abs_diff")
        pd = entry.get("max_pred_abs_diff")
        if not _is_num(zd) or float(zd) != 0.0:
            raise ValueError(f"zero_init_checks[{var!r}].max_z_abs_diff must be 0.0, got {zd!r}")
        if not _is_num(pd) or not (0.0 <= float(pd) <= ZERO_INIT_PRED_TOL):
            raise ValueError(
                f"zero_init_checks[{var!r}].max_pred_abs_diff out of range: {pd!r}"
            )
        max_z = max(max_z, float(zd))
        max_p = max(max_p, float(pd))

    code_sha = info.get("code_sha256")
    if not isinstance(code_sha, dict) or set(code_sha.keys()) != set(CODE_FILES.keys()):
        raise ValueError(f"code_sha256 must have exact {len(CODE_FILES)} keys")
    for k, digest in code_sha.items():
        if not _is_hex64(digest):
            raise ValueError(f"code_sha256[{k!r}] is not 64-char lowercase hex")

    for hash_key in (
        "fields_sha256",
        "physical_fields_sha256",
        "post_sha256",
        "adapters_sha256",
        "predictions_sha256",
    ):
        if not _is_hex64(info.get(hash_key)):
            raise ValueError(f"{hash_key} is not 64-char lowercase hex")

    return max_z, max_p


def read_task_predictions(
    path: Path,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, Dict[str, np.ndarray]]]:
    """Read and strictly validate one task's predictions.csv (order-independent)."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != PRED_HEADER:
        raise ValueError(f"predictions.csv header must be {','.join(PRED_HEADER)}")
    body = rows[1:]
    if len(body) != EXPECTED_PRED_ROWS:
        raise ValueError(
            f"predictions.csv needs exactly {EXPECTED_PRED_ROWS} data rows, got {len(body)}"
        )

    seen: Set[Tuple[int, str, int]] = set()
    truth_min = np.full(12, np.inf, dtype=np.float64)
    truth_max = np.full(12, -np.inf, dtype=np.float64)
    truth_sum = np.zeros(12, dtype=np.float64)
    raw_vals = np.full(12, np.nan, dtype=np.float64)
    var_preds: Dict[int, Dict[str, np.ndarray]] = {
        s: {v: np.full(12, np.nan, dtype=np.float64) for v in VARIANTS} for s in STEPS
    }

    for row in body:
        if len(row) != len(PRED_HEADER):
            raise ValueError("predictions.csv row has wrong column count")
        r_year = _parse_int(row[0], "year")
        r_month = _parse_int(row[1], "month")
        r_oseed = _parse_int(row[2], "ocean_seed")
        r_aseed = _parse_int(row[3], "adapter_seed")
        r_var = row[4]
        r_step = _parse_int(row[5], "step")
        r_truth = _parse_float(row[6], "truth")
        r_pred = _parse_float(row[7], "pred")

        if r_year != year or r_oseed != ocean_seed or r_aseed != adapter_seed:
            raise ValueError(
                f"row metadata mismatch: ({r_year}, {r_oseed}, {r_aseed}) "
                f"!= ({year}, {ocean_seed}, {adapter_seed})"
            )
        if not 1 <= r_month <= 12:
            raise ValueError(f"month out of range 1..12: {r_month}")
        if r_var == "raw":
            if r_step != 0:
                raise ValueError(f"variant 'raw' requires step 0, got {r_step}")
        elif r_var in _VARIANT_SET:
            if r_step not in _STEP_SET:
                raise ValueError(f"variant {r_var!r} has invalid step {r_step}")
        else:
            raise ValueError(f"unknown variant {r_var!r}")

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

    if len(seen) != EXPECTED_PRED_ROWS:
        raise ValueError(f"expected {EXPECTED_PRED_ROWS} unique keys, got {len(seen)}")

    span = truth_max - truth_min
    task_truth_dev = float(span.max())
    if not task_truth_dev <= TRUTH_TOL:
        raise ValueError(f"truth varies within task by {task_truth_dev:.3g} (> {TRUTH_TOL})")
    truth_mean = truth_sum / float(1 + len(VARIANTS) * len(STEPS))
    return truth_mean, truth_min, truth_max, raw_vals, var_preds


def _load_multimodal_runs(
    runs_root: Path,
    repo_root: Path,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[int, Dict[str, np.ndarray]],
    Dict[str, Any],
]:
    """Validate and load all 162 multimodal tasks."""
    runs_root = Path(runs_root)
    tasks = expected_tasks()
    check_runs_listing(runs_root, tasks)

    truth_min = np.full((12, N_YEARS), np.inf, dtype=np.float64)
    truth_max = np.full((12, N_YEARS), -np.inf, dtype=np.float64)
    truth_sum = np.zeros((12, N_YEARS), dtype=np.float64)
    raw_members = np.full((12, N_YEARS, len(OCEAN_SEEDS), len(ADAPTER_SEEDS)), np.nan)
    preds_by_step: Dict[int, Dict[str, np.ndarray]] = {
        st: {
            v: np.full((12, N_YEARS, len(OCEAN_SEEDS), len(ADAPTER_SEEDS)), np.nan)
            for v in VARIANTS
        }
        for st in STEPS
    }

    first_schema: Optional[str] = None
    first_adapters_schema: Optional[str] = None
    first_variants: Optional[List[str]] = None
    first_param_counts: Optional[Dict[str, Dict[str, int]]] = None
    first_optimizer: Optional[Dict[str, Any]] = None
    first_code_sha: Optional[Dict[str, str]] = None
    first_fields_sha: Optional[str] = None
    first_phys_sha: Optional[str] = None
    post_sha_by_ocean: Dict[int, str] = {}

    max_zero_z = 0.0
    max_zero_p = 0.0
    fp_items: List[Tuple[str, str, str, str]] = []

    for year, oseed, aseed, tid, tname in tasks:
        tdir = runs_root / tname
        try:
            _check_task_contents(tdir, tname)
            run_path = tdir / "run.json"
            pred_path = tdir / "predictions.csv"
            adap_path = tdir / "adapters.pt"

            info = _load_json_strict(run_path)
            z_diff, p_diff = validate_task_manifest(info, year, oseed, aseed, tid, tname)
            max_zero_z = max(max_zero_z, z_diff)
            max_zero_p = max(max_zero_p, p_diff)

            actual_adap_sha = _sha256_file(adap_path)
            if actual_adap_sha != info["adapters_sha256"]:
                raise ValueError("adapters.pt SHA-256 mismatch")
            actual_pred_sha = _sha256_file(pred_path)
            if actual_pred_sha != info["predictions_sha256"]:
                raise ValueError("predictions.csv SHA-256 mismatch")
            actual_run_sha = _sha256_file(run_path)

            if first_schema is None:
                first_schema = info["schema_version"]
                first_adapters_schema = info["adapters_schema"]
                first_variants = info["variants"]
                first_param_counts = info["param_counts"]
                first_optimizer = info["optimizer"]
                first_code_sha = info["code_sha256"]
                first_fields_sha = info["fields_sha256"]
                first_phys_sha = info["physical_fields_sha256"]
            else:
                if info["schema_version"] != first_schema:
                    raise ValueError("schema_version differs across tasks")
                if info["adapters_schema"] != first_adapters_schema:
                    raise ValueError("adapters_schema differs across tasks")
                if info["variants"] != first_variants:
                    raise ValueError("variants differs across tasks")
                if info["param_counts"] != first_param_counts:
                    raise ValueError("param_counts differs across tasks")
                if info["optimizer"] != first_optimizer:
                    raise ValueError("optimizer differs across tasks")
                if info["code_sha256"] != first_code_sha:
                    raise ValueError("code_sha256 differs across tasks")
                if info["fields_sha256"] != first_fields_sha:
                    raise ValueError("fields_sha256 differs across tasks")
                if info["physical_fields_sha256"] != first_phys_sha:
                    raise ValueError("physical_fields_sha256 differs across tasks")

            prev_post = post_sha_by_ocean.get(oseed)
            if prev_post is None:
                post_sha_by_ocean[oseed] = info["post_sha256"]
            elif info["post_sha256"] != prev_post:
                raise ValueError(f"post_sha256 differs across tasks for ocean_seed={oseed}")

            t_mean, t_min, t_max, raw_vals, var_preds = read_task_predictions(
                pred_path, year, oseed, aseed
            )
        except ValueError as exc:
            raise ValueError(f"{tname}: {exc}") from exc

        y_idx = year - FIRST_YEAR
        s_idx = OCEAN_SEEDS.index(oseed)
        a_idx = ADAPTER_SEEDS.index(aseed)
        truth_min[:, y_idx] = np.minimum(truth_min[:, y_idx], t_min)
        truth_max[:, y_idx] = np.maximum(truth_max[:, y_idx], t_max)
        truth_sum[:, y_idx] += t_mean
        raw_members[:, y_idx, s_idx, a_idx] = raw_vals
        for st in STEPS:
            for v in VARIANTS:
                preds_by_step[st][v][:, y_idx, s_idx, a_idx] = var_preds[st][v]
        fp_items.append((tname, actual_run_sha, actual_pred_sha, actual_adap_sha))

    assert first_code_sha is not None
    assert first_param_counts is not None
    assert first_optimizer is not None
    assert first_schema is not None
    assert first_adapters_schema is not None
    assert first_fields_sha is not None
    assert first_phys_sha is not None

    on_disk = _disk_code_hashes(repo_root)
    if first_code_sha != on_disk:
        drifted = sorted(k for k in first_code_sha if first_code_sha[k] != on_disk[k])
        raise ValueError(
            f"recorded code_sha256 differs from files on disk: {', '.join(drifted)}"
        )

    truth_span = truth_max - truth_min
    max_truth_dev = float(truth_span.max())
    if not max_truth_dev <= TRUTH_TOL:
        raise ValueError(f"truth differs across tasks by {max_truth_dev:.3g} (> {TRUTH_TOL})")
    truth = truth_sum / float(len(OCEAN_SEEDS) * len(ADAPTER_SEEDS))

    raw_span = raw_members.max(axis=3) - raw_members.min(axis=3)
    max_raw_diff = float(raw_span.max())
    if not max_raw_diff <= RAW_TOL:
        bad = np.argwhere(~(raw_span <= RAW_TOL))[0]
        raise ValueError(
            f"raw step 0 differs across adapter seeds at Y{FIRST_YEAR + int(bad[1])} "
            f"M{int(bad[0]) + 1} S{OCEAN_SEEDS[int(bad[2])]} by {max_raw_diff:.3g} (> {RAW_TOL})"
        )
    raw_ocean = raw_members.mean(axis=3)

    fp = hashlib.sha256()
    for item in sorted(fp_items):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))

    meta: Dict[str, Any] = {
        "schema_version": first_schema,
        "adapters_schema": first_adapters_schema,
        "code_sha256": first_code_sha,
        "code_sha256_on_disk": on_disk,
        "fields_sha256": first_fields_sha,
        "physical_fields_sha256": first_phys_sha,
        "post_sha256_by_ocean_seed": {f"S{k}": post_sha_by_ocean[k] for k in OCEAN_SEEDS},
        "input_fingerprint": fp.hexdigest(),
        "input_fingerprint_spec": (
            "sha256 over sorted (task dir name, sha256 run.json, "
            "sha256 predictions.csv, sha256 adapters.pt), NUL-joined, newline-terminated"
        ),
        "optimizer": first_optimizer,
        "param_counts": first_param_counts,
        "max_truth_dev_within_tasks": max_truth_dev,
        "max_raw_adapter_diff": max_raw_diff,
        "max_zero_init_z_diff": max_zero_z,
        "max_zero_init_pred_diff": max_zero_p,
    }
    return truth, raw_ocean, preds_by_step, meta


# --------------------------------------------------- reference validation ---

def _read_reference_predictions(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read reference predictions.csv and return (truth[18], post[18]) for 2000..2017."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != REF_HEADER:
        raise ValueError(f"reference predictions.csv header must be {','.join(REF_HEADER)}")
    body = rows[1:]
    if len(body) != REF_N_YEARS:
        raise ValueError(f"reference predictions.csv needs {REF_N_YEARS} rows, got {len(body)}")
    years: List[int] = []
    cols: Dict[str, List[float]] = {name: [] for name in REF_HEADER[1:]}
    for row in body:
        if len(row) != len(REF_HEADER):
            raise ValueError("reference predictions.csv row has wrong column count")
        years.append(_parse_int(row[0], "year"))
        for idx, name in enumerate(REF_HEADER[1:], start=1):
            cols[name].append(_parse_float(row[idx], name))
    if years != list(REF_YEARS):
        raise ValueError(
            f"reference predictions.csv years must be {REF_YEARS[0]}..{REF_YEARS[-1]} ascending"
        )
    truth_slice = np.asarray(cols["truth"][REF_SLICE_START:REF_SLICE_END], dtype=np.float64)
    post_slice = np.asarray(cols["post"][REF_SLICE_START:REF_SLICE_END], dtype=np.float64)
    return truth_slice, post_slice


def _load_reference(
    ref_root: Path,
    mm_truth: np.ndarray,
) -> Tuple[np.ndarray, str, float, Dict[str, str]]:
    """Explicitly load ONLY the 36 L07-M##-S## reference dirs; never iterate ref_root."""
    ref_root = Path(ref_root)
    if not ref_root.is_dir():
        raise FileNotFoundError("reference root is not a directory")

    ref_ocean = np.full((12, N_YEARS, len(OCEAN_SEEDS)), np.nan, dtype=np.float64)
    ref_truth = np.full((12, N_YEARS, len(OCEAN_SEEDS)), np.nan, dtype=np.float64)
    fp_items: List[Tuple[str, str, str, str]] = []
    ref_code_sha: Optional[Dict[str, str]] = None

    for month in range(1, 13):
        want_targets = ref_target_months(month)
        want_slice = ref_input_slice(month)
        for s_idx, seed in enumerate(OCEAN_SEEDS):
            rname = ref_name(month, seed)
            rdir = ref_root / rname
            want_tid = ref_task_id(month, seed)
            try:
                _require_real_dir(rdir, rname)
                _reject_if_failed(rdir, rname)
                run_path = rdir / "run.json"
                pred_path = rdir / "predictions.csv"
                post_path = rdir / REF_POST_FILENAME
                _require_regular_file(run_path, f"{rname}/run.json")
                _require_regular_file(pred_path, f"{rname}/predictions.csv")
                _require_regular_file(post_path, f"{rname}/{REF_POST_FILENAME}")

                info = _load_json_strict(run_path)
                if info.get("schema_version") != REF_SCHEMA_VERSION:
                    raise ValueError(
                        f"schema_version must be {REF_SCHEMA_VERSION!r}, "
                        f"got {info.get('schema_version')!r}"
                    )
                if info.get("status") != "completed":
                    raise ValueError(f"status must be 'completed', got {info.get('status')!r}")
                if info.get("smoke") is not False:
                    raise ValueError("smoke must be false")
                if not _is_int(info.get("task_id")) or info["task_id"] != want_tid:
                    raise ValueError(f"task_id must be {want_tid}, got {info.get('task_id')!r}")
                if not _is_int(info.get("lead")) or info["lead"] != LEAD:
                    raise ValueError(f"lead must be {LEAD}, got {info.get('lead')!r}")
                if not _is_int(info.get("month")) or info["month"] != month:
                    raise ValueError(f"month must be {month}, got {info.get('month')!r}")
                if not _is_int(info.get("seed")) or info["seed"] != seed:
                    raise ValueError(f"seed must be {seed}, got {info.get('seed')!r}")
                if info.get("spatial") != REF_SPATIAL:
                    raise ValueError(
                        f"spatial must be {REF_SPATIAL!r}, got {info.get('spatial')!r}"
                    )
                if info.get("temporal") != REF_TEMPORAL:
                    raise ValueError(
                        f"temporal must be {REF_TEMPORAL!r}, got {info.get('temporal')!r}"
                    )
                if not _is_int(info.get("months")) or info["months"] != REF_MONTHS:
                    raise ValueError(
                        f"months must be {REF_MONTHS}, got {info.get('months')!r}"
                    )
                if info.get("label_kind") != REF_LABEL_KIND:
                    raise ValueError(
                        f"label_kind must be {REF_LABEL_KIND!r}, got {info.get('label_kind')!r}"
                    )
                if not _is_int_list(info.get("target_months"), want_targets):
                    raise ValueError(
                        f"target_months must be {want_targets}, got {info.get('target_months')!r}"
                    )
                if not _is_int_list(info.get("input_slice"), want_slice):
                    raise ValueError(
                        f"input_slice must be {want_slice}, got {info.get('input_slice')!r}"
                    )
                if info.get("weights_saved_before_eval") is not True:
                    raise ValueError("weights_saved_before_eval must be true")
                weights = info.get("weights")
                if not isinstance(weights, dict) or weights.get("post") != REF_POST_FILENAME:
                    raise ValueError(f"weights.post must be {REF_POST_FILENAME!r}")
                code_sha = info.get("code_sha256")
                if (
                    not isinstance(code_sha, dict)
                    or set(code_sha.keys()) != REF_CODE_KEYS
                    or not all(_is_hex64(v) for v in code_sha.values())
                ):
                    raise ValueError("code_sha256 must have the exact 4 reference hex digests")
                if ref_code_sha is None:
                    ref_code_sha = code_sha
                elif code_sha != ref_code_sha:
                    raise ValueError("reference code_sha256 differs across runs")
                if "error" in info and info["error"] is not None:
                    raise ValueError("error must be null if present")
                if "synthetic" in info and info["synthetic"] is not False:
                    raise ValueError("synthetic must be false if present")

                t_slice, p_slice = _read_reference_predictions(pred_path)
                fp_items.append((
                    rname,
                    _sha256_file(run_path),
                    _sha256_file(pred_path),
                    _sha256_file(post_path),
                ))
            except ValueError as exc:
                raise ValueError(f"reference {rname}: {exc}") from exc

            ref_truth[month - 1, :, s_idx] = t_slice
            ref_ocean[month - 1, :, s_idx] = p_slice

    assert ref_code_sha is not None
    ref_span = ref_truth.max(axis=2) - ref_truth.min(axis=2)
    max_ref_internal = float(ref_span.max())
    if not max_ref_internal <= TRUTH_TOL:
        raise ValueError(
            f"reference truth differs across seeds by {max_ref_internal:.3g} (> {TRUTH_TOL})"
        )
    max_vs_mm = float(np.abs(ref_truth - mm_truth[:, :, None]).max())
    if not max_vs_mm <= TRUTH_TOL:
        raise ValueError(
            f"reference truth differs from multimodal truth by {max_vs_mm:.3g} (> {TRUTH_TOL})"
        )

    fp = hashlib.sha256()
    for item in sorted(fp_items):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))
    return ref_ocean, fp.hexdigest(), max_vs_mm, ref_code_sha


# ---------------------------------------------------------------- metrics ---

def metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute r, rmse, mae, bias, sd_ratio along the last axis (float64, ddof=0)."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    err = p - t
    pd = p - p.mean(-1, keepdims=True)
    td = t - t.mean(-1, keepdims=True)
    sp = np.sqrt((pd * pd).mean(-1))
    st = np.sqrt((td * td).mean(-1))
    if np.any(st <= TINY):
        raise ValueError("zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sp > TINY, (pd * td).mean(-1) / (sp * st), np.nan)
    return {
        "r": r,
        "rmse": np.sqrt((err * err).mean(-1)),
        "mae": np.abs(err).mean(-1),
        "bias": err.mean(-1),
        "sd_ratio": sp / st,
    }


def block_indices(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    """Circular block bootstrap year indices [draws, n] (matches score_grid.block_indices)."""
    if not 1 <= block <= n or draws < 1 or not 0 <= seed < 2 ** 32:
        raise ValueError("invalid bootstrap configuration")
    rng = np.random.RandomState([seed, block])
    n_blocks = -(-n // block)
    starts = rng.randint(0, n, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, n_blocks * block)[:, :n].astype(np.intp)


def boot_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    idx: np.ndarray,
    chunk: int = CHUNK_DRAWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-season bootstrap r and RMSE arrays of shape [draws, seasons]."""
    if not _is_int(chunk) or chunk < 1:
        raise ValueError(f"chunk must be an int >= 1, got {chunk!r}")
    p_arr = np.asarray(pred, dtype=np.float64)
    t_arr = np.asarray(truth, dtype=np.float64)
    draws, seasons = idx.shape[0], p_arr.shape[0]
    r_out = np.empty((draws, seasons), dtype=np.float64)
    rmse_out = np.empty((draws, seasons), dtype=np.float64)
    for start in range(0, draws, chunk):
        sel = idx[start:start + chunk]
        p = p_arr[:, sel]
        t = t_arr[:, sel]
        pd = p - p.mean(-1, keepdims=True)
        td = t - t.mean(-1, keepdims=True)
        sp = np.sqrt((pd * pd).mean(-1))
        st = np.sqrt((td * td).mean(-1))
        if (st <= TINY).any():
            raise ValueError("zero-variance truth in a bootstrap resample")
        with np.errstate(invalid="ignore", divide="ignore"):
            rc = np.where(sp > TINY, (pd * td).mean(-1) / (sp * st), np.nan)
        r_out[start:start + chunk] = rc.T
        rmse_out[start:start + chunk] = np.sqrt(((p - t) ** 2).mean(-1)).T
    return r_out, rmse_out


def _ci(values: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def _r_interval(point: float, draws: np.ndarray) -> Tuple[float, float, float]:
    if math.isnan(point) or np.isnan(draws).any():
        return float("nan"), float("nan"), float("nan")
    lo, hi = _ci(draws)
    return float(point), lo, hi


# --------------------------------------------------------- table builders ---

def metrics_rows(
    truth: np.ndarray,
    raw_ocean: np.ndarray,
    ref_ocean: np.ndarray,
    preds_by_step: Mapping[int, Mapping[str, np.ndarray]],
    param_counts: Mapping[str, Mapping[str, int]],
) -> List[List[Any]]:
    """Build exact 1001 rows for metrics.csv."""
    specs: List[Tuple[str, int, np.ndarray, int, int]] = []
    for var in VARIANTS:
        trainable = int(param_counts[var]["trainable"])
        for step in STEPS:
            ens = preds_by_step[step][var].mean(axis=(2, 3))
            specs.append((var, step, ens, 9, trainable))
    specs.append(("raw", 0, raw_ocean.mean(axis=2), 3, 0))
    specs.append(("monthly_ocean", 0, ref_ocean.mean(axis=2), 3, 0))

    rows: List[List[Any]] = []
    for var, step, ens, members, trainable in specs:
        m = metrics(ens, truth)
        for col in ("rmse", "mae", "bias", "sd_ratio"):
            if not np.isfinite(m[col]).all():
                raise ValueError(f"non-finite {col} for {var} step {step}")
        for k, season in enumerate(SEASONS):
            rows.append([
                var, step, season, N_YEARS, N_YEARS, members, trainable,
                float(m["rmse"][k]), float(m["r"][k]), float(m["mae"][k]),
                float(m["bias"][k]), float(m["sd_ratio"][k]),
            ])
        rows.append([
            var, step, "ALL", N_YEARS, N_YEARS * 12, members, trainable,
            float(m["rmse"].mean()), float(m["r"].mean()), float(m["mae"].mean()),
            float(m["bias"].mean()), float(m["sd_ratio"].mean()),
        ])
    return rows


def paired_rows(
    ensembles: Mapping[str, np.ndarray],
    truth: np.ndarray,
    blocks: Sequence[int] = BLOCKS,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = CHUNK_DRAWS,
) -> List[List[Any]]:
    """Build exact 1170 rows for paired.csv (30 pairs x 13 seasons x 3 blocks)."""
    t_arr = np.asarray(truth, dtype=np.float64)
    needed = sorted({name for pair in PAIRED_PAIRS for name in pair})
    points = {name: metrics(ensembles[name], t_arr) for name in needed}

    # Precompute LOO, excl_2015 (idx 15), and excl_2015_16 (idx 15, 16) RMSEs.
    loo_keeps = [
        np.array([j for j in range(N_YEARS) if j != i], dtype=np.intp)
        for i in range(N_YEARS)
    ]
    keep_1516 = np.array([j for j in range(N_YEARS) if j not in (15, 16)], dtype=np.intp)
    loo_rmse: Dict[str, np.ndarray] = {}
    rmse_1516: Dict[str, np.ndarray] = {}
    for name in needed:
        p_arr = np.asarray(ensembles[name], dtype=np.float64)
        loo_arr = np.empty((N_YEARS, 12), dtype=np.float64)
        for i, keep in enumerate(loo_keeps):
            loo_arr[i] = metrics(p_arr[:, keep], t_arr[:, keep])["rmse"]
        loo_rmse[name] = loo_arr
        rmse_1516[name] = metrics(p_arr[:, keep_1516], t_arr[:, keep_1516])["rmse"]

    # Cache synchronous circular block bootstrap arrays per block and model.
    boot_cache: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for block in blocks:
        idx = block_indices(N_YEARS, block, draws, seed)
        boot_cache[block] = {
            name: boot_metrics(ensembles[name], t_arr, idx, chunk) for name in needed
        }

    rows: List[List[Any]] = []
    season_labels = SEASONS + ("ALL",)
    for a, b in PAIRED_PAIRS:
        loo_diff = loo_rmse[a] - loo_rmse[b]  # [18, 12]
        loo_all = loo_diff.mean(axis=1)  # [18]
        d1516 = rmse_1516[a] - rmse_1516[b]  # [12]
        d1516_all = float(d1516.mean())

        for k, season in enumerate(season_labels):
            if k < 12:
                d_rmse = float(points[a]["rmse"][k] - points[b]["rmse"][k])
                d_r_pt = float(points[a]["r"][k] - points[b]["r"][k])
                l_min = float(loo_diff[:, k].min())
                l_max = float(loo_diff[:, k].max())
                ex_15 = float(loo_diff[15, k])
                ex_1516 = float(d1516[k])
            else:
                d_rmse = float(points[a]["rmse"].mean() - points[b]["rmse"].mean())
                d_r_pt = float(points[a]["r"].mean() - points[b]["r"].mean())
                l_min = float(loo_all.min())
                l_max = float(loo_all.max())
                ex_15 = float(loo_all[15])
                ex_1516 = d1516_all

            if not all(math.isfinite(x) for x in (d_rmse, l_min, l_max, ex_15, ex_1516)):
                raise ValueError(f"non-finite paired RMSE statistic for {a} vs {b} ({season})")

            for block in blocks:
                ra, rma = boot_cache[block][a]
                rb, rmb = boot_cache[block][b]
                if k < 12:
                    rmse_draws = rma[:, k] - rmb[:, k]
                    r_draws = ra[:, k] - rb[:, k]
                else:
                    rmse_draws = (rma - rmb).mean(axis=1)
                    r_draws = (ra - rb).mean(axis=1)
                ml, mh = _ci(rmse_draws)
                if not (math.isfinite(ml) and math.isfinite(mh)):
                    raise ValueError(f"non-finite RMSE CI for {a} vs {b} ({season}, B={block})")
                dr, rl, rh = _r_interval(d_r_pt, r_draws)
                rows.append([
                    a, b, season, block, d_rmse, ml, mh, dr, rl, rh,
                    l_min, l_max, ex_15, ex_1516,
                ])
    return rows


def stability_rows(
    truth: np.ndarray,
    raw_ocean: np.ndarray,
    ref_ocean: np.ndarray,
    preds_primary: Mapping[str, np.ndarray],
) -> List[List[Any]]:
    """Build exact 762 rows for stability.csv (ALL and DJF per group)."""
    rows: List[List[Any]] = []

    def emit(
        var: str,
        step: int,
        gtype: str,
        gid: str,
        oseed: Any,
        aseed: Any,
        members: int,
        arr: np.ndarray,
    ) -> None:
        m = metrics(arr, truth)
        if not np.isfinite(m["rmse"]).all():
            raise ValueError(f"non-finite stability RMSE for {var} {gid}")
        rows.append([
            var, step, gtype, gid, oseed, aseed, members, "ALL", N_YEARS,
            float(m["rmse"].mean()), float(m["r"].mean()),
        ])
        rows.append([
            var, step, gtype, gid, oseed, aseed, members, "DJF", N_YEARS,
            float(m["rmse"][11]), float(m["r"][11]),
        ])

    for var in VARIANTS:
        arr4 = preds_primary[var]  # [12, 18, 3, 3]
        for s_idx, s in enumerate(OCEAN_SEEDS):
            mean_s = arr4[:, :, s_idx, :].mean(axis=2)
            emit(var, PRIMARY_STEP, "ocean_seed", f"S{s}", s, "mean", 3, mean_s)
        for a_idx, a in enumerate(ADAPTER_SEEDS):
            mean_a = arr4[:, :, :, a_idx].mean(axis=2)
            emit(var, PRIMARY_STEP, "adapter_seed", f"A{a}", "mean", a, 3, mean_a)
        for s_idx, s in enumerate(OCEAN_SEEDS):
            for a_idx, a in enumerate(ADAPTER_SEEDS):
                emit(var, PRIMARY_STEP, "member", f"S{s}-A{a}", s, a, 1, arr4[:, :, s_idx, a_idx])

    for base_name, base_arr in (("raw", raw_ocean), ("monthly_ocean", ref_ocean)):
        for s_idx, s in enumerate(OCEAN_SEEDS):
            emit(base_name, 0, "member", f"S{s}", s, "none", 1, base_arr[:, :, s_idx])

    return rows


# ------------------------------------------------------- output & safety ---

def fmt(x: Any) -> str:
    if isinstance(x, (float, np.floating)):
        return "" if math.isnan(float(x)) else repr(float(x))
    return str(x)


def _username_pattern() -> Tuple[Optional[re.Pattern], Optional[Tuple[str, ...]]]:
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    user_re = (
        re.compile(r"\b" + re.escape(user) + r"\b")
        if user and len(user) >= 3
        else None
    )
    home = os.path.expanduser("~")
    if home and home != "~" and len(home) >= 2:
        variants = {home, home.replace("\\", "/"), home.replace("/", "\\")}
        homes: Optional[Tuple[str, ...]] = tuple(sorted(variants, key=len, reverse=True))
    else:
        homes = None
    return user_re, homes


def _check_string_clean(
    text: str,
    label: str,
    user_re: Optional[re.Pattern],
    homes: Optional[Tuple[str, ...]],
) -> None:
    if _PATHLIKE_RE.search(text):
        raise ValueError(f"path-like string in {label}")
    if homes is not None:
        for h in homes:
            if h in text:
                raise ValueError(f"home directory leaked in {label}")
    if user_re is not None and user_re.search(text):
        raise ValueError(f"username leaked in {label}")


def check_json_clean(obj: Any, max_numeric_list: int = N_YEARS - 1) -> None:
    """Reject path-like strings, OS username/home leaks, and per-year numeric arrays."""
    user_re, homes = _username_pattern()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(k)
                walk(v)
        elif isinstance(node, (list, tuple)):
            if len(node) > max_numeric_list and any(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in node
            ):
                raise ValueError("long numeric list in audit output")
            for v in node:
                walk(v)
        elif isinstance(node, str):
            _check_string_clean(node, "audit.json", user_re, homes)

    walk(obj)


def _csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]], label: str) -> str:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([fmt(v) for v in row])
    text = buf.getvalue()
    user_re, homes = _username_pattern()
    _check_string_clean(text, label, user_re, homes)
    return text


def _validate_out_dir(out: Path, repo_root: Path = REPO_ROOT) -> Path:
    out_path = Path(out)
    if not out_path.name or out_path.name in (".", ".."):
        raise ValueError("output directory path must have a valid directory name")
    if out_path.is_symlink():
        raise FileExistsError("output directory already exists as symlink; never overwritten")
    resolved = out_path.resolve()
    repo_resolved = Path(repo_root).resolve()
    if resolved == repo_resolved:
        raise ValueError("output directory must not be the repository root")
    for name in PROTECTED_DIRS:
        target = repo_resolved / name
        if resolved == target or target in resolved.parents:
            raise ValueError(f"output directory must not be inside protected directory {name!r}")
    partial = resolved.with_name(resolved.name + ".partial")
    if resolved.exists() or resolved.is_symlink():
        raise FileExistsError("output directory already exists; never overwritten")
    if partial.exists() or partial.is_symlink():
        raise FileExistsError("stale .partial directory present; inspect and remove by hand")
    return resolved


def run_scoring(
    runs_root: Path,
    reference: Path,
    out: Path,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = CHUNK_DRAWS,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate all 162 multimodal + 36 L07 reference runs, score, and publish atomically."""
    out_path = _validate_out_dir(Path(out), repo_root=repo_root)
    partial = out_path.with_name(out_path.name + ".partial")

    truth, raw_ocean, preds_by_step, meta = _load_multimodal_runs(Path(runs_root), Path(repo_root))
    ref_ocean, ref_fp, max_ref_diff, ref_code_sha = _load_reference(Path(reference), truth)

    ensembles_primary: Dict[str, np.ndarray] = {
        v: preds_by_step[PRIMARY_STEP][v].mean(axis=(2, 3)) for v in VARIANTS
    }
    ensembles_primary["raw"] = raw_ocean.mean(axis=2)
    ensembles_primary["monthly_ocean"] = ref_ocean.mean(axis=2)

    m_rows = metrics_rows(truth, raw_ocean, ref_ocean, preds_by_step, meta["param_counts"])
    p_rows = paired_rows(
        ensembles_primary, truth, blocks=BLOCKS, draws=draws, seed=seed, chunk=chunk
    )
    s_rows = stability_rows(truth, raw_ocean, ref_ocean, preds_by_step[PRIMARY_STEP])

    csv_files = {
        "metrics.csv": _csv_text(METRICS_HEADER, m_rows, "metrics.csv"),
        "paired.csv": _csv_text(PAIRED_HEADER, p_rows, "paired.csv"),
        "stability.csv": _csv_text(STABILITY_HEADER, s_rows, "stability.csv"),
    }
    output_sha = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in csv_files.items()
    }

    audit: Dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "schema_version": meta["schema_version"],
        "adapters_schema": meta["adapters_schema"],
        "n_tasks": NUM_TASKS,
        "n_reference_tasks": 12 * len(OCEAN_SEEDS),
        "n_years": N_YEARS,
        "first_year": FIRST_YEAR,
        "last_year": LAST_YEAR,
        "ocean_seeds": list(OCEAN_SEEDS),
        "adapter_seeds": list(ADAPTER_SEEDS),
        "variants": list(VARIANTS),
        "steps": list(STEPS),
        "primary_step": PRIMARY_STEP,
        "code_sha256": meta["code_sha256"],
        "code_sha256_on_disk": meta["code_sha256_on_disk"],
        "reference_code_sha256": ref_code_sha,
        "fields_sha256": meta["fields_sha256"],
        "physical_fields_sha256": meta["physical_fields_sha256"],
        "post_sha256_by_ocean_seed": meta["post_sha256_by_ocean_seed"],
        "input_fingerprint": meta["input_fingerprint"],
        "input_fingerprint_spec": meta["input_fingerprint_spec"],
        "reference_fingerprint": ref_fp,
        "reference_fingerprint_spec": (
            "sha256 over sorted (ref dir name, sha256 run.json, "
            "sha256 predictions.csv, sha256 post.pt), NUL-joined, newline-terminated"
        ),
        "output_sha256": output_sha,
        "rows": {
            "metrics.csv": len(m_rows),
            "paired.csv": len(p_rows),
            "stability.csv": len(s_rows),
        },
        "optimizer": meta["optimizer"],
        "param_counts": meta["param_counts"],
        "checks": {
            "max_truth_dev_within_tasks": meta["max_truth_dev_within_tasks"],
            "max_truth_dev_vs_reference": max_ref_diff,
            "truth_tol": TRUTH_TOL,
            "max_raw_adapter_diff": meta["max_raw_adapter_diff"],
            "raw_tol": RAW_TOL,
            "max_zero_init_z_diff": meta["max_zero_init_z_diff"],
            "max_zero_init_pred_diff": meta["max_zero_init_pred_diff"],
            "undefined_r_metrics": sum(1 for r in m_rows if math.isnan(r[8])),
            "undefined_r_paired": sum(1 for r in p_rows if math.isnan(r[7])),
            "undefined_r_stability": sum(1 for r in s_rows if math.isnan(r[10])),
        },
        "bootstrap": {
            "generator": "numpy.random.RandomState([seed, block_years])",
            "seed": seed,
            "draws": draws,
            "blocks": list(BLOCKS),
            "chunk_draws": chunk,
            "ci": "percentile 2.5 and 97.5 (linear)",
            "season_aggregation": "mean of 12 seasonal diffs before percentile",
            "pairs": [list(p) for p in PAIRED_PAIRS],
        },
    }
    check_json_clean(audit)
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
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = run_scoring(args.runs_root, args.reference, args.out)
    print(f"wrote 4 files to {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
