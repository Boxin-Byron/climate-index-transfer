"""SODA fine-tuning overfitting diagnostic (Task B) for Niño3.4 FNO + Transformer.

Diagnoses whether per-lead, per-season FNO + Transformer (months=3, 75,155
parameters) models pretrained on CMIP5 in scripts/train_grid.py overfit during
SODA fine-tuning.

Scope and strict methodological invariants:
- Formal leads L=2..23 only (task_id 36..827 inclusive: 22 leads x 12 start
  months x 3 seeds = 792 tasks, 264 cells). Lead 1 (task_id < 36) is rejected.
- Strictly NEVER opens, reads, or references GODAS in any mode.
- Zero-leakage SODA temporal split (row r in 0..99 -> target start year 1873+r):
    * Train: rows 0..73 (target start years 1873..1946, n=74)
    * Gap:   rows 74..76 (target start years 1947..1949, n=3, discarded)
    * Val:   rows 77..99 (target start years 1950..1972, n=23)
  Even at L=23, JFM (input_slice=(0, 3)), the earliest validation input is
  Jan 1948, strictly after the latest training target month (Feb 1947 for
  1946 DJF).
- Loads CMIP5-pretrained weights strictly from <runs-root>/L##-M##-S##/pre.pt
  using weights_only=True after full grid_v1 manifest verification.
- Single continuous 20-epoch AdamW trajectory (lr=5e-4, weight_decay=1e-4,
  grad_clip=1.0, batch_size=20, order_seed=seed+1), checkpointing fixed weights
  and evaluating SODA train/val at epochs (0, 1, 3, 5, 10, 20) without
  perturbing the training trajectory or RNG state.
- --summarize validates all 792 runs and writes summary-only public tables
  (no per-year predictions, no weights, no paths) using synchronized paired
  circular 3-year block bootstrap via normalized frequency matrix multiplication.

Python 3.9 compatible; top-level imports are stdlib-only plus train_djf and
train_grid (both stdlib-only at import time). numpy, scipy, torch, and
models.factorial are imported lazily.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import train_djf as djf  # noqa: E402  (stdlib-only at import time)
import train_grid as tg  # noqa: E402  (stdlib-only at import time)

SCHEMA_VERSION = "transfer_curve_v1"
SUMMARY_SCHEMA_VERSION = "transfer_curve_summary_v1"
SOURCE_SCHEMA_VERSION = tg.SCHEMA_VERSION  # "grid_v1"

SPATIAL = tg.SPATIAL  # "fno"
TEMPORAL = tg.TEMPORAL  # "transformer"
MONTHS = tg.MONTHS  # 3
SEEDS: Tuple[int, ...] = tg.SEEDS  # (42, 43, 44)
N_PARAMS = 75155

FORMAL_LEADS: Tuple[int, ...] = tuple(range(2, 24))  # 22 leads (L=2..23)
MONTHS_OF_YEAR: Tuple[int, ...] = tuple(range(1, 13))
SEASONS_3: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
MIN_TASK_ID = tg.encode_task(2, 1, SEEDS[0])  # 36
MAX_TASK_ID = tg.encode_task(23, 12, SEEDS[-1])  # 827
N_FORMAL_LEADS = len(FORMAL_LEADS)  # 22
N_START_MONTHS = len(MONTHS_OF_YEAR)  # 12
N_FORMAL_CELLS = N_FORMAL_LEADS * N_START_MONTHS  # 264
N_FORMAL_TASKS = N_FORMAL_CELLS * len(SEEDS)  # 792

# SODA dataset layout and strict zero-leakage temporal split.
SODA_INPUT_FILE = djf.INPUT_FILES["SODA"]
SODA_LABEL_FILE = djf.LABEL_FILES["SODA"]
SODA_CHANNELS: Tuple[str, str] = djf.SOURCE_CHANNELS["SODA"]
SODA_ROWS = djf.EXPECTED_ROWS["SODA"]  # 100
SODA_FIRST_TARGET_YEAR = 1873
RECORD_MONTHS = tg.RECORD_MONTHS  # 36
MAX_ABS = tg.MAX_ABS  # 100.0

TRAIN_ROWS: Tuple[int, ...] = tuple(range(0, 74))
GAP_ROWS: Tuple[int, ...] = tuple(range(74, 77))
VAL_ROWS: Tuple[int, ...] = tuple(range(77, 100))
TRAIN_YEARS: Tuple[int, ...] = tuple(SODA_FIRST_TARGET_YEAR + r for r in TRAIN_ROWS)
GAP_YEARS: Tuple[int, ...] = tuple(SODA_FIRST_TARGET_YEAR + r for r in GAP_ROWS)
VAL_YEARS: Tuple[int, ...] = tuple(SODA_FIRST_TARGET_YEAR + r for r in VAL_ROWS)
N_TRAIN = len(TRAIN_ROWS)  # 74
N_GAP = len(GAP_ROWS)  # 3
N_VAL = len(VAL_ROWS)  # 23

SPLIT_SPEC: Dict[str, Any] = {
    "train_years": [TRAIN_YEARS[0], TRAIN_YEARS[-1]],
    "gap_years": [GAP_YEARS[0], GAP_YEARS[-1]],
    "val_years": [VAL_YEARS[0], VAL_YEARS[-1]],
    "n_train": N_TRAIN,
    "n_gap": N_GAP,
    "n_val": N_VAL,
}

# Fine-tuning trajectory and checkpoints.
CHECKPOINTS: Tuple[int, ...] = (0, 1, 3, 5, 10, 20)
CHECKPOINT_KEYS: Tuple[str, ...] = tuple(f"ep{ep:02d}" for ep in CHECKPOINTS)
WEIGHT_FILENAMES: Dict[str, str] = {ck: f"{ck}.pt" for ck in CHECKPOINT_KEYS}
TOTAL_EPOCHS = 20
FT_LR = djf.DEFAULT_FT_LR  # 0.0005
WEIGHT_DECAY = djf.DEFAULT_WEIGHT_DECAY  # 0.0001
GRAD_CLIP = djf.DEFAULT_GRAD_CLIP  # 1.0
BATCH_SIZE = djf.DEFAULT_FT_BATCH_SIZE  # 20

# Source grid_v1 recipe constants for L=2..23 validation.
SOURCE_PRE_EPOCHS = djf.DEFAULT_PRE_EPOCHS  # 24
SOURCE_FT_EPOCHS = djf.DEFAULT_FT_EPOCHS  # 10
SOURCE_PRE_BATCH_SIZE = djf.DEFAULT_PRE_BATCH_SIZE  # 128
SOURCE_FT_BATCH_SIZE = djf.DEFAULT_FT_BATCH_SIZE  # 20
SOURCE_PRE_LR = djf.DEFAULT_PRE_LR  # 0.002
SOURCE_FT_LR = djf.DEFAULT_FT_LR  # 0.0005
SOURCE_N_EVAL = 34
SOURCE_N_TRAIN: Dict[str, int] = {"CMIP5": 2961, "SODA": 100}
SOURCE_DROPPED_ROWS: Dict[str, Any] = {"CMIP5": 0, "SODA": 0, "rule": "none"}
SOURCE_WEIGHTS_MANIFEST: Dict[str, str] = dict(djf.WEIGHT_FILENAMES)
SOURCE_CODE_FILES: Dict[str, str] = {
    "factorial.py": "models/factorial.py",
    "train_djf.py": "scripts/train_djf.py",
    "train_grid.py": "scripts/train_grid.py",
    "climate_indices.py": "indices/climate_indices.py",
}
CODE_FILES: Dict[str, str] = {
    "transfer_curve.py": "scripts/transfer_curve.py",
    "train_grid.py": "scripts/train_grid.py",
    "train_djf.py": "scripts/train_djf.py",
    "factorial.py": "models/factorial.py",
}

PRED_HEADER: Tuple[str, ...] = ("year", "truth") + CHECKPOINT_KEYS
PRED_FILENAMES: Dict[str, str] = {
    "train": "train_predictions.csv",
    "val": "val_predictions.csv",
}

# Summary lead bands (exact order) and paired contrasts (11 ordered pairs).
LEAD_BANDS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("2-6", tuple(range(2, 7))),
    ("7-12", tuple(range(7, 13))),
    ("13-18", tuple(range(13, 19))),
    ("19-23", tuple(range(19, 24))),
    ("13-23", tuple(range(13, 24))),
    ("2-23", tuple(range(2, 24))),
)
PAIRED_CONTRASTS: Tuple[Tuple[int, int, str], ...] = (
    (1, 0, "vs_0"),
    (3, 0, "vs_0"),
    (5, 0, "vs_0"),
    (10, 0, "net_10_minus_0"),
    (20, 0, "vs_0"),
    (0, 10, "vs_10"),
    (1, 10, "vs_10"),
    (3, 10, "vs_10"),
    (5, 10, "vs_10"),
    (20, 10, "post10_20_minus_10"),
    (10, 3, "mid_10_minus_3"),
)
KEY_CONTRAST_ROLES: Tuple[str, ...] = (
    "net_10_minus_0",
    "mid_10_minus_3",
    "post10_20_minus_10",
)

CELLS_HEADER: Tuple[str, ...] = (
    "lead", "month", "season", "epoch", "n_train",
    "train_rmse", "train_r", "n_val", "val_rmse", "val_r",
)
LEADS_HEADER: Tuple[str, ...] = (
    "lead", "epoch", "cells", "n_train",
    "train_rmse", "train_r", "n_val", "val_rmse", "val_r",
)
BANDS_HEADER: Tuple[str, ...] = (
    "band", "epoch", "cells", "n_train",
    "train_rmse", "train_r", "n_val", "val_rmse", "val_r",
)
PAIRED_BANDS_HEADER: Tuple[str, ...] = (
    "band", "epoch_a", "epoch_b", "contrast_role", "cells", "n_val",
    "block_years", "draws", "val_rmse_a", "val_rmse_b",
    "delta_val_rmse", "ci_low", "ci_high", "train_delta_rmse",
)
PAIRED_LEADS_HEADER: Tuple[str, ...] = (
    "lead", "epoch_a", "epoch_b", "contrast_role", "cells", "n_val",
    "block_years", "draws", "val_rmse_a", "val_rmse_b",
    "delta_val_rmse", "ci_low", "ci_high", "train_delta_rmse",
)
PUBLIC_TABLES: Tuple[str, ...] = (
    "cells.csv",
    "leads.csv",
    "bands.csv",
    "paired_bands.csv",
    "paired_leads.csv",
    "audit.json",
)

IGNORED_DIRS: Tuple[str, ...] = ("smoke", "logs")
TINY = 1e-12
TRUTH_TOL = 1e-6
METRIC_TOL = 1e-9
BOOTSTRAP_SEED = 20261225
DEFAULT_DRAWS = 10000
DEFAULT_BLOCK_YEARS = 3
CHUNK_DRAWS = 1000

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")

INTERPRETATION_CAVEATS: Tuple[str, ...] = (
    "Small validation sample: SODA temporal holdout contains n_val=23 target "
    "years (1950-1972) after a 3-year gap (1947-1949), limiting statistical "
    "power and widening confidence intervals.",
    "Overlapping seasonal targets: adjacent start months share 2 of 3 calendar "
    "months and consecutive years exhibit ENSO persistence; circular block "
    "bootstrap preserves short-range temporal dependence but remains an "
    "approximation.",
    "Multiple testing: all 95% confidence intervals across bands, leads, and "
    "epoch contrasts are pointwise without family-wise error or "
    "false-discovery correction.",
    "Diagnostic scope only: SODA validation curves diagnose fine-tuning "
    "overfitting behavior without accessing GODAS and must not be used for "
    "post-hoc epoch selection or overclaiming.",
)


# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------
def _np() -> Any:
    import numpy as np

    return np


# ---------------------------------------------------------------------------
# Pure helpers, task encoding, split checks, and cleanliness guards
# ---------------------------------------------------------------------------
def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(value: Any, target: float) -> bool:
    return _is_finite_num(value) and abs(float(value) - target) <= 1e-12


def _int_list_eq(value: Any, want: Sequence[int]) -> bool:
    return (
        isinstance(value, list)
        and len(value) == len(want)
        and all(_is_strict_int(x) for x in value)
        and value == list(want)
    )


def _hex64_dict_ok(value: Any, expected_keys: Sequence[str]) -> bool:
    return (
        isinstance(value, dict)
        and set(value.keys()) == set(expected_keys)
        and all(isinstance(v, str) and bool(_HEX64.match(v)) for v in value.values())
    )


def _sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _load_json_strict(path: Path) -> Any:
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant {token!r} in {Path(path).name}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)


def ensure_unarchived(path: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Reject paths inside the read-only results/ archive."""
    resolved = Path(path).expanduser().resolve()
    archive_root = (Path(repo_root) / "results").resolve()
    if resolved == archive_root or resolved.is_relative_to(archive_root):
        raise ValueError("results/ is a read-only archive. Choose a new directory under runs/.")
    return resolved


def check_json_clean(obj: Any, max_list: Optional[int] = N_VAL - 1) -> None:
    """Reject path-like strings and (optionally) lists longer than max_list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_json_clean(k, max_list)
            check_json_clean(v, max_list)
    elif isinstance(obj, (list, tuple)):
        if max_list is not None and len(obj) > max_list:
            raise ValueError(
                f"List of length {len(obj)} exceeds max_list={max_list} in JSON output"
            )
        for item in obj:
            check_json_clean(item, max_list)
    elif isinstance(obj, str) and _PATHLIKE.search(obj):
        raise ValueError(f"Path-like string detected in JSON output: {obj!r}")


def decode_formal_task(task_id: int) -> tg.GridTask:
    """Decode task_id in 36..827 (formal leads L=2..23 only); reject L=1 and non-ints."""
    if not _is_strict_int(task_id):
        raise ValueError(f"task_id must be a strict integer, got {task_id!r}")
    if not (MIN_TASK_ID <= task_id <= MAX_TASK_ID):
        raise ValueError(
            f"task_id must be in {MIN_TASK_ID}..{MAX_TASK_ID} (formal leads L=2..23), "
            f"got {task_id}"
        )
    task = tg.decode_task(task_id)
    if not (2 <= task.lead <= 23):
        raise ValueError(f"Lead 1 is excluded from transfer_curve; got lead={task.lead}")
    return task


def expected_formal_tasks() -> List[tg.GridTask]:
    """All 792 formal tasks (L=2..23, M=1..12, S in (42,43,44)) in task_id order."""
    return [
        decode_formal_task(tg.encode_task(lead, month, seed))
        for lead in FORMAL_LEADS
        for month in MONTHS_OF_YEAR
        for seed in SEEDS
    ]


def verify_split_no_overlap(lead: int, month: int) -> Dict[str, Any]:
    """Verify strict calendar separation between SODA train (1873..1946) and val (1950..1972)."""
    if not _is_strict_int(lead) or not (2 <= lead <= 23):
        raise ValueError(f"lead must be an integer in 2..23, got {lead!r}")
    if not _is_strict_int(month) or not (1 <= month <= 12):
        raise ValueError(f"month must be an integer in 1..12, got {month!r}")
    spec = tg.window_spec(lead, month)
    if spec["label_kind"] != "3mv" or spec["cross_year"] is not False:
        raise ValueError(f"Unexpected window_spec for L={lead}, M={month}: {spec!r}")

    # Absolute month index = year * 12 + (calendar_month - 1).
    # Latest train target across ALL 12 seasons is 1946 DJF -> ends Feb 1947.
    latest_train_target_all = TRAIN_YEARS[-1] * 12 + 11 + 2  # 1947*12 + 1 (Feb 1947)
    latest_train_target_cell = TRAIN_YEARS[-1] * 12 + (month - 1) + 2
    # Row r target year Y has record month 0 = Jan of (Y - 2).
    earliest_val_input = (VAL_YEARS[0] - 2) * 12 + spec["input_slice"][0]
    if earliest_val_input <= latest_train_target_all:
        raise ValueError(
            f"Temporal leakage detected for L={lead}, M={month}: "
            f"earliest_val_input={earliest_val_input} <= "
            f"latest_train_target_all={latest_train_target_all}"
        )
    if earliest_val_input <= latest_train_target_cell:
        raise ValueError(
            f"Temporal leakage detected for L={lead}, M={month}: "
            f"earliest_val_input={earliest_val_input} <= "
            f"latest_train_target_cell={latest_train_target_cell}"
        )
    return {
        "input_slice": spec["input_slice"],
        "earliest_val_input_ym": (earliest_val_input // 12, earliest_val_input % 12 + 1),
        "latest_train_target_all_ym": (
            latest_train_target_all // 12,
            latest_train_target_all % 12 + 1,
        ),
        "gap_months_after_all_train": earliest_val_input - latest_train_target_all,
    }


def compute_code_sha256(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    """Compute SHA-256 digests of the 4 transfer-curve source files."""
    root = Path(repo_root)
    return {
        name: sha256((root / rel).read_bytes()).hexdigest()
        for name, rel in CODE_FILES.items()
    }


# ---------------------------------------------------------------------------
# Strict source grid_v1 manifest & pre.pt validation / loading
# ---------------------------------------------------------------------------
def validate_source_manifest(info: Any, task: tg.GridTask) -> None:
    """Validate a source grid_v1 run.json manifest for formal lead L=2..23."""
    if not isinstance(info, dict):
        raise ValueError("Source run.json must be a JSON object")
    spec = tg.window_spec(task.lead, task.month)
    problems: List[str] = []

    def req(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    req(info.get("schema_version") == SOURCE_SCHEMA_VERSION, "schema_version must be grid_v1")
    req(info.get("status") == "completed", "status must be 'completed'")
    req(info.get("smoke") is False, "smoke must be false")
    if "synthetic" in info:
        req(info["synthetic"] is False, "synthetic must be false if present")
    if "error" in info:
        req(info["error"] is None, "error must be null if present")

    req(info.get("spatial") == SPATIAL, "spatial must be 'fno'")
    req(info.get("temporal") == TEMPORAL, "temporal must be 'transformer'")
    req(_is_strict_int(info.get("months")) and info.get("months") == MONTHS, "months must be 3")

    req(
        _is_strict_int(info.get("task_id")) and info.get("task_id") == task.task_id,
        f"task_id must be {task.task_id}",
    )
    req(
        _is_strict_int(info.get("lead")) and info.get("lead") == task.lead,
        f"lead must be {task.lead}",
    )
    req(
        _is_strict_int(info.get("month")) and info.get("month") == task.month,
        f"month must be {task.month}",
    )
    req(
        _is_strict_int(info.get("seed")) and info.get("seed") == task.seed,
        f"seed must be {task.seed}",
    )

    req(
        _int_list_eq(info.get("target_months"), spec["target_months"]),
        f"target_months must be {spec['target_months']}",
    )
    req(
        _int_list_eq(info.get("input_slice"), list(spec["input_slice"])),
        f"input_slice must be {list(spec['input_slice'])}",
    )
    req(info.get("label_kind") == "3mv", "label_kind must be '3mv'")
    req(info.get("train_label_source") == "archive_3mv", "train_label_source must be 'archive_3mv'")
    req(info.get("cross_year") is False, "cross_year must be false")

    n_train = info.get("n_train")
    req(
        isinstance(n_train, dict)
        and set(n_train.keys()) == set(SOURCE_N_TRAIN.keys())
        and all(_is_strict_int(n_train[k]) and n_train[k] == v for k, v in SOURCE_N_TRAIN.items()),
        f"n_train must be {SOURCE_N_TRAIN}",
    )

    dropped = info.get("dropped_rows")
    req(
        isinstance(dropped, dict)
        and set(dropped.keys()) == set(SOURCE_DROPPED_ROWS.keys())
        and _is_strict_int(dropped.get("CMIP5"))
        and dropped.get("CMIP5") == 0
        and _is_strict_int(dropped.get("SODA"))
        and dropped.get("SODA") == 0
        and dropped.get("rule") == "none",
        f"dropped_rows must be {SOURCE_DROPPED_ROWS}",
    )

    for key, want in (
        ("pre_epochs", SOURCE_PRE_EPOCHS),
        ("ft_epochs", SOURCE_FT_EPOCHS),
        ("pre_batch_size", SOURCE_PRE_BATCH_SIZE),
        ("ft_batch_size", SOURCE_FT_BATCH_SIZE),
        ("n_eval", SOURCE_N_EVAL),
        ("parameters", N_PARAMS),
    ):
        req(
            _is_strict_int(info.get(key)) and info.get(key) == want,
            f"{key} must be {want}",
        )

    for key, want in (
        ("pre_lr", SOURCE_PRE_LR),
        ("ft_lr", SOURCE_FT_LR),
        ("weight_decay", WEIGHT_DECAY),
        ("grad_clip", GRAD_CLIP),
    ):
        req(_close(info.get(key), want), f"{key} must be {want}")

    req(info.get("weights_saved_before_eval") is True, "weights_saved_before_eval must be true")
    req(info.get("weights") == SOURCE_WEIGHTS_MANIFEST, "weights manifest mismatch")
    req(
        _hex64_dict_ok(info.get("code_sha256"), tuple(SOURCE_CODE_FILES.keys())),
        "code_sha256 must contain 4 valid 64-char hex digests",
    )

    train_mse = info.get("train_mse")
    expected_lengths = {
        "pre": SOURCE_PRE_EPOCHS,
        "post": SOURCE_FT_EPOCHS,
        "scratch": SOURCE_FT_EPOCHS,
    }
    mse_ok = (
        isinstance(train_mse, dict)
        and set(train_mse.keys()) == set(expected_lengths.keys())
        and all(
            isinstance(train_mse[stage], list)
            and len(train_mse[stage]) == exp_len
            and all(_is_finite_num(v) and float(v) >= 0.0 for v in train_mse[stage])
            for stage, exp_len in expected_lengths.items()
        )
    )
    req(mse_ok, "train_mse must have pre(24)/post(10)/scratch(10) finite non-negative lists")

    if problems:
        raise ValueError("; ".join(problems))


def validate_source_run(
    source_runs_root: Path,
    task: tg.GridTask,
) -> Tuple[Dict[str, Any], Path, str, str]:
    """Validate source grid_v1 run directory and return (info, pre_pt_path, run_sha, pre_sha)."""
    run_name = tg.run_dir_name(task)
    src_dir = Path(source_runs_root) / run_name
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source run directory missing: {run_name}")
    if (src_dir / "failed.json").exists():
        raise ValueError(f"Source run has failed.json present: {run_name}")
    run_json_path = src_dir / "run.json"
    pre_pt_path = src_dir / "pre.pt"
    if not run_json_path.is_file() or run_json_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Source run.json missing or empty: {run_name}")
    if not pre_pt_path.is_file() or pre_pt_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Source pre.pt missing or empty: {run_name}")
    info = _load_json_strict(run_json_path)
    validate_source_manifest(info, task)
    return info, pre_pt_path, _sha256_file(run_json_path), _sha256_file(pre_pt_path)


def _tensor_all_finite(tensor: Any) -> bool:
    import torch

    if tensor.is_complex():
        return bool(
            torch.isfinite(tensor.real).all().item()
            and torch.isfinite(tensor.imag).all().item()
        )
    return bool(torch.isfinite(tensor).all().item())


def load_pretrained_model(pre_pt_path: Path, repo_root: Path = REPO_ROOT) -> Tuple[Any, int]:
    """Build FNO+Transformer(months=3), strictly load pre.pt with weights_only=True."""
    import torch

    root_str = str(Path(repo_root))
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from models.factorial import SeasonalForecaster, count_parameters

    pre_pt_path = Path(pre_pt_path)
    if not pre_pt_path.is_file() or pre_pt_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Pretrained weights missing or empty: {pre_pt_path.name}")

    model = SeasonalForecaster(SPATIAL, TEMPORAL, months=MONTHS)
    n_params = int(count_parameters(model, real_equivalent=True))
    if n_params != N_PARAMS:
        raise ValueError(f"Expected {N_PARAMS} parameters, got {n_params}")

    state_dict = torch.load(str(pre_pt_path), map_location="cpu", weights_only=True)
    if not isinstance(state_dict, Mapping):
        raise ValueError("Loaded pre.pt payload is not a state_dict mapping")
    model.load_state_dict(state_dict, strict=True)

    for name, param in model.named_parameters():
        if not _tensor_all_finite(param):
            raise ValueError(f"Non-finite parameter tensor loaded from pre.pt: {name}")
    for name, buf in model.named_buffers():
        if buf.is_floating_point() or buf.is_complex():
            if not _tensor_all_finite(buf):
                raise ValueError(f"Non-finite buffer tensor loaded from pre.pt: {name}")
    return model, n_params


# ---------------------------------------------------------------------------
# SODA NetCDF I/O (strictly SODA only — never opens or references GODAS)
# ---------------------------------------------------------------------------
def _checked_array(arr: Any, what: str) -> Any:
    np = _np()
    if not bool(np.isfinite(arr).all()) or float(np.max(np.abs(arr))) > MAX_ABS:
        raise ValueError(f"Non-finite or out-of-range values in {what}")
    return arr


def _check_nonzero_variance(arr: Any, what: str) -> None:
    np = _np()
    vals = np.asarray(arr, dtype=np.float64)
    if float(np.std(vals, ddof=0)) <= TINY:
        raise ValueError(f"Zero-variance {what}")


def read_soda_labels(data_dir: Path) -> Tuple[Any, Any]:
    """Read SODA 3-month seasonal labels -> (train[12, 74], val[12, 23]) float64.

    Note: variable 'pr' in SODA.label.12mon.1873_1972.nc is the archived
    Niño3.4 3-month seasonal label, NOT precipitation.
    """
    np = _np()
    from scipy.io import netcdf_file

    label_path = Path(data_dir) / SODA_LABEL_FILE
    with netcdf_file(str(label_path), mmap=True) as ds:
        lev = np.array(ds.variables["lev"].data, copy=True)
        if not bool(np.array_equal(lev, np.arange(1, 13))):
            raise ValueError(f"Unexpected lev coordinates in {label_path.name}")
        var = ds.variables["pr"]
        if var.shape != (SODA_ROWS, 12, 1, 1):
            raise ValueError(f"Unexpected label shape in {label_path.name}: {var.shape}")
        y_all = np.array(var.data[:, :, 0, 0], dtype=np.float64, copy=True)
        del var
    _checked_array(y_all, label_path.name)
    train_labels = np.ascontiguousarray(y_all[list(TRAIN_ROWS), :].T, dtype=np.float64)
    val_labels = np.ascontiguousarray(y_all[list(VAL_ROWS), :].T, dtype=np.float64)
    for k in range(N_START_MONTHS):
        _check_nonzero_variance(train_labels[k], f"SODA train labels month {k + 1}")
        _check_nonzero_variance(val_labels[k], f"SODA val labels month {k + 1}")
    return train_labels, val_labels


def load_soda_split(
    data_dir: Path,
    task: tg.GridTask,
) -> Tuple[Tuple[Any, Any, int], Tuple[Any, Any, int]]:
    """Load zero-leakage SODA train (n=74) and val (n=23) tensors for one formal task."""
    np = _np()
    from scipy.io import netcdf_file
    import torch

    verify_split_no_overlap(task.lead, task.month)
    spec = tg.window_spec(task.lead, task.month)
    months = np.arange(*spec["input_slice"], dtype=np.int64)
    train_idx = np.asarray(TRAIN_ROWS, dtype=np.int64)
    val_idx = np.asarray(VAL_ROWS, dtype=np.int64)

    data_path = Path(data_dir)
    input_path = data_path / SODA_INPUT_FILE
    with netcdf_file(str(input_path), mmap=True) as ds:
        axes = {k: np.array(ds.variables[k].data, copy=True) for k in ("lev", "lat", "lon")}
        for key, want in (
            ("lev", np.arange(1, RECORD_MONTHS + 1)),
            ("lat", np.arange(-55, 61, 5)),
            ("lon", np.arange(0, 360, 5)),
        ):
            if not bool(np.array_equal(axes[key], want)):
                raise ValueError(f"Unexpected {key} coordinates in {input_path.name}")
        x_train = np.empty((N_TRAIN, MONTHS, 2, 24, 72), dtype=np.float32)
        x_val = np.empty((N_VAL, MONTHS, 2, 24, 72), dtype=np.float32)
        for ch_idx, key in enumerate(SODA_CHANNELS):
            var = ds.variables[key]
            if var.shape != (SODA_ROWS, RECORD_MONTHS, 24, 72):
                raise ValueError(
                    f"Unexpected shape for {key} in {input_path.name}: {var.shape}"
                )
            x_train[:, :, ch_idx] = var.data[train_idx[:, None], months[None, :]]
            x_val[:, :, ch_idx] = var.data[val_idx[:, None], months[None, :]]
        del var

    _checked_array(x_train, f"SODA train inputs ({input_path.name})")
    _checked_array(x_val, f"SODA val inputs ({input_path.name})")

    label_path = data_path / SODA_LABEL_FILE
    with netcdf_file(str(label_path), mmap=True) as ds:
        lev = np.array(ds.variables["lev"].data, copy=True)
        if not bool(np.array_equal(lev, np.arange(1, 13))):
            raise ValueError(f"Unexpected lev coordinates in {label_path.name}")
        var = ds.variables["pr"]
        if var.shape != (SODA_ROWS, 12, 1, 1):
            raise ValueError(f"Unexpected label shape in {label_path.name}: {var.shape}")
        col = spec["label_column"]
        y_train = np.array(var.data[train_idx, col, 0, 0], dtype=np.float32, copy=True)
        y_val = np.array(var.data[val_idx, col, 0, 0], dtype=np.float32, copy=True)
        del var

    _checked_array(y_train, f"SODA train labels ({label_path.name})")
    _checked_array(y_val, f"SODA val labels ({label_path.name})")
    _check_nonzero_variance(y_train, "SODA train truth")
    _check_nonzero_variance(y_val, "SODA val truth")

    return (
        (torch.from_numpy(x_train), torch.from_numpy(y_train), N_TRAIN),
        (torch.from_numpy(x_val), torch.from_numpy(y_val), N_VAL),
    )


# ---------------------------------------------------------------------------
# Metrics, atomic I/O, and training/checkpointing
# ---------------------------------------------------------------------------
def compute_rmse_and_r_1d(
    pred: Sequence[float],
    truth: Sequence[float],
) -> Tuple[float, Optional[float]]:
    """Compute float64 ddof=0 RMSE and Pearson r (None if forecast std <= TINY)."""
    np = _np()
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if p.ndim != 1 or p.shape != t.shape or p.size == 0:
        raise ValueError(f"Expected matching 1-D non-empty vectors, got {p.shape}, {t.shape}")
    if not bool(np.isfinite(p).all()) or not bool(np.isfinite(t).all()):
        raise ValueError("Non-finite values in metric computation")
    err = p - t
    rmse = float(math.sqrt(float(np.mean(err * err))))
    pd = p - float(np.mean(p))
    td = t - float(np.mean(t))
    sp = float(math.sqrt(float(np.mean(pd * pd))))
    st = float(math.sqrt(float(np.mean(td * td))))
    if st <= TINY:
        raise ValueError("Zero-variance truth")
    r_val: Optional[float] = float(np.mean(pd * td) / (sp * st)) if sp > TINY else None
    if not math.isfinite(rmse) or (r_val is not None and not math.isfinite(r_val)):
        raise ValueError("Non-finite metric result")
    return rmse, r_val


def compute_rmse_and_r_nd(pred: Any, truth: Any) -> Tuple[Any, Any]:
    """Vectorized float64 ddof=0 RMSE and Pearson r along the last axis.

    r is NaN where forecast std <= TINY; zero-variance truth raises ValueError.
    """
    np = _np()
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    err = p - t
    rmse = np.sqrt(np.mean(err * err, axis=-1))
    pd = p - np.mean(p, axis=-1, keepdims=True)
    td = t - np.mean(t, axis=-1, keepdims=True)
    sp = np.sqrt(np.mean(pd * pd, axis=-1))
    st = np.sqrt(np.mean(td * td, axis=-1))
    if bool(np.any(st <= TINY)):
        raise ValueError("Zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sp > TINY, np.mean(pd * td, axis=-1) / (sp * st), np.nan)
    return rmse, r


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 LF text via a sibling .tmp file."""
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_save_state_dict(path: Path, state_dict: Mapping[str, Any]) -> str:
    """Atomically save a PyTorch state_dict, verify non-empty, and return SHA-256."""
    import torch

    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            torch.save(state_dict, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    if not path.is_file() or path.stat().st_size <= 0:
        raise IOError(f"Saved weight snapshot is missing or empty: {path.name}")
    return _sha256_file(path)


def atomic_write_curve_predictions_csv(
    path: Path,
    expected_years: Sequence[int],
    truth: Sequence[float],
    preds_by_ckpt: Mapping[str, Sequence[float]],
) -> str:
    """Validate and atomically write train_predictions.csv or val_predictions.csv."""
    years = [int(y) for y in expected_years]
    n_rows = len(years)
    if len(truth) != n_rows:
        raise ValueError(f"Expected {n_rows} truth values, got {len(truth)}")
    for ck in CHECKPOINT_KEYS:
        if ck not in preds_by_ckpt:
            raise ValueError(f"Missing predictions for checkpoint {ck!r}")
        if len(preds_by_ckpt[ck]) != n_rows:
            raise ValueError(
                f"Expected {n_rows} predictions for {ck!r}, got {len(preds_by_ckpt[ck])}"
            )

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(PRED_HEADER))
    for i, year in enumerate(years):
        vals = [float(truth[i])] + [float(preds_by_ckpt[ck][i]) for ck in CHECKPOINT_KEYS]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite value in {path.name} at year {year}")
        writer.writerow([str(year)] + [repr(v) for v in vals])
    text = buf.getvalue()
    if _PATHLIKE.search(text):
        raise ValueError(f"Path-like string detected in {path.name}")
    atomic_write_text(path, text)
    return _sha256_file(path)


def read_curve_predictions_csv(path: Path, expected_years: Sequence[int]) -> Dict[str, Any]:
    """Read and strictly validate train_predictions.csv or val_predictions.csv."""
    np = _np()
    exp_years = [int(y) for y in expected_years]
    n_rows = len(exp_years)
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows or rows[0] != list(PRED_HEADER):
        raise ValueError(f"{Path(path).name} header must be {','.join(PRED_HEADER)}")
    body = rows[1:]
    if len(body) != n_rows:
        raise ValueError(f"{Path(path).name} must have {n_rows} rows, got {len(body)}")
    cols: Dict[str, List[float]] = {col: [] for col in PRED_HEADER[1:]}
    for i, row in enumerate(body):
        if len(row) != len(PRED_HEADER):
            raise ValueError(f"Malformed row {i + 2} in {Path(path).name}")
        if not (row[0].isascii() and row[0].isdigit() and int(row[0]) == exp_years[i]):
            raise ValueError(
                f"Expected year {exp_years[i]} at row {i + 2} of {Path(path).name}, got {row[0]!r}"
            )
        for col, raw in zip(PRED_HEADER[1:], row[1:]):
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite {col} at row {i + 2} of {Path(path).name}")
            cols[col].append(val)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def configure_runtime(threads: int, seed: int) -> None:
    """Configure deterministic single-process CPU PyTorch runtime."""
    import torch

    torch.set_num_threads(int(threads))
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(seed))


def get_versions() -> Dict[str, str]:
    import numpy as np
    import scipy
    import torch

    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
    }


def predict_dataset(model: Any, dataset: Tuple[Any, Any, int], batch_size: int = BATCH_SIZE) -> List[float]:
    """Evaluate model in eval + inference_mode over dataset without touching grads."""
    import torch

    x, _, n_rows = dataset
    if int(len(x)) != n_rows or n_rows <= 0:
        raise ValueError(f"Invalid dataset size for prediction: {n_rows}")
    model.eval()
    outputs: List[float] = []
    with torch.inference_mode():
        for batch_idx in torch.arange(n_rows).split(int(batch_size)):
            xb = x[batch_idx]
            bs = int(len(batch_idx))
            pred = model(xb)
            if pred.ndim != 1 or tuple(pred.shape) != (bs,):
                raise ValueError(
                    f"Eval output shape mismatch: expected ({bs},), got {tuple(pred.shape)}"
                )
            if not bool(torch.isfinite(pred).all().item()):
                raise FloatingPointError("Non-finite prediction during SODA evaluation")
            outputs.extend(float(v) for v in pred.detach().cpu().tolist())
    if len(outputs) != n_rows or not all(math.isfinite(v) for v in outputs):
        raise FloatingPointError("Invalid or non-finite prediction vector")
    return outputs


def extract_truth_list(dataset: Tuple[Any, Any, int]) -> List[float]:
    _, y, n_rows = dataset
    vals = [float(v) for v in y.detach().cpu().tolist()]
    if len(vals) != n_rows or not all(math.isfinite(v) for v in vals):
        raise ValueError("Invalid or non-finite truth labels")
    return vals


def fit_and_checkpoint_trajectory(
    model: Any,
    train_data: Tuple[Any, Any, int],
    val_data: Tuple[Any, Any, int],
    run_dir: Path,
    order_seed: int,
    checkpoints: Sequence[int] = CHECKPOINTS,
    total_epochs: int = TOTAL_EPOCHS,
    lr: float = FT_LR,
    weight_decay: float = WEIGHT_DECAY,
    grad_clip: float = GRAD_CLIP,
    batch_size: int = BATCH_SIZE,
) -> Tuple[List[float], Dict[str, List[float]], Dict[str, List[float]], Dict[str, str]]:
    """Run one continuous fine-tuning trajectory and snapshot/evaluate at checkpoints.

    Saving and evaluating at checkpoints never perturbs the optimizer, model
    weights, training mode, or RNG state.
    """
    import torch
    from torch import nn
    import torch.nn.functional as F

    x_train, y_train, n_train = train_data
    if int(len(x_train)) != n_train or int(len(y_train)) != n_train or n_train <= 0:
        raise ValueError(f"Invalid train dataset size: {n_train}")

    ckpt_set = set(int(ep) for ep in checkpoints)
    train_preds: Dict[str, List[float]] = {}
    val_preds: Dict[str, List[float]] = {}
    weights_sha256: Dict[str, str] = {}

    def _snapshot(epoch_num: int) -> None:
        ck = f"ep{epoch_num:02d}"
        fname = f"{ck}.pt"
        rng_state = torch.get_rng_state()
        try:
            model.eval()
            train_preds[ck] = predict_dataset(model, train_data, batch_size=batch_size)
            val_preds[ck] = predict_dataset(model, val_data, batch_size=batch_size)
            weights_sha256[fname] = atomic_save_state_dict(
                run_dir / fname, model.state_dict()
            )
        finally:
            torch.set_rng_state(rng_state)

    if 0 in ckpt_set:
        _snapshot(0)

    # Exact alignment with train_djf.TorchBackend.fit_stage.
    torch.manual_seed(int(order_seed))
    generator = torch.Generator().manual_seed(int(order_seed))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    train_mse: List[float] = []

    for epoch in range(1, int(total_epochs) + 1):
        model.train()
        order = torch.randperm(n_train, generator=generator)
        total_sq_err = 0.0
        seen = 0
        for batch_idx in order.split(int(batch_size)):
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]
            bs = int(len(batch_idx))
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            if pred.ndim != 1 or tuple(pred.shape) != (bs,):
                raise ValueError(
                    f"Model output shape mismatch at epoch {epoch}: "
                    f"expected ({bs},), got {tuple(pred.shape)}"
                )
            if not bool(torch.isfinite(pred).all().item()):
                raise FloatingPointError(f"Non-finite model output at epoch {epoch}")
            loss = F.mse_loss(pred, yb)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), float(grad_clip), error_if_nonfinite=True
            )
            optimizer.step()
            total_sq_err += float(loss.item()) * bs
            seen += bs

        epoch_mse = total_sq_err / float(seen)
        if not math.isfinite(epoch_mse) or epoch_mse < 0.0:
            raise FloatingPointError(f"Invalid epoch MSE at epoch {epoch}: {epoch_mse!r}")
        train_mse.append(epoch_mse)

        if epoch in ckpt_set:
            _snapshot(epoch)

    model.eval()
    model.requires_grad_(False)
    return train_mse, train_preds, val_preds, weights_sha256


def _cleanup_tmp_files(run_dir: Path) -> None:
    if not run_dir.is_dir():
        return
    for entry in run_dir.iterdir():
        if entry.is_file() and entry.name.endswith(".tmp"):
            try:
                entry.unlink()
            except OSError:
                pass


def _write_failed(
    run_dir: Path,
    task: tg.GridTask,
    exc: BaseException,
    elapsed_total: float,
) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "godas_accessed": False,
        "elapsed_seconds": {"total": float(elapsed_total)},
        "error": f"{type(exc).__name__}: {exc}",
    }
    try:
        djf.atomic_write_json(run_dir / "failed.json", payload)
    except Exception:
        pass


def run_task(
    task_id: int,
    runs_root: Path,
    data_dir: Path,
    out_root: Path,
    threads: int = 1,
    repo_root: Path = REPO_ROOT,
    soda_loader: Optional[Any] = None,
    model_loader: Optional[Any] = None,
    runtime_configurer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute one SODA fine-tuning trajectory task (L=2..23). Never overwrites."""
    task = decode_formal_task(task_id)
    if not _is_strict_int(threads) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    verify_split_no_overlap(task.lead, task.month)
    out_root_resolved = ensure_unarchived(Path(out_root), repo_root=repo_root)
    run_name = tg.run_dir_name(task)
    run_dir = out_root_resolved / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    t_total = time.perf_counter()
    try:
        spec = tg.window_spec(task.lead, task.month)
        code_hashes = compute_code_sha256(Path(repo_root))

        t_load = time.perf_counter()
        src_info, pre_pt_path, src_run_sha, src_pre_sha = validate_source_run(
            Path(runs_root), task
        )
        cfg_fn = configure_runtime if runtime_configurer is None else runtime_configurer
        cfg_fn(int(threads), task.seed)

        load_model_fn = (
            (lambda p: load_pretrained_model(p, repo_root=repo_root))
            if model_loader is None
            else model_loader
        )
        model, n_params = load_model_fn(pre_pt_path)
        if not _is_strict_int(n_params) or n_params != N_PARAMS:
            raise ValueError(f"Expected {N_PARAMS} parameters, got {n_params!r}")

        load_soda_fn = load_soda_split if soda_loader is None else soda_loader
        train_data, val_data = load_soda_fn(Path(data_dir), task)
        if int(train_data[2]) != N_TRAIN or int(val_data[2]) != N_VAL:
            raise ValueError(
                f"Unexpected SODA split sizes: train={train_data[2]}, val={val_data[2]}"
            )
        train_truth = extract_truth_list(train_data)
        val_truth = extract_truth_list(val_data)
        _check_nonzero_variance(train_truth, "SODA train truth")
        _check_nonzero_variance(val_truth, "SODA val truth")
        elapsed_load = time.perf_counter() - t_load

        t_train = time.perf_counter()
        order_seed = task.seed + 1
        train_mse, train_preds, val_preds, weights_sha256 = fit_and_checkpoint_trajectory(
            model=model,
            train_data=train_data,
            val_data=val_data,
            run_dir=run_dir,
            order_seed=order_seed,
            checkpoints=CHECKPOINTS,
            total_epochs=TOTAL_EPOCHS,
            lr=FT_LR,
            weight_decay=WEIGHT_DECAY,
            grad_clip=GRAD_CLIP,
            batch_size=BATCH_SIZE,
        )
        elapsed_train_eval = time.perf_counter() - t_train

        train_csv_sha = atomic_write_curve_predictions_csv(
            run_dir / PRED_FILENAMES["train"], TRAIN_YEARS, train_truth, train_preds
        )
        val_csv_sha = atomic_write_curve_predictions_csv(
            run_dir / PRED_FILENAMES["val"], VAL_YEARS, val_truth, val_preds
        )

        checkpoint_metrics: Dict[str, Dict[str, Optional[float]]] = {}
        for ck in CHECKPOINT_KEYS:
            tr_rmse, tr_r = compute_rmse_and_r_1d(train_preds[ck], train_truth)
            va_rmse, va_r = compute_rmse_and_r_1d(val_preds[ck], val_truth)
            checkpoint_metrics[ck] = {
                "train_rmse": tr_rmse,
                "train_r": tr_r,
                "val_rmse": va_rmse,
                "val_r": va_r,
            }

        record: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "completed",
            "task_id": task.task_id,
            "lead": task.lead,
            "month": task.month,
            "seed": task.seed,
            "spatial": SPATIAL,
            "temporal": TEMPORAL,
            "months": MONTHS,
            "target_months": list(spec["target_months"]),
            "input_slice": list(spec["input_slice"]),
            "label_kind": "3mv",
            "split": {
                "train_years": list(SPLIT_SPEC["train_years"]),
                "gap_years": list(SPLIT_SPEC["gap_years"]),
                "val_years": list(SPLIT_SPEC["val_years"]),
                "n_train": N_TRAIN,
                "n_gap": N_GAP,
                "n_val": N_VAL,
            },
            "godas_accessed": False,
            "checkpoints": list(CHECKPOINTS),
            "total_epochs": TOTAL_EPOCHS,
            "lr": FT_LR,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "batch_size": BATCH_SIZE,
            "order_seed": order_seed,
            "parameters": N_PARAMS,
            "threads": int(threads),
            "source_pre": {
                "run_dir": run_name,
                "schema_version": SOURCE_SCHEMA_VERSION,
                "run_json_sha256": src_run_sha,
                "pre_pt_sha256": src_pre_sha,
                "code_sha256": dict(src_info["code_sha256"]),
            },
            "train_mse": train_mse,
            "checkpoint_metrics": checkpoint_metrics,
            "weights": dict(WEIGHT_FILENAMES),
            "weights_sha256": dict(weights_sha256),
            "predictions": dict(PRED_FILENAMES),
            "predictions_sha256": {
                PRED_FILENAMES["train"]: train_csv_sha,
                PRED_FILENAMES["val"]: val_csv_sha,
            },
            "code_sha256": code_hashes,
            "versions": get_versions(),
            "elapsed_seconds": {
                "load": float(elapsed_load),
                "train_eval": float(elapsed_train_eval),
                "total": float(time.perf_counter() - t_total),
            },
            "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
            "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
        }
        check_json_clean(record, max_list=N_VAL - 1)
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        _cleanup_tmp_files(run_dir)
        _write_failed(run_dir, task, exc, time.perf_counter() - t_total)
        raise


# ---------------------------------------------------------------------------
# --summarize: strict validation, 3-seed ensemble, fast frequency bootstrap
# ---------------------------------------------------------------------------
def validate_curve_manifest(info: Any, task: tg.GridTask) -> None:
    """Strictly validate one transfer_curve_v1 run.json manifest."""
    if not isinstance(info, dict):
        raise ValueError("run.json must be a JSON object")
    spec = tg.window_spec(task.lead, task.month)
    run_name = tg.run_dir_name(task)
    problems: List[str] = []

    def req(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    req(info.get("schema_version") == SCHEMA_VERSION, f"schema_version must be {SCHEMA_VERSION}")
    req(info.get("status") == "completed", "status must be 'completed'")
    if "error" in info:
        req(info["error"] is None, "error must be null if present")
    req(info.get("godas_accessed") is False, "godas_accessed must be false")
    req(info.get("spatial") == SPATIAL, "spatial must be 'fno'")
    req(info.get("temporal") == TEMPORAL, "temporal must be 'transformer'")
    req(_is_strict_int(info.get("months")) and info.get("months") == MONTHS, "months must be 3")
    req(
        _is_strict_int(info.get("threads")) and info.get("threads") >= 1,
        "threads must be a positive integer",
    )

    for key, want in (
        ("task_id", task.task_id),
        ("lead", task.lead),
        ("month", task.month),
        ("seed", task.seed),
        ("total_epochs", TOTAL_EPOCHS),
        ("batch_size", BATCH_SIZE),
        ("order_seed", task.seed + 1),
        ("parameters", N_PARAMS),
    ):
        req(_is_strict_int(info.get(key)) and info.get(key) == want, f"{key} must be {want}")

    req(
        _int_list_eq(info.get("target_months"), spec["target_months"]),
        f"target_months must be {spec['target_months']}",
    )
    req(
        _int_list_eq(info.get("input_slice"), list(spec["input_slice"])),
        f"input_slice must be {list(spec['input_slice'])}",
    )
    req(info.get("label_kind") == "3mv", "label_kind must be '3mv'")
    req(_int_list_eq(info.get("checkpoints"), CHECKPOINTS), f"checkpoints must be {list(CHECKPOINTS)}")

    for key, want in (
        ("lr", FT_LR),
        ("weight_decay", WEIGHT_DECAY),
        ("grad_clip", GRAD_CLIP),
    ):
        req(_close(info.get(key), want), f"{key} must be {want}")

    split = info.get("split")
    split_ok = (
        isinstance(split, dict)
        and set(split.keys()) == set(SPLIT_SPEC.keys())
        and _int_list_eq(split.get("train_years"), SPLIT_SPEC["train_years"])
        and _int_list_eq(split.get("gap_years"), SPLIT_SPEC["gap_years"])
        and _int_list_eq(split.get("val_years"), SPLIT_SPEC["val_years"])
        and _is_strict_int(split.get("n_train"))
        and split.get("n_train") == N_TRAIN
        and _is_strict_int(split.get("n_gap"))
        and split.get("n_gap") == N_GAP
        and _is_strict_int(split.get("n_val"))
        and split.get("n_val") == N_VAL
    )
    req(split_ok, f"split must match {SPLIT_SPEC}")

    train_mse = info.get("train_mse")
    req(
        isinstance(train_mse, list)
        and len(train_mse) == TOTAL_EPOCHS
        and all(_is_finite_num(v) and float(v) >= 0.0 for v in train_mse),
        f"train_mse must be a list of {TOTAL_EPOCHS} finite non-negative numbers",
    )

    req(info.get("weights") == WEIGHT_FILENAMES, "weights manifest mismatch")
    req(
        _hex64_dict_ok(info.get("weights_sha256"), tuple(WEIGHT_FILENAMES.values())),
        "weights_sha256 must contain 6 valid 64-char hex digests",
    )
    req(info.get("predictions") == PRED_FILENAMES, "predictions manifest mismatch")
    req(
        _hex64_dict_ok(info.get("predictions_sha256"), tuple(PRED_FILENAMES.values())),
        "predictions_sha256 must contain 2 valid 64-char hex digests",
    )
    req(
        _hex64_dict_ok(info.get("code_sha256"), tuple(CODE_FILES.keys())),
        "code_sha256 must contain 4 valid 64-char hex digests",
    )

    src_pre = info.get("source_pre")
    src_ok = (
        isinstance(src_pre, dict)
        and src_pre.get("run_dir") == run_name
        and not _PATHLIKE.search(str(src_pre.get("run_dir", "")))
        and src_pre.get("schema_version") == SOURCE_SCHEMA_VERSION
        and isinstance(src_pre.get("run_json_sha256"), str)
        and bool(_HEX64.match(src_pre["run_json_sha256"]))
        and isinstance(src_pre.get("pre_pt_sha256"), str)
        and bool(_HEX64.match(src_pre["pre_pt_sha256"]))
        and _hex64_dict_ok(src_pre.get("code_sha256"), tuple(SOURCE_CODE_FILES.keys()))
    )
    req(src_ok, "source_pre metadata invalid")

    cm = info.get("checkpoint_metrics")
    cm_ok = isinstance(cm, dict) and set(cm.keys()) == set(CHECKPOINT_KEYS)
    if cm_ok:
        for ck in CHECKPOINT_KEYS:
            entry = cm[ck]
            if not isinstance(entry, dict) or set(entry.keys()) != {
                "train_rmse", "train_r", "val_rmse", "val_r",
            }:
                cm_ok = False
                break
            for rmse_k in ("train_rmse", "val_rmse"):
                if not (_is_finite_num(entry[rmse_k]) and float(entry[rmse_k]) >= 0.0):
                    cm_ok = False
                    break
            for r_k in ("train_r", "val_r"):
                rv = entry[r_k]
                if rv is not None and not (_is_finite_num(rv) and abs(float(rv)) <= 1.0 + 1e-9):
                    cm_ok = False
                    break
            if not cm_ok:
                break
    req(cm_ok, "checkpoint_metrics invalid")

    if problems:
        raise ValueError("; ".join(problems))


def check_curve_listing(runs_root: Path, tasks: Sequence[tg.GridTask]) -> None:
    """Verify runs_root contains exactly the 792 L02..L23 directories (+ smoke/logs)."""
    runs_root = Path(runs_root)
    if not runs_root.is_dir():
        raise FileNotFoundError(f"runs-root is not a directory: {runs_root}")
    want = {tg.run_dir_name(t) for t in tasks}
    have = {
        p.name
        for p in runs_root.iterdir()
        if not (p.name in IGNORED_DIRS and p.is_dir())
    }
    missing = sorted(want - have)
    extra = sorted(have - want)
    if missing or extra:
        raise ValueError(
            f"runs-root mismatch: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )
    for name in sorted(want):
        if not (runs_root / name).is_dir():
            raise ValueError(f"{name} is not a directory")


def _load_and_validate_one_curve_run(
    run_dir: Path,
    task: tg.GridTask,
    source_runs_root: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Tuple[str, str, str]]:
    if (run_dir / "failed.json").exists():
        raise ValueError("failed.json present")
    run_json = run_dir / "run.json"
    if not run_json.is_file() or run_json.stat().st_size <= 0:
        raise ValueError("run.json missing or empty")
    info = _load_json_strict(run_json)
    validate_curve_manifest(info, task)

    for fname in WEIGHT_FILENAMES.values():
        wpath = run_dir / fname
        if not wpath.is_file() or wpath.stat().st_size <= 0:
            raise ValueError(f"missing or empty weight file {fname}")
        actual_sha = _sha256_file(wpath)
        if actual_sha != info["weights_sha256"][fname]:
            raise ValueError(f"weight SHA-256 mismatch for {fname}")

    train_path = run_dir / PRED_FILENAMES["train"]
    val_path = run_dir / PRED_FILENAMES["val"]
    for fname, ppath in ((PRED_FILENAMES["train"], train_path), (PRED_FILENAMES["val"], val_path)):
        if not ppath.is_file() or ppath.stat().st_size <= 0:
            raise ValueError(f"missing or empty prediction file {fname}")
        actual_sha = _sha256_file(ppath)
        if actual_sha != info["predictions_sha256"][fname]:
            raise ValueError(f"prediction SHA-256 mismatch for {fname}")

    train_pred = read_curve_predictions_csv(train_path, TRAIN_YEARS)
    val_pred = read_curve_predictions_csv(val_path, VAL_YEARS)

    # Cross-check recorded checkpoint_metrics against prediction CSVs.
    cm = info["checkpoint_metrics"]
    for ck in CHECKPOINT_KEYS:
        tr_rmse, tr_r = compute_rmse_and_r_1d(train_pred[ck], train_pred["truth"])
        va_rmse, va_r = compute_rmse_and_r_1d(val_pred[ck], val_pred["truth"])
        rec = cm[ck]
        if abs(tr_rmse - float(rec["train_rmse"])) > METRIC_TOL:
            raise ValueError(f"checkpoint_metrics {ck} train_rmse mismatch")
        if abs(va_rmse - float(rec["val_rmse"])) > METRIC_TOL:
            raise ValueError(f"checkpoint_metrics {ck} val_rmse mismatch")
        for label, computed_r, stored_r in (
            ("train_r", tr_r, rec["train_r"]),
            ("val_r", va_r, rec["val_r"]),
        ):
            if (computed_r is None) != (stored_r is None):
                raise ValueError(f"checkpoint_metrics {ck} {label} nullability mismatch")
            if computed_r is not None and abs(computed_r - float(stored_r)) > METRIC_TOL:
                raise ValueError(f"checkpoint_metrics {ck} {label} mismatch")

    if source_runs_root is not None:
        src_dir = Path(source_runs_root) / tg.run_dir_name(task)
        if not src_dir.is_dir():
            raise ValueError("source pre directory missing in --runs-root")
        if (src_dir / "failed.json").exists():
            raise ValueError("source pre directory contains failed.json")
        src_run = src_dir / "run.json"
        src_pre = src_dir / "pre.pt"
        if not src_run.is_file() or src_run.stat().st_size <= 0:
            raise ValueError("source run.json missing or empty in --runs-root")
        if not src_pre.is_file() or src_pre.stat().st_size <= 0:
            raise ValueError("source pre.pt missing or empty in --runs-root")
        if _sha256_file(src_run) != info["source_pre"]["run_json_sha256"]:
            raise ValueError("source run.json SHA-256 mismatch vs --runs-root")
        if _sha256_file(src_pre) != info["source_pre"]["pre_pt_sha256"]:
            raise ValueError("source pre.pt SHA-256 mismatch vs --runs-root")

    digests = (
        _sha256_file(run_json),
        info["predictions_sha256"][PRED_FILENAMES["train"]],
        info["predictions_sha256"][PRED_FILENAMES["val"]],
    )
    return info, train_pred, val_pred, digests


def load_all_curve_runs(
    runs_root: Path,
    data_dir: Optional[Path] = None,
    source_runs_root: Optional[Path] = None,
    repo_root: Path = REPO_ROOT,
    allow_code_hash_drift: bool = False,
) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
    """Validate all 792 runs and return 3-seed ensemble arrays + audit metadata."""
    np = _np()
    runs_root = Path(runs_root)
    tasks = expected_formal_tasks()
    check_curve_listing(runs_root, tasks)

    soda_train_ref = None
    soda_val_ref = None
    if data_dir is not None:
        soda_train_ref, soda_val_ref = read_soda_labels(Path(data_dir))

    n_ck = len(CHECKPOINTS)
    train_seeds = np.full((N_FORMAL_LEADS, N_START_MONTHS, len(SEEDS), n_ck, N_TRAIN), np.nan, dtype=np.float64)
    val_seeds = np.full((N_FORMAL_LEADS, N_START_MONTHS, len(SEEDS), n_ck, N_VAL), np.nan, dtype=np.float64)
    train_truth = np.full((N_FORMAL_LEADS, N_START_MONTHS, N_TRAIN), np.nan, dtype=np.float64)
    val_truth = np.full((N_FORMAL_LEADS, N_START_MONTHS, N_VAL), np.nan, dtype=np.float64)
    seen_cell_truth: Dict[Tuple[int, int], Tuple[Any, Any]] = {}

    code_variants: Dict[str, Dict[str, str]] = {}
    src_code_variants: Dict[str, Dict[str, str]] = {}
    fingerprint_items: List[Tuple[str, str, str, str]] = []
    max_truth_dev = 0.0

    for task in tasks:
        name = tg.run_dir_name(task)
        try:
            info, tr_pred, va_pred, digests = _load_and_validate_one_curve_run(
                runs_root / name, task, source_runs_root=source_runs_root
            )
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc

        li = task.lead - 2
        mi = task.month - 1
        si = SEEDS.index(task.seed)

        if (task.lead, task.month) not in seen_cell_truth:
            seen_cell_truth[(task.lead, task.month)] = (tr_pred["truth"], va_pred["truth"])
            train_truth[li, mi] = tr_pred["truth"]
            val_truth[li, mi] = va_pred["truth"]
        else:
            ref_tr, ref_va = seen_cell_truth[(task.lead, task.month)]
            if not bool(np.array_equal(ref_tr, tr_pred["truth"])):
                raise ValueError(f"{name}: train truth differs between seeds of the same cell")
            if not bool(np.array_equal(ref_va, va_pred["truth"])):
                raise ValueError(f"{name}: val truth differs between seeds of the same cell")

        if soda_train_ref is not None and soda_val_ref is not None:
            dev_tr = float(np.max(np.abs(tr_pred["truth"] - soda_train_ref[mi])))
            dev_va = float(np.max(np.abs(va_pred["truth"] - soda_val_ref[mi])))
            if not (dev_tr <= TRUTH_TOL and dev_va <= TRUTH_TOL):
                raise ValueError(
                    f"{name}: truth differs from SODA label archive "
                    f"(train={dev_tr:.3g}, val={dev_va:.3g}, tol={TRUTH_TOL:.1g})"
                )
            max_truth_dev = max(max_truth_dev, dev_tr, dev_va)

        for ci, ck in enumerate(CHECKPOINT_KEYS):
            train_seeds[li, mi, si, ci] = tr_pred[ck]
            val_seeds[li, mi, si, ci] = va_pred[ck]

        code_variants[json.dumps(info["code_sha256"], sort_keys=True)] = info["code_sha256"]
        src_code_variants[json.dumps(info["source_pre"]["code_sha256"], sort_keys=True)] = info[
            "source_pre"
        ]["code_sha256"]
        fingerprint_items.append((name, digests[0], digests[1], digests[2]))

    if len(code_variants) != 1:
        raise ValueError(
            f"code_sha256 is not identical across all {N_FORMAL_TASKS} runs "
            f"({len(code_variants)} variants)"
        )
    if len(src_code_variants) != 1:
        raise ValueError(
            f"source_pre.code_sha256 is not identical across all {N_FORMAL_TASKS} runs "
            f"({len(src_code_variants)} variants)"
        )

    recorded_code = next(iter(code_variants.values()))
    on_disk_code = compute_code_sha256(Path(repo_root))
    code_drift = recorded_code != on_disk_code
    if code_drift and not allow_code_hash_drift:
        changed = ", ".join(sorted(k for k in recorded_code if recorded_code[k] != on_disk_code[k]))
        raise ValueError(
            f"Recorded code_sha256 differs from source files on disk ({changed}); "
            "pass --allow-code-hash-drift only if the change is understood"
        )

    fp = sha256()
    for item in sorted(fingerprint_items):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))

    train_ens = train_seeds.mean(axis=2)  # [22, 12, 6, 74]
    val_ens = val_seeds.mean(axis=2)  # [22, 12, 6, 23]
    for arr_name, arr in (
        ("train_truth", train_truth),
        ("val_truth", val_truth),
        ("train_ens", train_ens),
        ("val_ens", val_ens),
    ):
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f"Non-finite values in assembled array {arr_name}")

    # Verify non-zero truth variance across all cells.
    if bool(np.any(train_truth.std(axis=-1) <= TINY)):
        raise ValueError("Zero-variance train truth in one or more cells")
    if bool(np.any(val_truth.std(axis=-1) <= TINY)):
        raise ValueError("Zero-variance val truth in one or more cells")

    audit: Dict[str, Any] = {
        "n_tasks": N_FORMAL_TASKS,
        "n_cells": N_FORMAL_CELLS,
        "n_leads": N_FORMAL_LEADS,
        "n_months": N_START_MONTHS,
        "n_seeds": len(SEEDS),
        "code_sha256": recorded_code,
        "code_sha256_on_disk": on_disk_code,
        "code_hash_drift": bool(code_drift),
        "allow_code_hash_drift": bool(allow_code_hash_drift),
        "source_pre_code_sha256": next(iter(src_code_variants.values())),
        "source_pre_verified": source_runs_root is not None,
        "soda_labels_verified": data_dir is not None,
        "max_truth_dev_vs_soda": max_truth_dev if data_dir is not None else None,
        "input_fingerprint": fp.hexdigest(),
        "input_fingerprint_spec": (
            "sha256 over sorted (run_dir_name, sha256_run_json, "
            "sha256_train_predictions_csv, sha256_val_predictions_csv), "
            "NUL-joined, newline-terminated"
        ),
    }
    return train_ens, train_truth, val_ens, val_truth, audit


def _band_lead_slice(lead_tuple: Tuple[int, ...]) -> slice:
    """Convert a contiguous formal-lead tuple (subset of 2..23) to a 0-based slice."""
    start = lead_tuple[0] - 2
    stop = lead_tuple[-1] - 1
    if tuple(range(lead_tuple[0], lead_tuple[-1] + 1)) != lead_tuple:
        raise ValueError(f"Lead band must be contiguous, got {lead_tuple!r}")
    return slice(start, stop)


def block_indices(n: int, block: int, draws: int, seed: int) -> Any:
    """Circular block bootstrap year indices [draws, n], exact score_grid RNG convention."""
    np = _np()
    if (
        not _is_strict_int(n)
        or not _is_strict_int(block)
        or not _is_strict_int(draws)
        or not _is_strict_int(seed)
        or n < 1
        or not (1 <= block <= n)
        or draws < 1
        or not (0 <= seed < 2 ** 32)
    ):
        raise ValueError("Invalid bootstrap configuration")
    rng = np.random.RandomState([seed, block])
    n_blocks = -(-n // block)
    starts = rng.randint(0, n, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, n_blocks * block)[:, :n].astype(np.intp)


def bootstrap_paired_rmse(
    val_ens: Any,
    val_truth: Any,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    block_years: int = DEFAULT_BLOCK_YEARS,
    chunk: int = CHUNK_DRAWS,
) -> Tuple[Dict[Tuple[str, int, int], Tuple[float, float]], Dict[Tuple[int, int, int], Tuple[float, float]]]:
    """Synchronized paired circular block bootstrap via normalized frequency matmul.

    val_ens:   float64 [22, 12, 6, 23]
    val_truth: float64 [22, 12, 23]

    Returns:
      band_cis: {(band_name, epoch_a, epoch_b): (ci_low, ci_high)}
      lead_cis: {(lead, epoch_a, epoch_b): (ci_low, ci_high)}
    """
    np = _np()
    val_ens = np.asarray(val_ens, dtype=np.float64)
    val_truth = np.asarray(val_truth, dtype=np.float64)
    if val_ens.shape != (N_FORMAL_LEADS, N_START_MONTHS, len(CHECKPOINTS), N_VAL):
        raise ValueError(f"Unexpected val_ens shape: {val_ens.shape}")
    if val_truth.shape != (N_FORMAL_LEADS, N_START_MONTHS, N_VAL):
        raise ValueError(f"Unexpected val_truth shape: {val_truth.shape}")
    if not _is_strict_int(chunk) or chunk < 1:
        raise ValueError(f"chunk must be a positive integer, got {chunk!r}")

    idx = block_indices(N_VAL, block_years, draws, seed)  # [draws, 23]
    sq_err = (val_ens - val_truth[:, :, None, :]) ** 2  # [22, 12, 6, 23]
    sq_err_flat = sq_err.reshape(N_FORMAL_LEADS * N_START_MONTHS * len(CHECKPOINTS), N_VAL)

    ckpt_to_idx = {ep: i for i, ep in enumerate(CHECKPOINTS)}
    contrast_idx = [(ckpt_to_idx[a], ckpt_to_idx[b]) for a, b, _ in PAIRED_CONTRASTS]
    band_slices = [_band_lead_slice(leads) for _, leads in LEAD_BANDS]

    n_contrasts = len(PAIRED_CONTRASTS)
    band_diffs = np.empty((len(LEAD_BANDS), n_contrasts, draws), dtype=np.float64)
    lead_diffs = np.empty((N_FORMAL_LEADS, n_contrasts, draws), dtype=np.float64)
    year_arange = np.arange(N_VAL, dtype=idx.dtype)[None, None, :]

    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        idx_chunk = idx[start:stop]  # [c, 23]
        c = stop - start
        counts = (idx_chunk[:, :, None] == year_arange).sum(axis=1)  # [c, 23]
        w_chunk = counts.astype(np.float64) / float(N_VAL)  # [c, 23], rows sum to 1.0
        boot_mse = w_chunk @ sq_err_flat.T  # [c, 1584]
        boot_rmse = np.sqrt(np.maximum(boot_mse, 0.0)).reshape(
            c, N_FORMAL_LEADS, N_START_MONTHS, len(CHECKPOINTS)
        )

        for ci, (ia, ib) in enumerate(contrast_idx):
            delta_all = boot_rmse[:, :, :, ia] - boot_rmse[:, :, :, ib]  # [c, 22, 12]
            lead_diffs[:, ci, start:stop] = delta_all.mean(axis=2).T
            for bi, lslice in enumerate(band_slices):
                band_diffs[bi, ci, start:stop] = delta_all[:, lslice, :].mean(axis=(1, 2))

    band_cis: Dict[Tuple[str, int, int], Tuple[float, float]] = {}
    for bi, (band_name, _) in enumerate(LEAD_BANDS):
        for ci, (ep_a, ep_b, _) in enumerate(PAIRED_CONTRASTS):
            lo, hi = np.percentile(band_diffs[bi, ci], [2.5, 97.5])
            band_cis[(band_name, ep_a, ep_b)] = (float(lo), float(hi))

    lead_cis: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
    for li, lead in enumerate(FORMAL_LEADS):
        for ci, (ep_a, ep_b, _) in enumerate(PAIRED_CONTRASTS):
            lo, hi = np.percentile(lead_diffs[li, ci], [2.5, 97.5])
            lead_cis[(lead, ep_a, ep_b)] = (float(lo), float(hi))

    return band_cis, lead_cis


def _fmt_csv_value(value: Any, allow_nan: bool, context: str) -> str:
    np = _np()
    if isinstance(value, bool):
        raise ValueError(f"Unexpected boolean in CSV ({context})")
    if isinstance(value, str):
        return value
    if isinstance(value, int) or isinstance(value, np.integer):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v):
            if allow_nan:
                return ""
            raise ValueError(f"Unexpected NaN in CSV ({context})")
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value {v!r} in CSV ({context})")
        if v == 0.0:
            v = 0.0
        return repr(v)
    raise ValueError(f"Unsupported CSV type {type(value).__name__} ({context})")


def _serialize_csv(
    header: Sequence[str],
    rows: Sequence[Sequence[Any]],
    nan_cols: Sequence[str] = (),
) -> str:
    allowed = set(nan_cols)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(header))
    for r_idx, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(f"Row {r_idx} width {len(row)} != header width {len(header)}")
        writer.writerow([
            _fmt_csv_value(val, col in allowed, f"row={r_idx},col={col}")
            for col, val in zip(header, row)
        ])
    text = buf.getvalue()
    if _PATHLIKE.search(text):
        raise ValueError("Path-like string detected in CSV output")
    return text


def build_summary_tables(
    train_ens: Any,
    train_truth: Any,
    val_ens: Any,
    val_truth: Any,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    block_years: int = DEFAULT_BLOCK_YEARS,
    chunk: int = CHUNK_DRAWS,
) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Dict[str, int]]]:
    """Compute all 5 summary CSVs, key_contrasts dict, and undefined_r counts."""
    np = _np()
    cell_train_rmse, cell_train_r = compute_rmse_and_r_nd(train_ens, train_truth[:, :, None, :])
    cell_val_rmse, cell_val_r = compute_rmse_and_r_nd(val_ens, val_truth[:, :, None, :])

    if not bool(np.isfinite(cell_train_rmse).all()) or not bool(np.isfinite(cell_val_rmse).all()):
        raise ValueError("Non-finite cell RMSE encountered")
    if bool(np.isinf(cell_train_r).any()) or bool(np.isinf(cell_val_r).any()):
        raise ValueError("Infinite cell correlation encountered")

    undefined_r = {
        "train": {ck: int(np.isnan(cell_train_r[:, :, ei]).sum()) for ei, ck in enumerate(CHECKPOINT_KEYS)},
        "val": {ck: int(np.isnan(cell_val_r[:, :, ei]).sum()) for ei, ck in enumerate(CHECKPOINT_KEYS)},
    }

    # 1. cells.csv (1,584 rows)
    cells_rows: List[List[Any]] = []
    for li, lead in enumerate(FORMAL_LEADS):
        for mi, month in enumerate(MONTHS_OF_YEAR):
            season = SEASONS_3[mi]
            for ei, ep in enumerate(CHECKPOINTS):
                cells_rows.append([
                    lead, month, season, ep, N_TRAIN,
                    float(cell_train_rmse[li, mi, ei]),
                    float(cell_train_r[li, mi, ei]),
                    N_VAL,
                    float(cell_val_rmse[li, mi, ei]),
                    float(cell_val_r[li, mi, ei]),
                ])

    # 2. leads.csv (132 rows)
    leads_rows: List[List[Any]] = []
    for li, lead in enumerate(FORMAL_LEADS):
        for ei, ep in enumerate(CHECKPOINTS):
            leads_rows.append([
                lead, ep, N_START_MONTHS, N_TRAIN,
                float(np.mean(cell_train_rmse[li, :, ei])),
                float(np.mean(cell_train_r[li, :, ei])),
                N_VAL,
                float(np.mean(cell_val_rmse[li, :, ei])),
                float(np.mean(cell_val_r[li, :, ei])),
            ])

    # 3. bands.csv (36 rows)
    bands_rows: List[List[Any]] = []
    for band_name, lead_tuple in LEAD_BANDS:
        lslice = _band_lead_slice(lead_tuple)
        n_cells = len(lead_tuple) * N_START_MONTHS
        for ei, ep in enumerate(CHECKPOINTS):
            bands_rows.append([
                band_name, ep, n_cells, N_TRAIN,
                float(np.mean(cell_train_rmse[lslice, :, ei])),
                float(np.mean(cell_train_r[lslice, :, ei])),
                N_VAL,
                float(np.mean(cell_val_rmse[lslice, :, ei])),
                float(np.mean(cell_val_r[lslice, :, ei])),
            ])

    # Paired bootstrap CIs for bands and individual leads.
    band_cis, lead_cis = bootstrap_paired_rmse(
        val_ens, val_truth, draws=draws, seed=seed, block_years=block_years, chunk=chunk
    )
    ckpt_to_idx = {ep: i for i, ep in enumerate(CHECKPOINTS)}

    # 4. paired_bands.csv (66 rows) + key_contrasts summary for audit.json
    paired_bands_rows: List[List[Any]] = []
    key_contrasts: Dict[str, Dict[str, Dict[str, Any]]] = {b: {} for b, _ in LEAD_BANDS}
    for band_name, lead_tuple in LEAD_BANDS:
        lslice = _band_lead_slice(lead_tuple)
        n_cells = len(lead_tuple) * N_START_MONTHS
        for ep_a, ep_b, role in PAIRED_CONTRASTS:
            ia, ib = ckpt_to_idx[ep_a], ckpt_to_idx[ep_b]
            va_a = float(np.mean(cell_val_rmse[lslice, :, ia]))
            va_b = float(np.mean(cell_val_rmse[lslice, :, ib]))
            delta_val = va_a - va_b
            ci_lo, ci_hi = band_cis[(band_name, ep_a, ep_b)]
            tr_delta = float(
                np.mean(cell_train_rmse[lslice, :, ia]) - np.mean(cell_train_rmse[lslice, :, ib])
            )
            paired_bands_rows.append([
                band_name, ep_a, ep_b, role, n_cells, N_VAL, block_years, draws,
                va_a, va_b, delta_val, ci_lo, ci_hi, tr_delta,
            ])
            if role in KEY_CONTRAST_ROLES:
                key_contrasts[band_name][role] = {
                    "epoch_a": ep_a,
                    "epoch_b": ep_b,
                    "cells": n_cells,
                    "val_rmse_a": va_a,
                    "val_rmse_b": va_b,
                    "delta_val_rmse": delta_val,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "train_delta_rmse": tr_delta,
                }

    # 5. paired_leads.csv (242 rows)
    paired_leads_rows: List[List[Any]] = []
    for li, lead in enumerate(FORMAL_LEADS):
        for ep_a, ep_b, role in PAIRED_CONTRASTS:
            ia, ib = ckpt_to_idx[ep_a], ckpt_to_idx[ep_b]
            va_a = float(np.mean(cell_val_rmse[li, :, ia]))
            va_b = float(np.mean(cell_val_rmse[li, :, ib]))
            delta_val = va_a - va_b
            ci_lo, ci_hi = lead_cis[(lead, ep_a, ep_b)]
            tr_delta = float(
                np.mean(cell_train_rmse[li, :, ia]) - np.mean(cell_train_rmse[li, :, ib])
            )
            paired_leads_rows.append([
                lead, ep_a, ep_b, role, N_START_MONTHS, N_VAL, block_years, draws,
                va_a, va_b, delta_val, ci_lo, ci_hi, tr_delta,
            ])

    csv_files = {
        "cells.csv": _serialize_csv(CELLS_HEADER, cells_rows, nan_cols=("train_r", "val_r")),
        "leads.csv": _serialize_csv(LEADS_HEADER, leads_rows, nan_cols=("train_r", "val_r")),
        "bands.csv": _serialize_csv(BANDS_HEADER, bands_rows, nan_cols=("train_r", "val_r")),
        "paired_bands.csv": _serialize_csv(PAIRED_BANDS_HEADER, paired_bands_rows),
        "paired_leads.csv": _serialize_csv(PAIRED_LEADS_HEADER, paired_leads_rows),
    }
    return csv_files, key_contrasts, undefined_r


def summarize_runs(
    runs_root: Path,
    out: Path,
    data_dir: Optional[Path] = None,
    source_runs_root: Optional[Path] = None,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    block_years: int = DEFAULT_BLOCK_YEARS,
    chunk: int = CHUNK_DRAWS,
    repo_root: Path = REPO_ROOT,
    allow_code_hash_drift: bool = False,
) -> Path:
    """Validate all 792 transfer-curve runs and publish summary-only tables atomically."""
    out_resolved = ensure_unarchived(Path(out), repo_root=repo_root)
    partial = out_resolved.with_name(out_resolved.name + ".partial")
    if out_resolved.exists():
        raise FileExistsError("Output directory already exists; never overwritten")
    if partial.exists():
        raise FileExistsError(
            "Stale .partial directory present; inspect and remove it by hand"
        )
    # Fail fast on invalid bootstrap configuration before scanning 792 directories.
    if (
        not _is_strict_int(draws)
        or draws < 1
        or not _is_strict_int(block_years)
        or not (1 <= block_years <= N_VAL)
        or not _is_strict_int(seed)
        or not (0 <= seed < 2 ** 32)
        or not _is_strict_int(chunk)
        or chunk < 1
    ):
        raise ValueError("Invalid bootstrap configuration")

    train_ens, train_truth, val_ens, val_truth, base_audit = load_all_curve_runs(
        runs_root=Path(runs_root),
        data_dir=Path(data_dir) if data_dir is not None else None,
        source_runs_root=Path(source_runs_root) if source_runs_root is not None else None,
        repo_root=Path(repo_root),
        allow_code_hash_drift=bool(allow_code_hash_drift),
    )

    csv_files, key_contrasts, undefined_r = build_summary_tables(
        train_ens=train_ens,
        train_truth=train_truth,
        val_ens=val_ens,
        val_truth=val_truth,
        draws=draws,
        seed=seed,
        block_years=block_years,
        chunk=chunk,
    )

    audit: Dict[str, Any] = dict(
        base_audit,
        schema_version=SUMMARY_SCHEMA_VERSION,
        script_sha256=_sha256_file(Path(__file__)),
        leads_range=[FORMAL_LEADS[0], FORMAL_LEADS[-1]],
        checkpoints=list(CHECKPOINTS),
        split={
            "train_years": list(SPLIT_SPEC["train_years"]),
            "gap_years": list(SPLIT_SPEC["gap_years"]),
            "val_years": list(SPLIT_SPEC["val_years"]),
            "n_train": N_TRAIN,
            "n_gap": N_GAP,
            "n_val": N_VAL,
        },
        godas_accessed=False,
        public_tables=list(PUBLIC_TABLES),
        server_only_artifacts=(
            "Per-task weight checkpoints (ep00.pt..ep20.pt), "
            "train_predictions.csv, val_predictions.csv, and per-task "
            "run.json remain server-only and are excluded from this summary."
        ),
        rows={fname: len(text.splitlines()) - 1 for fname, text in csv_files.items()},
        undefined_r_cells=undefined_r,
        bootstrap={
            "generator": "numpy.random.RandomState([seed, block_years])",
            "method": "synchronized_paired_circular_block_bootstrap_frequency_matmul",
            "seed": int(seed),
            "draws": int(draws),
            "block_years": int(block_years),
            "chunk_draws": int(chunk),
            "ci": "percentile 2.5 and 97.5 (linear)",
            "n_val": N_VAL,
        },
        key_contrasts=key_contrasts,
        interpretation_caveats=list(INTERPRETATION_CAVEATS),
    )
    check_json_clean(audit, max_list=N_VAL - 1)
    audit_text = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"

    partial.mkdir(parents=True, exist_ok=False)
    try:
        for fname, text in csv_files.items():
            with (partial / fname).open("x", encoding="utf-8", newline="") as handle:
                handle.write(text)
        with (partial / "audit.json").open("x", encoding="utf-8", newline="") as handle:
            handle.write(audit_text)
        if out_resolved.exists():
            raise FileExistsError("Output directory appeared during summarization")
        os.rename(str(partial), str(out_resolved))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return out_resolved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _formal_task_id_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid task id {text!r}")
    if not (MIN_TASK_ID <= value <= MAX_TASK_ID):
        raise argparse.ArgumentTypeError(
            f"task id must be in {MIN_TASK_ID}..{MAX_TASK_ID} (formal leads L=2..23), got {value}"
        )
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _seed_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
    if not (0 <= value < 2 ** 32):
        raise argparse.ArgumentTypeError("seed must be in 0..2**32-1")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SODA fine-tuning overfitting diagnostic (Task B, L=2..23) for "
            "FNO + Transformer Niño3.4 models. Never accesses GODAS."
        )
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Validate all 792 transfer-curve runs and write summary-only tables to --out.",
    )
    parser.add_argument(
        "--task-id",
        type=_formal_task_id_arg,
        default=None,
        help=f"Single-task formal id ({MIN_TASK_ID}..{MAX_TASK_ID}, L=2..23).",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help=(
            "Single-task mode: source grid_v1 runs root (e.g. runs/lead-v1). "
            "Summarize mode: transfer-curve runs root if --out-root is omitted, "
            "or source grid_v1 runs root for SHA-256 cross-check if --out-root is given."
        ),
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help=(
            "Single-task mode: destination root for L##-M##-S## runs. "
            "Summarize mode: transfer-curve runs root to validate and summarize."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Summarize mode only: brand-new output directory for public summary tables.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help=(
            "SODA NetCDF directory (defaults to 'data' in single-task mode; "
            "optional truth cross-check in --summarize mode)."
        ),
    )
    parser.add_argument("--threads", type=_positive_int, default=1)
    parser.add_argument("--draws", type=_positive_int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=_seed_arg, default=BOOTSTRAP_SEED)
    parser.add_argument("--block-years", type=_positive_int, default=DEFAULT_BLOCK_YEARS)
    parser.add_argument(
        "--allow-code-hash-drift",
        action="store_true",
        help="Summarize mode: accept recorded code hashes differing from files on disk.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.summarize:
        if args.task_id is not None:
            parser.error("--task-id cannot be used with --summarize")
        if args.out is None:
            parser.error("--out is required with --summarize")
        if args.out_root is not None:
            curve_root = args.out_root
            source_root = args.runs_root
        elif args.runs_root is not None:
            curve_root = args.runs_root
            source_root = None
        else:
            parser.error("--summarize requires --out-root (or --runs-root)")
        out_dir = summarize_runs(
            runs_root=curve_root,
            out=args.out,
            data_dir=args.data,
            source_runs_root=source_root,
            draws=args.draws,
            seed=args.seed,
            block_years=args.block_years,
            allow_code_hash_drift=args.allow_code_hash_drift,
        )
        print(f"wrote {len(os.listdir(str(out_dir)))} files to {out_dir.name}")
        return 0

    if args.out is not None:
        parser.error("--out can only be used with --summarize")
    if args.task_id is None:
        parser.error("--task-id is required in single-task mode")
    if args.runs_root is None:
        parser.error("--runs-root is required in single-task mode")
    if args.out_root is None:
        parser.error("--out-root is required in single-task mode")

    data_dir = Path("data") if args.data is None else args.data
    run_task(
        task_id=args.task_id,
        runs_root=args.runs_root,
        data_dir=data_dir,
        out_root=args.out_root,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
