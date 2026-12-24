"""DJF Niño3.4 factorial training pipeline (lead=7, months=3, 18-task grid).

Design invariants:
- Python 3.9 compatible; top-level imports use only the standard library so
  contract helpers and unit tests run without third-party dependencies.
- All third-party imports (torch, numpy, scipy, models.factorial) are deferred
  until real training or NetCDF I/O is executed.
- Strict three-branch isolation (pre, post, scratch): scratch starts from an
  exact copy of the initial weights before CMIP5 pretraining; post and scratch
  train on SODA with independent AdamW optimizers and identical batch ordering.
- Strict freeze boundary: pre.pt, post.pt, and scratch.pt are atomically saved
  and verified non-empty before GODAS may be opened in formal runs.
- --smoke and --synthetic never open GODAS and never write predictions.csv.
- Existing run directories are never overwritten; mid-run failures are recorded
  atomically in run.json with status="failed".
"""

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


SCHEMA_VERSION = "djf_v1"

SPATIALS: Tuple[str, ...] = ("cnn", "unet", "fno")
TEMPORALS: Tuple[str, ...] = ("lstm", "transformer")
SEEDS: Tuple[int, ...] = (42, 43, 44)
STAGES: Tuple[str, ...] = ("pre", "post", "scratch")

SEASON = "DJF"
SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
DJF_TARGET_COLUMN = 12  # 1-based column (NetCDF lev == 12)
DJF_TARGET_INDEX = 11   # 0-based index into 12 seasonal labels
DJF_INPUT_START = 27    # 0-based start month in 36-month record (Year 3 Apr)
DJF_INPUT_END = 30      # 0-based stop month (exclusive; Apr, May, Jun)
MONTHS = 3
LEAD = 7

DEFAULT_PRE_EPOCHS = 24
DEFAULT_FT_EPOCHS = 10
DEFAULT_PRE_BATCH_SIZE = 128
DEFAULT_FT_BATCH_SIZE = 20
DEFAULT_PRE_LR = 0.002
DEFAULT_FT_LR = 0.0005
DEFAULT_WEIGHT_DECAY = 0.0001
DEFAULT_GRAD_CLIP = 1.0
SMOKE_ROWS = 8
SMOKE_EPOCHS = 1

INPUT_FILES: Dict[str, str] = {
    "CMIP5": "CMIP5.input.36mon.1861_2001.nc",
    "SODA": "SODA.input.36mon.1871_1970.nc",
    "GODAS": "GODAS.input.36mon.1980_2015.nc",
}
LABEL_FILES: Dict[str, str] = {
    "CMIP5": "CMIP5.label.12mon.1863_2003.nc",
    "SODA": "SODA.label.12mon.1873_1972.nc",
    "GODAS": "GODAS.label.12mn_3mv.1982_2017.nc",
}
ALTERNATE_GODAS_LABEL = "GODAS.label.12mon.1982_2017.nc"
EXPECTED_ROWS: Dict[str, int] = {
    "CMIP5": 2961,
    "SODA": 100,
    "GODAS": 36,
}
SOURCE_CHANNELS: Dict[str, Tuple[str, str]] = {
    "CMIP5": ("sst1", "t300"),
    "SODA": ("sst", "t300"),
    "GODAS": ("sst", "t300"),
}

GODAS_SKIP_ROWS = 2
GODAS_FIRST_YEAR = 1984
GODAS_LAST_YEAR = 2017
GODAS_EVAL_ROWS = 34
GODAS_YEARS: Tuple[int, ...] = tuple(range(GODAS_FIRST_YEAR, GODAS_LAST_YEAR + 1))

PREDICTIONS_HEADER: Tuple[str, ...] = ("year", "truth", "pre", "post", "scratch")
WEIGHT_FILENAMES: Dict[str, str] = {
    "pre": "pre.pt",
    "post": "post.pt",
    "scratch": "scratch.pt",
}

REPO_ROOT = Path(__file__).resolve().parents[1]


def derive_djf_window_spec() -> Dict[str, Any]:
    """Derive and verify DJF monthly input indices, target column, and lead.

    Archived DL_ENSO 36-month input records cover three consecutive calendar
    years [Y-2 Jan..Dec (0..11), Y-1 Jan..Dec (12..23), Y Jan..Dec (24..35)].
    Labels for record year Y span 12 overlapping 3-month seasons JFM..DJF
    (1-based columns 1..12). DJF (column 12, index 11) spans Dec(Y)-Jan(Y+1)-Feb(Y+1),
    whose center month is Jan(Y+1), i.e. month 13 relative to Jan(Y).
    With 0-based input slice 27:30, the inputs are months 4, 5, 6 (Apr-Jun of Y).
    Lead = center_month (13) - last_input_month (6) = 7 months.
    """
    season_index = SEASONS.index(SEASON)
    target_column = season_index + 1
    first_for_lead = 23 - LEAD
    input_start = first_for_lead + season_index
    input_end = input_start + MONTHS

    # Calendar month numbers (1..12) within year Y (indices 24..35).
    input_months_in_year = tuple((idx - 24) + 1 for idx in range(input_start, input_end))
    last_input_month = input_months_in_year[-1]
    # JFM center is Feb (2); season k center is k + 2; DJF (k=11) center is 13 (Jan Y+1).
    center_month_offset = season_index + 2
    derived_lead = center_month_offset - last_input_month

    godas_start_year_record0 = 1982
    godas_eval_years = tuple(
        godas_start_year_record0 + r
        for r in range(GODAS_SKIP_ROWS, EXPECTED_ROWS["GODAS"])
    )

    if target_column != DJF_TARGET_COLUMN or season_index != DJF_TARGET_INDEX:
        raise ValueError("DJF target column mismatch")
    if (input_start, input_end) != (DJF_INPUT_START, DJF_INPUT_END):
        raise ValueError("DJF input slice mismatch")
    if input_months_in_year != (4, 5, 6):
        raise ValueError("DJF input calendar months must be Apr-Jun (4, 5, 6)")
    if derived_lead != LEAD:
        raise ValueError("DJF derived lead mismatch")
    if godas_eval_years != GODAS_YEARS or len(godas_eval_years) != GODAS_EVAL_ROWS:
        raise ValueError("GODAS evaluation years mismatch")

    return {
        "season": SEASON,
        "target_column": target_column,
        "target_index": season_index,
        "input_slice": (input_start, input_end),
        "input_months_in_year": input_months_in_year,
        "center_month_offset": center_month_offset,
        "months": MONTHS,
        "lead": derived_lead,
        "godas_skip_rows": GODAS_SKIP_ROWS,
        "godas_eval_years": godas_eval_years,
    }


def task_id_to_config(task_id: int) -> Tuple[str, str, int]:
    """Map task_id (0..17) to (spatial, temporal, seed) with seed changing fastest."""
    if isinstance(task_id, bool) or not isinstance(task_id, int):
        raise ValueError(f"task_id must be an integer, got {task_id!r}")
    total_tasks = len(SPATIALS) * len(TEMPORALS) * len(SEEDS)
    if not (0 <= task_id < total_tasks):
        raise ValueError(f"task_id must be in 0..{total_tasks - 1}, got {task_id}")
    n_seeds = len(SEEDS)
    n_per_spatial = len(TEMPORALS) * n_seeds
    spatial = SPATIALS[task_id // n_per_spatial]
    temporal = TEMPORALS[(task_id % n_per_spatial) // n_seeds]
    seed = SEEDS[task_id % n_seeds]
    return spatial, temporal, seed


def config_to_task_id(spatial: str, temporal: str, seed: int) -> int:
    """Map (spatial, temporal, seed) to canonical task_id (0..17)."""
    if spatial not in SPATIALS:
        raise ValueError(f"Invalid spatial {spatial!r}; expected one of {SPATIALS}")
    if temporal not in TEMPORALS:
        raise ValueError(f"Invalid temporal {temporal!r}; expected one of {TEMPORALS}")
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f"Invalid seed {seed!r}; expected one of {SEEDS}")
    return (
        SPATIALS.index(spatial) * (len(TEMPORALS) * len(SEEDS))
        + TEMPORALS.index(temporal) * len(SEEDS)
        + SEEDS.index(seed)
    )


def resolve_task(
    task_id: Optional[int] = None,
    spatial: Optional[str] = None,
    temporal: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[int, str, str, int]:
    """Resolve mutually exclusive --task-id vs (--spatial, --temporal, --seed)."""
    triplet = (spatial, temporal, seed)
    has_task_id = task_id is not None
    has_any_triplet = any(v is not None for v in triplet)
    has_all_triplet = all(v is not None for v in triplet)

    if has_task_id and has_any_triplet:
        raise ValueError(
            "Specify either --task-id OR (--spatial, --temporal, --seed), not both."
        )
    if not has_task_id and not has_all_triplet:
        raise ValueError(
            "Must specify either --task-id (0..17) or all three of "
            "--spatial, --temporal, and --seed."
        )
    if has_task_id:
        assert task_id is not None
        s, t, sd = task_id_to_config(task_id)
        return task_id, s, t, sd

    assert spatial is not None and temporal is not None and seed is not None
    tid = config_to_task_id(spatial, temporal, seed)
    return tid, spatial, temporal, seed


def run_dir_name(spatial: str, temporal: str, seed: int) -> str:
    """Canonical single-run directory name."""
    return f"{spatial}-{temporal}-{seed}"


def _fsync_and_replace(tmp_path: Path, target_path: Path) -> None:
    os.replace(str(tmp_path), str(target_path))


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON with allow_nan=False."""
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_and_replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_write_predictions_csv(
    path: Path,
    years: Sequence[int],
    truth: Sequence[float],
    preds: Mapping[str, Sequence[float]],
) -> None:
    """Validate and atomically write predictions.csv (34 rows, 1984..2017)."""
    year_list = [int(y) for y in years]
    if tuple(year_list) != GODAS_YEARS:
        raise ValueError(
            f"predictions.csv years must be strictly ascending 1984..2017 (34 rows); "
            f"got {len(year_list)} rows"
        )
    if len(truth) != GODAS_EVAL_ROWS:
        raise ValueError(f"Expected {GODAS_EVAL_ROWS} truth values, got {len(truth)}")
    for stage in STAGES:
        if stage not in preds:
            raise ValueError(f"Missing predictions for stage {stage!r}")
        if len(preds[stage]) != GODAS_EVAL_ROWS:
            raise ValueError(
                f"Expected {GODAS_EVAL_ROWS} predictions for stage {stage!r}, "
                f"got {len(preds[stage])}"
            )

    rows: List[List[Any]] = []
    for idx, year in enumerate(year_list):
        values = [
            float(truth[idx]),
            float(preds["pre"][idx]),
            float(preds["post"][idx]),
            float(preds["scratch"][idx]),
        ]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Non-finite value in predictions.csv at year {year}")
        rows.append([year] + [repr(v) for v in values])

    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(list(PREDICTIONS_HEADER))
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_and_replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def validate_predictions_csv(path: Path) -> Tuple[bool, str]:
    """Validate an existing predictions.csv against the djf_v1 contract."""
    if not path.is_file():
        return False, "predictions.csv is missing"
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None or tuple(header) != PREDICTIONS_HEADER:
                return False, f"unexpected predictions.csv header: {header!r}"
            rows = list(reader)
    except Exception as exc:
        return False, f"failed to read predictions.csv: {exc}"

    if len(rows) != GODAS_EVAL_ROWS:
        return False, f"expected {GODAS_EVAL_ROWS} rows in predictions.csv, got {len(rows)}"

    for idx, row in enumerate(rows):
        if len(row) != len(PREDICTIONS_HEADER):
            return False, f"malformed row {idx} in predictions.csv"
        try:
            year = int(row[0])
            vals = [float(col) for col in row[1:]]
        except ValueError as exc:
            return False, f"non-numeric value at row {idx}: {exc}"
        expected_year = GODAS_FIRST_YEAR + idx
        if year != expected_year:
            return False, f"expected year {expected_year} at row {idx}, got {year}"
        if not all(math.isfinite(v) for v in vals):
            return False, f"non-finite value at year {year}"
    return True, "ok"


def compute_code_sha256(
    repo_root: Path,
    strict: bool = True,
) -> Dict[str, Optional[str]]:
    """Compute SHA-256 digests of scripts/train_djf.py and models/factorial.py."""
    targets = {
        "train_djf.py": repo_root / "scripts" / "train_djf.py",
        "factorial.py": repo_root / "models" / "factorial.py",
    }
    digests: Dict[str, Optional[str]] = {}
    for name, file_path in targets.items():
        if not file_path.is_file():
            if strict:
                raise FileNotFoundError(f"Required source file missing for hashing: {file_path}")
            digests[name] = None
        else:
            digests[name] = sha256(file_path.read_bytes()).hexdigest()
    return digests


def inspect_completed_run(
    run_dir: Path,
    task_id: int,
    spatial: str,
    temporal: str,
    seed: int,
    smoke: bool,
    synthetic: bool,
) -> Tuple[bool, str]:
    """Check whether an existing run directory is a valid completed run of the SAME mode.

    Used strictly by --skip-completed. Failed, incomplete, corrupted, or
    mode-mismatched (e.g. smoke_completed vs completed) directories always
    return (False, reason) so they are neither skipped nor overwritten.
    """
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        return False, "run.json is missing"
    try:
        info = json.loads(run_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"run.json is unreadable/corrupted: {exc}"
    if not isinstance(info, dict):
        return False, "run.json top-level payload is not an object"

    if info.get("schema_version") != SCHEMA_VERSION:
        return False, f"schema_version mismatch: {info.get('schema_version')!r}"

    is_smoke_mode = bool(smoke or synthetic)
    expected_status = "smoke_completed" if is_smoke_mode else "completed"
    if info.get("status") != expected_status:
        return False, f"status is {info.get('status')!r}, expected {expected_status!r}"

    if info.get("error") is not None:
        return False, f"run recorded non-null error: {info.get('error')!r}"

    if (
        info.get("task_id") != task_id
        or info.get("spatial") != spatial
        or info.get("temporal") != temporal
        or info.get("seed") != seed
    ):
        return False, "task identity (task_id/spatial/temporal/seed) mismatch"

    recorded_smoke = info.get("smoke")
    recorded_synthetic = info.get("synthetic")
    if (
        not isinstance(recorded_smoke, bool)
        or not isinstance(recorded_synthetic, bool)
        or recorded_smoke != bool(smoke)
        or recorded_synthetic != bool(synthetic)
    ):
        return False, (
            f"mode mismatch: recorded (smoke={recorded_smoke!r}, synthetic={recorded_synthetic!r}), "
            f"requested (smoke={bool(smoke)!r}, synthetic={bool(synthetic)!r})"
        )

    if info.get("weights_saved_before_eval") is not True:
        return False, "weights_saved_before_eval is not True"

    if info.get("weights") != WEIGHT_FILENAMES:
        return False, f"unexpected weights manifest: {info.get('weights')!r}"

    for stage, fname in WEIGHT_FILENAMES.items():
        wpath = run_dir / fname
        if not wpath.is_file() or wpath.stat().st_size <= 0:
            return False, f"missing or empty weight file for {stage}: {fname}"

    n_train = info.get("n_train")
    if (
        not isinstance(n_train, dict)
        or not isinstance(n_train.get("CMIP5"), int)
        or isinstance(n_train.get("CMIP5"), bool)
        or n_train["CMIP5"] <= 0
        or not isinstance(n_train.get("SODA"), int)
        or isinstance(n_train.get("SODA"), bool)
        or n_train["SODA"] <= 0
    ):
        return False, f"invalid n_train: {n_train!r}"

    params = info.get("parameters")
    if not isinstance(params, int) or isinstance(params, bool) or params <= 0:
        return False, f"invalid parameters count: {params!r}"

    train_mse = info.get("train_mse")
    if not isinstance(train_mse, dict):
        return False, "train_mse is not a dict"
    expected_lengths = {
        "pre": info.get("pre_epochs"),
        "post": info.get("ft_epochs"),
        "scratch": info.get("ft_epochs"),
    }
    for stage in STAGES:
        vals = train_mse.get(stage)
        exp_len = expected_lengths[stage]
        if (
            not isinstance(exp_len, int)
            or isinstance(exp_len, bool)
            or exp_len <= 0
            or not isinstance(vals, list)
            or len(vals) != exp_len
        ):
            return False, f"missing or length-mismatched train_mse for {stage}"
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in vals
        ):
            return False, f"non-finite train_mse for {stage}"

    pred_path = run_dir / "predictions.csv"
    if is_smoke_mode:
        if pred_path.exists():
            return False, "unexpected predictions.csv in smoke/synthetic run directory"
    else:
        ok_csv, csv_reason = validate_predictions_csv(pred_path)
        if not ok_csv:
            return False, csv_reason

    return True, "ok"


def _cleanup_tmp_files(run_dir: Path) -> None:
    """Remove only uncommitted *.tmp files inside run_dir; preserve .pt and run.json."""
    if not run_dir.is_dir():
        return
    for entry in run_dir.iterdir():
        if entry.is_file() and entry.name.endswith(".tmp"):
            try:
                entry.unlink()
            except OSError:
                pass


class TorchBackend:
    """Real PyTorch/NumPy/SciPy training and NetCDF I/O backend (lazy imports)."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = Path(repo_root)

    def get_versions(self) -> Dict[str, Optional[str]]:
        import numpy as np
        import scipy
        import torch

        return {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "scipy": str(scipy.__version__),
        }

    def configure_runtime(self, threads: int, seed: int) -> None:
        import torch

        torch.set_num_threads(int(threads))
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(int(seed))

    def build_model(self, spatial: str, temporal: str, months: int, seed: int) -> Tuple[Any, int]:
        import torch

        root_str = str(self.repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from models.factorial import SeasonalForecaster, count_parameters

        torch.manual_seed(int(seed))
        model = SeasonalForecaster(spatial, temporal, months=months)
        param_count = count_parameters(model, real_equivalent=True)
        if param_count <= 0:
            raise ValueError(f"Model has non-positive parameter count: {param_count}")
        return model, param_count

    def clone_model(self, model: Any) -> Any:
        return deepcopy(model)

    def load_source(
        self,
        data_dir: Optional[Path],
        source: str,
        smoke: bool,
        synthetic: bool,
        seed: int,
    ) -> Tuple[Any, Any, int]:
        if source not in EXPECTED_ROWS:
            raise ValueError(f"Unknown dataset source: {source!r}")
        if source == "GODAS" and (smoke or synthetic):
            raise RuntimeError("GODAS must never be accessed in --smoke or --synthetic mode")

        import torch

        if synthetic:
            n_rows = SMOKE_ROWS
            offset = 1000 if source == "CMIP5" else 2000
            gen = torch.Generator().manual_seed(int(seed) + offset)
            x = torch.randn((n_rows, MONTHS, 2, 24, 72), generator=gen, dtype=torch.float32)
            # Construct a smooth deterministic target from spatial mean so loss is well-scaled.
            y = x.mean(dim=(1, 2, 3, 4)) + 0.1 * torch.randn((n_rows,), generator=gen, dtype=torch.float32)
            return x, y, n_rows

        if data_dir is None:
            raise ValueError(f"--data is required to load real NetCDF dataset {source}")
        return self._load_netcdf_source(Path(data_dir), source, smoke=smoke)

    def _load_netcdf_source(
        self,
        data_dir: Path,
        source: str,
        smoke: bool,
    ) -> Tuple[Any, Any, int]:
        if source == "GODAS" and smoke:
            raise RuntimeError("GODAS must never be opened in --smoke mode")

        import numpy as np
        from scipy.io import netcdf_file
        import torch

        expected_rows = EXPECTED_ROWS[source]
        if source == "GODAS":
            row_slice = slice(GODAS_SKIP_ROWS, expected_rows)
        elif smoke:
            row_slice = slice(0, SMOKE_ROWS)
        else:
            row_slice = slice(0, expected_rows)
        n_rows = len(range(*row_slice.indices(expected_rows)))

        # Load archived Niño3.4 labels.
        # Note: in the archived Ham et al. DL_ENSO NetCDF label files, the
        # Niño3.4 target variable is named "pr" (not precipitation).
        label_path = data_dir / LABEL_FILES[source]
        with netcdf_file(str(label_path), mmap=True) as ds:
            lev = np.asarray(ds.variables["lev"].data)
            if not np.array_equal(lev, np.arange(1, 13)):
                raise ValueError(f"Unexpected lev coordinates in {label_path.name}")
            pr_var = ds.variables["pr"]
            if pr_var.shape != (expected_rows, 12, 1, 1):
                raise ValueError(
                    f"Unexpected label shape in {label_path.name}: {pr_var.shape}"
                )
            y_all = np.array(pr_var.data[:, :, 0, 0], dtype=np.float32, copy=True)

        if source == "GODAS":
            alt_path = data_dir / ALTERNATE_GODAS_LABEL
            if alt_path.exists():
                with netcdf_file(str(alt_path), mmap=True) as alt_ds:
                    alt_lev = np.asarray(alt_ds.variables["lev"].data)
                    if not np.array_equal(alt_lev, np.arange(1, 13)):
                        raise ValueError(f"Unexpected lev coordinates in {alt_path.name}")
                    alt_y = np.array(alt_ds.variables["pr"].data[:, :, 0, 0], dtype=np.float32, copy=True)
                if not np.array_equal(y_all, alt_y):
                    raise ValueError(
                        f"Label mismatch between {label_path.name} and {alt_path.name}"
                    )

        if not np.isfinite(y_all).all() or float(np.max(np.abs(y_all))) > 100.0:
            raise ValueError(f"Non-finite or out-of-range labels in {label_path.name}")

        y_djf = np.ascontiguousarray(y_all[row_slice, DJF_TARGET_INDEX], dtype=np.float32)
        if y_djf.shape != (n_rows,):
            raise ValueError(f"Unexpected sliced DJF label shape for {source}: {y_djf.shape}")

        # Load DJF input fields: zero-based slice 27:30 (Apr-Jun of Year 3).
        input_path = data_dir / INPUT_FILES[source]
        with netcdf_file(str(input_path), mmap=True) as ds:
            lev = np.asarray(ds.variables["lev"].data)
            lat = np.asarray(ds.variables["lat"].data)
            lon = np.asarray(ds.variables["lon"].data)
            if not np.array_equal(lev, np.arange(1, 37)):
                raise ValueError(f"Unexpected lev coordinates in {input_path.name}")
            if not np.array_equal(lat, np.arange(-55, 61, 5)):
                raise ValueError(f"Unexpected lat coordinates in {input_path.name}")
            if not np.array_equal(lon, np.arange(0, 360, 5)):
                raise ValueError(f"Unexpected lon coordinates in {input_path.name}")

            channels = SOURCE_CHANNELS[source]
            x_djf = np.empty((n_rows, MONTHS, 2, 24, 72), dtype=np.float32)
            for ch_idx, key in enumerate(channels):
                var = ds.variables[key]
                if var.shape != (expected_rows, 36, 24, 72):
                    raise ValueError(
                        f"Unexpected input shape for {key} in {input_path.name}: {var.shape}"
                    )
                x_djf[:, :, ch_idx, :, :] = var.data[row_slice, DJF_INPUT_START:DJF_INPUT_END]

        if not np.isfinite(x_djf).all() or float(np.max(np.abs(x_djf))) > 100.0:
            raise ValueError(f"Non-finite or out-of-range input fields in {input_path.name}")

        return torch.from_numpy(x_djf), torch.from_numpy(y_djf), n_rows

    def fit_stage(
        self,
        model: Any,
        dataset: Tuple[Any, Any, int],
        stage_name: str,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float,
        grad_clip: float,
        order_seed: int,
    ) -> List[float]:
        import torch
        from torch import nn
        import torch.nn.functional as F

        x, y, n_rows = dataset
        if int(len(x)) != n_rows or int(len(y)) != n_rows or n_rows <= 0:
            raise ValueError(f"Invalid dataset sizes for stage {stage_name}: {n_rows}")

        torch.manual_seed(int(order_seed))
        generator = torch.Generator().manual_seed(int(order_seed))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
        )
        model.train()
        losses: List[float] = []

        for epoch in range(int(epochs)):
            t0 = time.perf_counter()
            order = torch.randperm(n_rows, generator=generator)
            total_sq_err = 0.0
            seen = 0
            for batch_idx in order.split(int(batch_size)):
                xb = x[batch_idx]
                yb = y[batch_idx]
                bs = int(len(batch_idx))
                optimizer.zero_grad(set_to_none=True)
                pred = model(xb)
                if pred.ndim != 1 or tuple(pred.shape) != (bs,):
                    raise ValueError(
                        f"Model output shape mismatch in {stage_name}: "
                        f"expected ({bs},), got {tuple(pred.shape)}"
                    )
                if not bool(torch.isfinite(pred).all().item()):
                    raise FloatingPointError(
                        f"Non-finite model output in {stage_name} at epoch {epoch + 1}"
                    )
                loss = F.mse_loss(pred, yb)
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError(
                        f"Non-finite training loss in {stage_name} at epoch {epoch + 1}"
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), float(grad_clip), error_if_nonfinite=True
                )
                optimizer.step()
                total_sq_err += float(loss.item()) * bs
                seen += bs

            epoch_mse = total_sq_err / float(seen)
            if not math.isfinite(epoch_mse):
                raise FloatingPointError(
                    f"Non-finite epoch MSE in {stage_name} at epoch {epoch + 1}"
                )
            losses.append(epoch_mse)
            print(
                f"{stage_name} {epoch + 1}/{epochs} n={n_rows} "
                f"train_mse={epoch_mse:.6f} seconds={time.perf_counter() - t0:.2f}",
                flush=True,
            )

        return losses

    def freeze_and_save_weights(
        self,
        models: Mapping[str, Any],
        run_dir: Path,
    ) -> Dict[str, str]:
        import torch

        saved: Dict[str, str] = {}
        for stage in STAGES:
            net = models[stage]
            net.eval()
            net.requires_grad_(False)
            fname = WEIGHT_FILENAMES[stage]
            target_path = run_dir / fname
            tmp_path = run_dir / f".{fname}.tmp"
            try:
                with tmp_path.open("wb") as handle:
                    torch.save(net.state_dict(), handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                _fsync_and_replace(tmp_path, target_path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            if not target_path.is_file() or target_path.stat().st_size <= 0:
                raise IOError(f"Saved weight snapshot is empty or missing: {target_path}")
            saved[stage] = fname
        return saved

    def extract_truth(self, dataset: Tuple[Any, Any, int]) -> List[float]:
        _, y, n_rows = dataset
        values = [float(v) for v in y.detach().cpu().tolist()]
        if len(values) != n_rows or not all(math.isfinite(v) for v in values):
            raise ValueError("Invalid or non-finite evaluation truth labels")
        return values

    def predict(
        self,
        model: Any,
        dataset: Tuple[Any, Any, int],
        batch_size: int,
    ) -> List[float]:
        import torch

        x, _, n_rows = dataset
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
                    raise FloatingPointError("Non-finite prediction during GODAS evaluation")
                outputs.extend(float(v) for v in pred.detach().cpu().tolist())

        if len(outputs) != n_rows or not all(math.isfinite(v) for v in outputs):
            raise FloatingPointError("Invalid or non-finite prediction vector")
        return outputs


def _default_threads() -> int:
    raw = os.getenv("SLURM_CPUS_PER_TASK")
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return 4


def _validate_stage_mse(stage: str, values: Sequence[Any], expected_epochs: int) -> List[float]:
    parsed = [float(v) for v in values]
    if len(parsed) != expected_epochs:
        raise ValueError(
            f"Stage {stage} returned {len(parsed)} epoch MSE values, expected {expected_epochs}"
        )
    if not all(math.isfinite(v) for v in parsed):
        raise FloatingPointError(f"Non-finite train_mse returned for stage {stage}")
    return parsed


def build_initial_run_record(
    *,
    task_id: int,
    spatial: str,
    temporal: str,
    seed: int,
    pre_epochs: int,
    ft_epochs: int,
    pre_batch_size: int,
    ft_batch_size: int,
    pre_lr: float,
    ft_lr: float,
    weight_decay: float,
    grad_clip: float,
    smoke: bool,
    synthetic: bool,
    code_sha256: Dict[str, Optional[str]],
) -> Dict[str, Any]:
    """Construct the canonical djf_v1 run.json structure."""
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "task_id": int(task_id),
        "spatial": spatial,
        "temporal": temporal,
        "seed": int(seed),
        "season": SEASON,
        "target_column": DJF_TARGET_COLUMN,
        "input_slice": [DJF_INPUT_START, DJF_INPUT_END],
        "months": MONTHS,
        "lead": LEAD,
        "parameters": None,
        "pre_epochs": int(pre_epochs),
        "ft_epochs": int(ft_epochs),
        "pre_batch_size": int(pre_batch_size),
        "ft_batch_size": int(ft_batch_size),
        "pre_lr": float(pre_lr),
        "ft_lr": float(ft_lr),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "smoke": bool(smoke),
        "synthetic": bool(synthetic),
        "weights": {},
        "weights_saved_before_eval": False,
        "n_train": {"CMIP5": None, "SODA": None},
        "train_mse": {"pre": [], "post": [], "scratch": []},
        "elapsed_seconds": {
            "pre": 0.0,
            "post": 0.0,
            "scratch": 0.0,
            "eval": 0.0,
            "total": 0.0,
        },
        "code_sha256": dict(code_sha256),
        "versions": {
            "python": platform.python_version(),
            "torch": None,
            "numpy": None,
            "scipy": None,
        },
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
        "error": None,
    }


def run_experiment(
    args: argparse.Namespace,
    backend: Optional[Any] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Execute one DJF factorial run with strict isolation, freeze, and no-overwrite rules."""
    derive_djf_window_spec()
    task_id, spatial, temporal, seed = resolve_task(
        task_id=args.task_id,
        spatial=args.spatial,
        temporal=args.temporal,
        seed=args.seed,
    )

    is_smoke_mode = bool(args.smoke or args.synthetic)
    effective_pre_epochs = SMOKE_EPOCHS if is_smoke_mode else int(args.pre_epochs)
    effective_ft_epochs = SMOKE_EPOCHS if is_smoke_mode else int(args.ft_epochs)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_dir_name(spatial, temporal, seed)

    created_run_dir = False
    try:
        run_dir.mkdir(parents=False, exist_ok=False)
        created_run_dir = True
    except FileExistsError:
        if args.skip_completed:
            ok, reason = inspect_completed_run(
                run_dir=run_dir,
                task_id=task_id,
                spatial=spatial,
                temporal=temporal,
                seed=seed,
                smoke=bool(args.smoke),
                synthetic=bool(args.synthetic),
            )
            if ok:
                print(f"Skipping completed run: {run_dir}", flush=True)
                return {
                    "skipped": True,
                    "run_dir": str(run_dir),
                    "task_id": task_id,
                }
            raise FileExistsError(
                f"Refusing to skip or overwrite incomplete/failed/mismatched run "
                f"directory {run_dir}: {reason}"
            )
        raise FileExistsError(
            f"Run directory already exists (overwriting is forbidden): {run_dir}"
        )

    total_start = time.perf_counter()
    record = build_initial_run_record(
        task_id=task_id,
        spatial=spatial,
        temporal=temporal,
        seed=seed,
        pre_epochs=effective_pre_epochs,
        ft_epochs=effective_ft_epochs,
        pre_batch_size=int(args.pre_batch_size),
        ft_batch_size=int(args.ft_batch_size),
        pre_lr=float(args.pre_lr),
        ft_lr=float(args.ft_lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        smoke=bool(args.smoke),
        synthetic=bool(args.synthetic),
        code_sha256=compute_code_sha256(Path(repo_root), strict=False),
    )

    try:
        record["code_sha256"] = compute_code_sha256(Path(repo_root), strict=True)
        active_backend = backend if backend is not None else TorchBackend(repo_root=Path(repo_root))
        record["versions"] = dict(active_backend.get_versions())
        active_backend.configure_runtime(int(args.threads), seed)

        model, n_params = active_backend.build_model(spatial, temporal, MONTHS, seed)
        record["parameters"] = int(n_params)
        # Clone exact initial weights for SODA-only scratch branch BEFORE CMIP5 pretraining.
        scratch_model = active_backend.clone_model(model)

        # Stage 1: CMIP5 pretraining (order_seed = seed).
        data_dir = None if args.synthetic else Path(args.data)
        cmip = active_backend.load_source(
            data_dir=data_dir,
            source="CMIP5",
            smoke=bool(args.smoke),
            synthetic=bool(args.synthetic),
            seed=seed,
        )
        record["n_train"]["CMIP5"] = int(cmip[2])

        t_pre = time.perf_counter()
        record["train_mse"]["pre"] = _validate_stage_mse(
            "pre",
            active_backend.fit_stage(
                model=model,
                dataset=cmip,
                stage_name="pre",
                epochs=effective_pre_epochs,
                lr=float(args.pre_lr),
                batch_size=int(args.pre_batch_size),
                weight_decay=float(args.weight_decay),
                grad_clip=float(args.grad_clip),
                order_seed=seed,
            ),
            expected_epochs=effective_pre_epochs,
        )
        record["elapsed_seconds"]["pre"] = float(max(0.0, time.perf_counter() - t_pre))
        del cmip

        # Snapshot CMIP5-pretrained model BEFORE SODA fine-tuning.
        pre_model = active_backend.clone_model(model)

        # Stage 2 & 3: SODA fine-tuning (post) and SODA from-scratch (scratch)
        # using identical batch-order seed (seed + 1) and independent optimizers.
        soda = active_backend.load_source(
            data_dir=data_dir,
            source="SODA",
            smoke=bool(args.smoke),
            synthetic=bool(args.synthetic),
            seed=seed,
        )
        record["n_train"]["SODA"] = int(soda[2])

        soda_order_seed = seed + 1
        t_post = time.perf_counter()
        record["train_mse"]["post"] = _validate_stage_mse(
            "post",
            active_backend.fit_stage(
                model=model,
                dataset=soda,
                stage_name="post",
                epochs=effective_ft_epochs,
                lr=float(args.ft_lr),
                batch_size=int(args.ft_batch_size),
                weight_decay=float(args.weight_decay),
                grad_clip=float(args.grad_clip),
                order_seed=soda_order_seed,
            ),
            expected_epochs=effective_ft_epochs,
        )
        record["elapsed_seconds"]["post"] = float(max(0.0, time.perf_counter() - t_post))

        t_scratch = time.perf_counter()
        record["train_mse"]["scratch"] = _validate_stage_mse(
            "scratch",
            active_backend.fit_stage(
                model=scratch_model,
                dataset=soda,
                stage_name="scratch",
                epochs=effective_ft_epochs,
                lr=float(args.ft_lr),
                batch_size=int(args.ft_batch_size),
                weight_decay=float(args.weight_decay),
                grad_clip=float(args.grad_clip),
                order_seed=soda_order_seed,
            ),
            expected_epochs=effective_ft_epochs,
        )
        record["elapsed_seconds"]["scratch"] = float(max(0.0, time.perf_counter() - t_scratch))
        del soda

        # Freeze and atomically persist ALL three weights BEFORE GODAS may be opened.
        models = {
            "pre": pre_model,
            "post": model,
            "scratch": scratch_model,
        }
        saved_weights = active_backend.freeze_and_save_weights(models, run_dir)
        for stage in STAGES:
            fname = saved_weights.get(stage)
            if fname != WEIGHT_FILENAMES[stage]:
                raise RuntimeError(f"Unexpected saved weight name for {stage}: {fname!r}")
            wpath = run_dir / fname
            if not wpath.is_file() or wpath.stat().st_size <= 0:
                raise IOError(f"Weight snapshot missing or empty before evaluation: {wpath}")
        record["weights"] = dict(saved_weights)
        record["weights_saved_before_eval"] = True

        if is_smoke_mode:
            record["elapsed_seconds"]["eval"] = 0.0
            record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - total_start))
            record["status"] = "smoke_completed"
            record["error"] = None
            atomic_write_json(run_dir / "run.json", record)
            print(f"Smoke/synthetic run completed without opening GODAS: {run_dir}", flush=True)
            return record

        # Formal evaluation on GODAS (only permitted after weights_saved_before_eval is True).
        if not record["weights_saved_before_eval"]:
            raise RuntimeError("Invariant violated: weights must be saved before GODAS evaluation")

        t_eval = time.perf_counter()
        godas = active_backend.load_source(
            data_dir=data_dir,
            source="GODAS",
            smoke=False,
            synthetic=False,
            seed=seed,
        )
        if int(godas[2]) != GODAS_EVAL_ROWS:
            raise ValueError(f"Expected {GODAS_EVAL_ROWS} GODAS rows, got {godas[2]}")

        truth = active_backend.extract_truth(godas)
        eval_batch_size = max(1, int(args.ft_batch_size))
        predictions = {
            stage: active_backend.predict(models[stage], godas, eval_batch_size)
            for stage in STAGES
        }
        atomic_write_predictions_csv(
            run_dir / "predictions.csv",
            years=GODAS_YEARS,
            truth=truth,
            preds=predictions,
        )
        record["elapsed_seconds"]["eval"] = float(max(0.0, time.perf_counter() - t_eval))
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - total_start))
        record["status"] = "completed"
        record["error"] = None
        atomic_write_json(run_dir / "run.json", record)
        print(f"Completed formal DJF run: {run_dir}", flush=True)
        return record

    except Exception as exc:
        if created_run_dir:
            _cleanup_tmp_files(run_dir)
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - total_start))
            try:
                atomic_write_json(run_dir / "run.json", record)
            except Exception:
                pass
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate one DJF Niño3.4 factorial run (lead=7, months=3)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Directory containing archived CMIP5/SODA/GODAS NetCDF files (not needed for --synthetic).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Root directory where {spatial}-{temporal}-{seed}/ will be created.",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Task index 0..17 (mutually exclusive with --spatial/--temporal/--seed).",
    )
    parser.add_argument(
        "--spatial",
        choices=SPATIALS,
        default=None,
        help="Spatial encoder (cnn, unet, fno).",
    )
    parser.add_argument(
        "--temporal",
        choices=TEMPORALS,
        default=None,
        help="Temporal module (lstm, transformer).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=None,
        help="Random seed (42, 43, 44).",
    )
    parser.add_argument("--threads", type=int, default=_default_threads())
    parser.add_argument("--pre-epochs", type=int, default=DEFAULT_PRE_EPOCHS)
    parser.add_argument("--ft-epochs", type=int, default=DEFAULT_FT_EPOCHS)
    parser.add_argument("--pre-batch-size", type=int, default=DEFAULT_PRE_BATCH_SIZE)
    parser.add_argument("--ft-batch-size", type=int, default=DEFAULT_FT_BATCH_SIZE)
    parser.add_argument("--pre-lr", type=float, default=DEFAULT_PRE_LR)
    parser.add_argument("--ft-lr", type=float, default=DEFAULT_FT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Read only first 8 rows of CMIP5/SODA, run 1 epoch each, never open GODAS.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use in-memory synthetic CMIP5/SODA tensors, run 1 epoch each, never open disk data or GODAS.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip only verified completed runs of the same mode; never skip or overwrite failed/incomplete runs.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        resolve_task(
            task_id=args.task_id,
            spatial=args.spatial,
            temporal=args.temporal,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if not args.synthetic and args.data is None:
        parser.error("--data is required unless --synthetic is specified.")

    if min(
        args.threads,
        args.pre_epochs,
        args.ft_epochs,
        args.pre_batch_size,
        args.ft_batch_size,
    ) < 1:
        parser.error("threads, epoch counts, and batch sizes must be positive integers.")

    if not (math.isfinite(args.pre_lr) and args.pre_lr > 0.0):
        parser.error("--pre-lr must be finite and positive.")
    if not (math.isfinite(args.ft_lr) and args.ft_lr > 0.0):
        parser.error("--ft-lr must be finite and positive.")
    if not (math.isfinite(args.weight_decay) and args.weight_decay >= 0.0):
        parser.error("--weight-decay must be finite and non-negative.")
    if not (math.isfinite(args.grad_clip) and args.grad_clip > 0.0):
        parser.error("--grad-clip must be finite and positive.")

    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
