"""Independent read-only replay and aggregate metrics verifier for seasonal residual Nino3.4 runs.

Replays the 5-variant seasonal residual experiment (``ocean``, ``joint``, ``both``,
``shift``, ``both_shift``) plus the fixed seasonal ocean baseline (``raw``) across
test years 2000..2017, ocean seeds (42, 43, 44), and adapter seeds (101, 102, 103).

Replay formula for each adapted variant and checkpoint step (20, 60, 120):
    pred = P + (f(Adapter(z, x_test)) - f(z))

where ``P`` is the reference per-season fine-tuned ocean forecast (``post`` from
``L07-Mxx-Sxx/predictions.csv``), ``z`` is the frozen pooled backbone token sequence,
and ``f`` is ``backbone.decode``. Test inputs are never shifted, including for
``shift`` and ``both_shift``.

Independence boundary:
- Reuses shared validation, standardization, and backbone loading helpers from
  ``validation.replay_multimodal``.
- Never imports or calls ``scripts.seasonal_residual`` or
  ``scripts.score_seasonal_residual``.
- Strictly read-only: never creates, modifies, or deletes any file.
- Pure-Python top-level imports: ``numpy``, ``torch``, and adapter modules are
  imported lazily inside functions.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_multimodal as rm  # noqa: E402

# Re-exported shared constants from validation.replay_multimodal.
LEAD_MONTHS = rm.LEAD_MONTHS
TRAIN_FIRST_YEAR = rm.TRAIN_FIRST_YEAR
TRAIN_LAST_YEAR = rm.TRAIN_LAST_YEAR
N_MONTHS = rm.N_MONTHS
TEST_YEARS = rm.TEST_YEARS
OCEAN_SEEDS = rm.OCEAN_SEEDS
ADAPTER_SEEDS = rm.ADAPTER_SEEDS
STEPS = rm.STEPS
PRIMARY_STEP = rm.PRIMARY_STEP
N_TASKS = rm.N_TASKS
N_ENSEMBLE_MEMBERS = rm.N_ENSEMBLE_MEMBERS
SEASONS = rm.SEASONS
ALL_SEASON_NAMES = rm.ALL_SEASON_NAMES
EXPECTED_N_YEARS = rm.EXPECTED_N_YEARS
EXPECTED_WINDOWS_ALL = rm.EXPECTED_WINDOWS_ALL
EXPECTED_BASE_MEMBERS = rm.EXPECTED_BASE_MEMBERS
EXPECTED_PRED_HEADER = rm.EXPECTED_PRED_HEADER
EXPECTED_METRICS_HEADER = rm.EXPECTED_METRICS_HEADER
REPLAY_TOL = rm.REPLAY_TOL
TRUTH_TOL = rm.TRUTH_TOL
CROSS_MEMBER_TRUTH_TOL = rm.CROSS_MEMBER_TRUTH_TOL
METRICS_TOL = rm.METRICS_TOL

# Re-exported shared helper/exception.
VerificationError = rm.VerificationError
assigned_years = rm.assigned_years

# Residual experiment manifest and architecture constants.
EXPECTED_SCHEMA_VERSION = "seasonal-residual-run-v1"
EXPECTED_ADAPTERS_SCHEMA = "seasonal-residual-adapters-v1"
EXPECTED_CODE_KEYS: Tuple[str, ...] = rm.EXPECTED_CODE_KEYS + (
    "seasonal_residual.py",
    "score_grid.py",
)
BACKBONE_FROZEN_STAGES: Tuple[str, ...] = (
    "loaded",
    "pre_save",
    "post_save",
    "post_replay",
)
ZERO_INIT_KEYS: Tuple[str, ...] = (
    "max_z_abs_diff",
    "max_delta_abs_diff",
    "max_pred_abs_diff",
)
ZERO_INIT_PRED_TOL = 1e-5

RESIDUAL_VARIANTS: Tuple[str, ...] = ("ocean", "joint", "both", "shift", "both_shift")
RESIDUAL_BASE_VARIANTS: Tuple[str, ...] = ("ocean", "joint", "shift")
RESIDUAL_PHYSICAL_VARIANTS: Tuple[str, ...] = ("both", "both_shift")
RESIDUAL_PHYSICAL_SET: Set[str] = set(RESIDUAL_PHYSICAL_VARIANTS)
EXPECTED_VAR_STEPS: List[Tuple[str, int]] = (
    [("raw", 0)]
    + [(variant, step) for variant in RESIDUAL_VARIANTS for step in STEPS]
)
EXPECTED_PRED_ROWS = N_MONTHS * len(EXPECTED_VAR_STEPS)  # 12 * 16 = 192
EXPECTED_METRICS_ROWS = len(EXPECTED_VAR_STEPS) * len(ALL_SEASON_NAMES)  # 16 * 13 = 208
EXPECTED_RESIDUAL_TRAINABLE: Dict[str, int] = {
    "raw": 0,
    "ocean": 292,
    "joint": 520,
    "both": 746,
    "shift": 520,
    "both_shift": 746,
}
EXPECTED_ADAPTERS_KEYS: Tuple[str, ...] = (
    "schema_version",
    "task_id",
    "year",
    "ocean_seed",
    "adapter_seed",
    "lead",
    "smoke",
    "variants",
    "steps",
    "primary_step",
    "scale",
    "adapters",
)
BUFFER_TOL = 1e-6

# Verify agreement with replay_multimodal trainable parameter table at load time.
for _v_name, _v_count in EXPECTED_RESIDUAL_TRAINABLE.items():
    if rm.EXPECTED_TRAINABLE_PARAMS.get(_v_name) != _v_count:
        raise VerificationError(
            f"Trainable parameter contract mismatch for {_v_name}"
        )

_TAGGED_YEAR_RE = re.compile(r"Y(?:19|20)\d{2}")
_BARE_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_UNSET: Any = object()


class _SanitizedArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises VerificationError so CLI errors stay sanitized."""

    def error(self, message: str) -> None:
        raise VerificationError(message)


def sanitize_error(exc: BaseException, forbidden_paths: Sequence[Path]) -> str:
    """Return a single-line sanitized error without paths, usernames, or year numbers."""
    msg = rm._sanitize_error(exc, forbidden_paths)
    msg = _TAGGED_YEAR_RE.sub("Y<year>", msg)
    msg = _BARE_YEAR_RE.sub("<year>", msg)
    msg = re.sub(r"\s+", " ", msg).strip()
    return msg[:400]


def _is_plain_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_not_failed(directory: Path, label: str) -> None:
    failed_path = directory / "failed.json"
    if failed_path.exists() or failed_path.is_symlink():
        raise VerificationError(f"failed.json present in {label}")


def _validate_variants_list(value: Any, label: str) -> List[str]:
    if not isinstance(value, list) or len(value) != len(RESIDUAL_VARIANTS):
        raise VerificationError(f"Invalid variants list for {label}")
    if not all(isinstance(item, str) for item in value):
        raise VerificationError(f"Non-string variant entry for {label}")
    if len(set(value)) != len(RESIDUAL_VARIANTS) or set(value) != set(RESIDUAL_VARIANTS):
        raise VerificationError(f"Variants set mismatch for {label}")
    return list(value)


def _validate_steps_list(value: Any, label: str) -> List[int]:
    if (
        not isinstance(value, list)
        or not all(rm._is_exact_int(item) for item in value)
        or value != list(STEPS)
    ):
        raise VerificationError(f"Steps list mismatch for {label}")
    return list(value)


def _is_tensor_finite(torch_mod: Any, tensor: Any) -> bool:
    if tensor.is_complex():
        return bool(torch_mod.isfinite(torch_mod.view_as_real(tensor)).all().item())
    if tensor.is_floating_point():
        return bool(torch_mod.isfinite(tensor).all().item())
    return True


def _assert_expected_shape(
    torch_mod: Any,
    tensor: Any,
    expected_shape: Tuple[int, ...],
    label: str,
) -> None:
    if (
        not isinstance(tensor, torch_mod.Tensor)
        or tuple(tensor.shape) != expected_shape
        or not _is_tensor_finite(torch_mod, tensor)
    ):
        raise VerificationError(f"Invalid tensor output for {label}")


def _load_reference_forecasts_with_shas(
    reference_dir: Path,
    base_fields: Mapping[str, Any],
) -> Tuple[Dict[Tuple[int, int, int], float], Dict[Tuple[int, int], str]]:
    """Load and validate all 36 seasonal reference directories (full 34-year span)."""
    ref_root = Path(reference_dir)
    rm._require_dir(ref_root, "reference_dir")
    truth_all = base_fields["truth"]
    required_cols = ("year", "truth", "post")
    expected_all_years = set(range(TRAIN_FIRST_YEAR, TRAIN_LAST_YEAR + 1))
    ref_post: Dict[Tuple[int, int, int], float] = {}
    ref_pred_shas: Dict[Tuple[int, int], str] = {}

    for ocean_seed in OCEAN_SEEDS:
        ref_code_sha: Any = _UNSET
        for month in range(1, N_MONTHS + 1):
            label = f"reference_M{month:02d}_S{ocean_seed}"
            entry_dir = ref_root / f"L{LEAD_MONTHS:02d}-M{month:02d}-S{ocean_seed}"
            rm._require_dir(entry_dir, label)
            _check_not_failed(entry_dir, label)

            meta = rm._load_json_dict(entry_dir / "run.json", f"{label}_run_json")
            if meta.get("status") != "completed":
                raise VerificationError(f"{label} run.json status must be completed")
            if meta.get("smoke") is not False:
                raise VerificationError(f"{label} run.json smoke must be false")
            if "error" in meta and meta["error"] is not None:
                raise VerificationError(f"{label} run.json error must be null")
            if not rm._is_exact_int(meta.get("lead")) or meta["lead"] != LEAD_MONTHS:
                raise VerificationError(f"{label} run.json lead mismatch")
            if not rm._is_exact_int(meta.get("seed")) or meta["seed"] != ocean_seed:
                raise VerificationError(f"{label} run.json seed mismatch")

            has_month = "month" in meta
            has_start_month = "start_month" in meta
            if not has_month and not has_start_month:
                raise VerificationError(f"{label} run.json missing month field")
            if has_month and (
                not rm._is_exact_int(meta["month"]) or meta["month"] != month
            ):
                raise VerificationError(f"{label} run.json month mismatch")
            if has_start_month and (
                not rm._is_exact_int(meta["start_month"])
                or meta["start_month"] != month
            ):
                raise VerificationError(f"{label} run.json start_month mismatch")

            cur_code_sha: Optional[Dict[str, str]] = None
            if "code_sha256" in meta:
                raw_code = meta["code_sha256"]
                if (
                    not isinstance(raw_code, dict)
                    or not raw_code
                    or not all(
                        isinstance(k, str) and rm._is_valid_sha256(v)
                        for k, v in raw_code.items()
                    )
                ):
                    raise VerificationError(f"{label} run.json code_sha256 malformed")
                cur_code_sha = dict(raw_code)
            if ref_code_sha is _UNSET:
                ref_code_sha = cur_code_sha
            elif cur_code_sha != ref_code_sha:
                raise VerificationError(
                    f"{label} run.json code_sha256 inconsistent across months"
                )

            pred_path = entry_dir / "predictions.csv"
            rm._require_regular_file(pred_path, f"{label}_predictions_csv")
            actual_pred_sha = rm._sha256_file(pred_path)
            if "predictions_sha256" in meta:
                recorded_pred_sha = meta["predictions_sha256"]
                if (
                    not rm._is_valid_sha256(recorded_pred_sha)
                    or recorded_pred_sha != actual_pred_sha
                ):
                    raise VerificationError(f"{label} predictions.csv SHA-256 mismatch")
            ref_pred_shas[(ocean_seed, month)] = actual_pred_sha

            seen_years: Set[int] = set()
            with pred_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                try:
                    header = next(reader)
                except StopIteration as exc:
                    raise VerificationError(f"{label} predictions.csv is empty") from exc
                if (
                    not header
                    or not all(isinstance(col, str) and bool(col) for col in header)
                    or len(set(header)) != len(header)
                ):
                    raise VerificationError(f"{label} predictions.csv invalid header")
                col_idx = {name: idx for idx, name in enumerate(header)}
                for req_col in required_cols:
                    if req_col not in col_idx:
                        raise VerificationError(
                            f"{label} predictions.csv missing required column {req_col}"
                        )

                y_col = col_idx["year"]
                t_col = col_idx["truth"]
                p_col = col_idx["post"]
                m_col = col_idx.get("month")
                lead_col = col_idx.get("lead")
                seed_col = col_idx.get("seed")
                ocean_seed_col = col_idx.get("ocean_seed")
                pre_col = col_idx.get("pre")
                expected_ncols = len(header)

                for row in reader:
                    if len(row) != expected_ncols:
                        raise VerificationError(
                            f"{label} predictions.csv row column count mismatch"
                        )
                    y_val = rm._parse_int_cell(row[y_col], f"{label}.year")
                    if y_val not in expected_all_years:
                        raise VerificationError(
                            f"{label} predictions.csv year out of expected range"
                        )
                    if y_val in seen_years:
                        raise VerificationError(f"{label} predictions.csv duplicate year")
                    seen_years.add(y_val)

                    if m_col is not None:
                        row_month = rm._parse_int_cell(row[m_col], f"{label}.month")
                        if row_month != month:
                            raise VerificationError(f"{label} predictions.csv month mismatch")
                    if lead_col is not None:
                        row_lead = rm._parse_int_cell(row[lead_col], f"{label}.lead")
                        if row_lead != LEAD_MONTHS:
                            raise VerificationError(f"{label} predictions.csv lead mismatch")
                    if seed_col is not None:
                        row_seed = rm._parse_int_cell(row[seed_col], f"{label}.seed")
                        if row_seed != ocean_seed:
                            raise VerificationError(f"{label} predictions.csv seed mismatch")
                    if ocean_seed_col is not None:
                        row_oseed = rm._parse_int_cell(
                            row[ocean_seed_col], f"{label}.ocean_seed"
                        )
                        if row_oseed != ocean_seed:
                            raise VerificationError(
                                f"{label} predictions.csv ocean_seed mismatch"
                            )
                    if pre_col is not None:
                        rm._parse_float_cell(row[pre_col], f"{label}.pre")

                    truth_val = rm._parse_float_cell(row[t_col], f"{label}.truth")
                    post_val = rm._parse_float_cell(row[p_col], f"{label}.post")

                    flat_idx = (y_val - TRAIN_FIRST_YEAR) * N_MONTHS + (month - 1)
                    expected_truth = float(truth_all[flat_idx])
                    if abs(truth_val - expected_truth) > TRUTH_TOL:
                        raise VerificationError(
                            f"{label} predictions.csv truth mismatch"
                        )

                    ref_post[(ocean_seed, month, y_val)] = post_val

            if seen_years != expected_all_years:
                raise VerificationError(f"{label} predictions.csv missing required years")

    return ref_post, ref_pred_shas


def load_reference_forecasts(
    reference_dir: Path,
    base_fields: Mapping[str, Any],
) -> Dict[Tuple[int, int, int], float]:
    """Load and validate all 36 seasonal reference ocean forecast directories.

    Validates ``L07-M01-S42`` through ``L07-M12-S44`` manifests and CSV outputs,
    checks per-year, per-month truth against ``base_fields["truth"]`` for all 34
    years (1984..2017), and returns ``{(ocean_seed, month, year): post}``.
    Does not load or inspect ``post.pt`` inside reference directories.
    """
    ref_post, _ = _load_reference_forecasts_with_shas(reference_dir, base_fields)
    return ref_post


def _validate_optional_residual_extras(meta: Mapping[str, Any]) -> None:
    if "error" in meta and meta["error"] is not None:
        raise VerificationError("task run.json error must be null")
    if "synthetic" in meta and meta["synthetic"] is not False:
        raise VerificationError("task run.json synthetic must be false")

    if "backbone_frozen_checks" in meta:
        frozen = meta["backbone_frozen_checks"]
        if (
            not isinstance(frozen, dict)
            or set(frozen.keys()) != set(BACKBONE_FROZEN_STAGES)
            or any(frozen[stage] is not True for stage in BACKBONE_FROZEN_STAGES)
        ):
            raise VerificationError("task run.json backbone_frozen_checks invalid")

    if "param_counts" in meta:
        pcounts = meta["param_counts"]
        if not isinstance(pcounts, dict) or set(pcounts.keys()) != set(RESIDUAL_VARIANTS):
            raise VerificationError("task run.json param_counts keys mismatch")
        for var, entry in pcounts.items():
            if not isinstance(entry, dict) or set(entry.keys()) != {"total", "trainable"}:
                raise VerificationError(f"task run.json param_counts malformed for {var}")
            tot, trn = entry["total"], entry["trainable"]
            if not (rm._is_exact_int(tot) and rm._is_exact_int(trn)):
                raise VerificationError(f"task run.json param_counts non-int for {var}")
            if trn != EXPECTED_RESIDUAL_TRAINABLE[var] or tot < trn:
                raise VerificationError(f"task run.json param_counts invalid for {var}")

    if "zero_init_checks" in meta:
        zchecks = meta["zero_init_checks"]
        if not isinstance(zchecks, dict) or set(zchecks.keys()) != set(RESIDUAL_VARIANTS):
            raise VerificationError("task run.json zero_init_checks keys mismatch")
        for var, entry in zchecks.items():
            if not isinstance(entry, dict) or set(entry.keys()) != set(ZERO_INIT_KEYS):
                raise VerificationError(
                    f"task run.json zero_init_checks malformed for {var}"
                )
            zd = entry["max_z_abs_diff"]
            dd = entry["max_delta_abs_diff"]
            pd = entry["max_pred_abs_diff"]
            if not _is_plain_number(zd) or float(zd) != 0.0:
                raise VerificationError(
                    f"task run.json zero_init_checks max_z_abs_diff invalid for {var}"
                )
            if not _is_plain_number(dd) or not (0.0 <= float(dd) <= ZERO_INIT_PRED_TOL):
                raise VerificationError(
                    f"task run.json zero_init_checks max_delta_abs_diff invalid for {var}"
                )
            if not _is_plain_number(pd) or not (0.0 <= float(pd) <= ZERO_INIT_PRED_TOL):
                raise VerificationError(
                    f"task run.json zero_init_checks max_pred_abs_diff invalid for {var}"
                )

    if "reference_truth_max_abs_diff" in meta:
        ref_tdiff = meta["reference_truth_max_abs_diff"]
        if not _is_plain_number(ref_tdiff) or not (0.0 <= float(ref_tdiff) <= TRUTH_TOL):
            raise VerificationError(
                "task run.json reference_truth_max_abs_diff out of range"
            )


def _validate_task_run_json(
    task_dir: Path,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    base_fields_sha: str,
    phys_fields_sha: str,
    post_sha: str,
    consistency: Optional[Dict[str, Any]],
    check_adapters_sha: bool,
    ref_pred_shas: Mapping[Tuple[int, int], str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate one task directory manifest strictly and enforce cross-task consistency."""
    if not isinstance(ref_pred_shas, Mapping):
        raise VerificationError("Internal error: ref_pred_shas is required")

    rm._require_dir(task_dir, "task_dir")
    _check_not_failed(task_dir, "task directory")

    meta = rm._load_json_dict(task_dir / "run.json", "task_run_json")
    expected_task_id = (year - 2000) * 9 + (ocean_seed - 42) * 3 + (adapter_seed - 101)
    expected_task_name = f"Y{year}-S{ocean_seed}-A{adapter_seed}"
    expected_n_train = (year - 1985) * N_MONTHS

    ctx: Dict[str, Any] = {} if consistency is None else dict(consistency)
    ref_shas_by_seed: Dict[int, Dict[str, str]] = {
        k: dict(v) for k, v in ctx.get("ref_shas_by_seed", {}).items()
    }
    ctx["ref_shas_by_seed"] = ref_shas_by_seed

    if meta.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise VerificationError("task run.json schema_version mismatch")
    if meta.get("adapters_schema") != EXPECTED_ADAPTERS_SCHEMA:
        raise VerificationError("task run.json adapters_schema mismatch")
    if meta.get("status") != "completed":
        raise VerificationError("task run.json status must be completed")
    if meta.get("smoke") is not False:
        raise VerificationError("task run.json smoke must be false")
    if not rm._is_exact_int(meta.get("task_id")) or meta["task_id"] != expected_task_id:
        raise VerificationError("task run.json task_id mismatch")
    if meta.get("task_name") != expected_task_name:
        raise VerificationError("task run.json task_name mismatch")
    if not rm._is_exact_int(meta.get("year")) or meta["year"] != year:
        raise VerificationError("task run.json year mismatch")
    if not rm._is_exact_int(meta.get("ocean_seed")) or meta["ocean_seed"] != ocean_seed:
        raise VerificationError("task run.json ocean_seed mismatch")
    if (
        not rm._is_exact_int(meta.get("adapter_seed"))
        or meta["adapter_seed"] != adapter_seed
    ):
        raise VerificationError("task run.json adapter_seed mismatch")
    if not rm._is_exact_int(meta.get("lead")) or meta["lead"] != LEAD_MONTHS:
        raise VerificationError("task run.json lead mismatch")

    variants = _validate_variants_list(meta.get("variants"), "task run.json")
    if "variants" not in ctx:
        ctx["variants"] = variants
    elif variants != ctx["variants"]:
        raise VerificationError("task run.json variants inconsistent across tasks")

    _validate_steps_list(meta.get("steps"), "task run.json")
    if (
        not rm._is_exact_int(meta.get("primary_step"))
        or meta["primary_step"] != PRIMARY_STEP
    ):
        raise VerificationError("task run.json primary_step mismatch")
    if not rm._is_exact_int(meta.get("n_train")) or meta["n_train"] != expected_n_train:
        raise VerificationError("task run.json n_train mismatch")
    if not rm._is_exact_int(meta.get("n_test")) or meta["n_test"] != N_MONTHS:
        raise VerificationError("task run.json n_test mismatch")
    if (
        not rm._is_exact_int(meta.get("train_end_year"))
        or meta["train_end_year"] != year - 2
    ):
        raise VerificationError("task run.json train_end_year mismatch")
    if (
        not rm._is_exact_int(meta.get("prediction_rows"))
        or meta["prediction_rows"] != EXPECTED_PRED_ROWS
    ):
        raise VerificationError("task run.json prediction_rows mismatch")

    code_sha = meta.get("code_sha256")
    if (
        not isinstance(code_sha, dict)
        or set(code_sha.keys()) != set(EXPECTED_CODE_KEYS)
        or not all(rm._is_valid_sha256(code_sha[k]) for k in EXPECTED_CODE_KEYS)
    ):
        raise VerificationError("task run.json code_sha256 malformed")
    if "code_sha256" not in ctx:
        ctx["code_sha256"] = dict(code_sha)
    elif code_sha != ctx["code_sha256"]:
        raise VerificationError("task run.json code_sha256 inconsistent across tasks")

    if (
        not rm._is_valid_sha256(meta.get("fields_sha256"))
        or meta["fields_sha256"] != base_fields_sha
    ):
        raise VerificationError("task run.json fields_sha256 mismatch")
    if (
        not rm._is_valid_sha256(meta.get("physical_fields_sha256"))
        or meta["physical_fields_sha256"] != phys_fields_sha
    ):
        raise VerificationError("task run.json physical_fields_sha256 mismatch")
    if (
        not rm._is_valid_sha256(meta.get("post_sha256"))
        or meta["post_sha256"] != post_sha
    ):
        raise VerificationError("task run.json post_sha256 mismatch")

    # Strictly require the 12 same-seed reference CSV SHA-256 digests.
    expected_ref_sha: Dict[str, str] = {}
    for month in range(1, N_MONTHS + 1):
        key = (ocean_seed, month)
        if key not in ref_pred_shas:
            raise VerificationError("Internal error: missing reference CSV digest")
        expected_ref_sha[f"L{LEAD_MONTHS:02d}-M{month:02d}-S{ocean_seed}"] = (
            ref_pred_shas[key]
        )

    recorded_ref_sha = meta.get("reference_sha256")
    if (
        not isinstance(recorded_ref_sha, dict)
        or set(recorded_ref_sha.keys()) != set(expected_ref_sha.keys())
        or not all(rm._is_valid_sha256(v) for v in recorded_ref_sha.values())
    ):
        raise VerificationError("task run.json reference_sha256 malformed")
    if recorded_ref_sha != expected_ref_sha:
        raise VerificationError("task run.json reference_sha256 digest mismatch")
    prev_ref_sha = ref_shas_by_seed.get(ocean_seed)
    if prev_ref_sha is None:
        ref_shas_by_seed[ocean_seed] = dict(recorded_ref_sha)
    elif recorded_ref_sha != prev_ref_sha:
        raise VerificationError(
            "task run.json reference_sha256 inconsistent across tasks"
        )

    _validate_optional_residual_extras(meta)

    pred_path = task_dir / "predictions.csv"
    rm._require_regular_file(pred_path, "predictions_csv")
    actual_pred_sha = rm._sha256_file(pred_path)
    if (
        not rm._is_valid_sha256(meta.get("predictions_sha256"))
        or meta["predictions_sha256"] != actual_pred_sha
    ):
        raise VerificationError("task predictions.csv SHA-256 mismatch")

    recorded_adapters_sha = meta.get("adapters_sha256")
    if not rm._is_valid_sha256(recorded_adapters_sha):
        raise VerificationError("task run.json adapters_sha256 malformed")
    if check_adapters_sha:
        adapters_path = task_dir / "adapters.pt"
        rm._require_regular_file(adapters_path, "adapters_pt")
        actual_adapters_sha = rm._sha256_file(adapters_path)
        if recorded_adapters_sha != actual_adapters_sha:
            raise VerificationError("task adapters.pt SHA-256 mismatch")

    return meta, ctx


def _validate_adapters_payload(
    torch_mod: Any,
    payload: Any,
    task_id: int,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    expected_scale: Any,
    expected_variants: Optional[Sequence[str]] = None,
) -> Tuple[Any, Dict[str, Dict[int, Mapping[str, Any]]], str]:
    """Strictly validate all 12 keys, scale, and finiteness of ``adapters.pt``."""
    if not isinstance(payload, Mapping):
        raise VerificationError("adapters.pt payload must be a mapping")
    if set(payload.keys()) != set(EXPECTED_ADAPTERS_KEYS):
        raise VerificationError("adapters.pt top-level keys mismatch")

    if payload.get("schema_version") != EXPECTED_ADAPTERS_SCHEMA:
        raise VerificationError("adapters.pt schema_version mismatch")
    if not rm._is_exact_int(payload.get("task_id")) or payload["task_id"] != task_id:
        raise VerificationError("adapters.pt task_id mismatch")
    if not rm._is_exact_int(payload.get("year")) or payload["year"] != year:
        raise VerificationError("adapters.pt year mismatch")
    if (
        not rm._is_exact_int(payload.get("ocean_seed"))
        or payload["ocean_seed"] != ocean_seed
    ):
        raise VerificationError("adapters.pt ocean_seed mismatch")
    if (
        not rm._is_exact_int(payload.get("adapter_seed"))
        or payload["adapter_seed"] != adapter_seed
    ):
        raise VerificationError("adapters.pt adapter_seed mismatch")
    if not rm._is_exact_int(payload.get("lead")) or payload["lead"] != LEAD_MONTHS:
        raise VerificationError("adapters.pt lead mismatch")
    if payload.get("smoke") is not False:
        raise VerificationError("adapters.pt smoke must be false")

    pt_variants = _validate_variants_list(payload.get("variants"), "adapters.pt")
    if expected_variants is not None and pt_variants != list(expected_variants):
        raise VerificationError("adapters.pt variants mismatch")

    _validate_steps_list(payload.get("steps"), "adapters.pt")
    if (
        not rm._is_exact_int(payload.get("primary_step"))
        or payload["primary_step"] != PRIMARY_STEP
    ):
        raise VerificationError("adapters.pt primary_step mismatch")

    loaded_scale = payload.get("scale")
    if not isinstance(loaded_scale, torch_mod.Tensor):
        raise VerificationError("adapters.pt scale must be a Tensor")
    if loaded_scale.dtype != torch_mod.float32 or tuple(loaded_scale.shape) != (32,):
        raise VerificationError("adapters.pt scale dtype/shape mismatch")
    if not _is_tensor_finite(torch_mod, loaded_scale):
        raise VerificationError("adapters.pt scale contains non-finite values")
    scale_err = float(
        torch_mod.max(torch_mod.abs(loaded_scale - expected_scale)).item()
    )
    if not math.isfinite(scale_err) or scale_err > REPLAY_TOL:
        raise VerificationError("adapters.pt scale exceeds tolerance")

    adapters = payload.get("adapters")
    if not isinstance(adapters, Mapping) or set(adapters.keys()) != set(
        RESIDUAL_VARIANTS
    ):
        raise VerificationError("adapters.pt adapters keys mismatch")

    expected_step_set = set(STEPS)
    validated: Dict[str, Dict[int, Mapping[str, Any]]] = {}
    for variant in RESIDUAL_VARIANTS:
        step_map = adapters[variant]
        if not isinstance(step_map, Mapping):
            raise VerificationError(f"adapters.pt step map invalid for {variant}")
        if not all(rm._is_exact_int(k) for k in step_map.keys()):
            raise VerificationError(f"adapters.pt non-int step key for {variant}")
        if set(step_map.keys()) != expected_step_set:
            raise VerificationError(f"adapters.pt step keys mismatch for {variant}")

        validated_steps: Dict[int, Mapping[str, Any]] = {}
        for step in STEPS:
            state = step_map[step]
            if not isinstance(state, Mapping) or len(state) == 0:
                raise VerificationError(
                    f"adapters.pt empty state dict for {variant}:{step}"
                )
            for t_key, t_val in state.items():
                if not isinstance(t_key, str) or not isinstance(
                    t_val, torch_mod.Tensor
                ):
                    raise VerificationError(
                        f"adapters.pt non-tensor entry in {variant}:{step}"
                    )
                if not _is_tensor_finite(torch_mod, t_val):
                    raise VerificationError(
                        f"adapters.pt non-finite tensor in {variant}:{step}"
                    )
            validated_steps[step] = state
        validated[variant] = validated_steps

    return loaded_scale, validated, EXPECTED_ADAPTERS_SCHEMA


def _load_and_validate_adapter(
    torch_mod: Any,
    adapter: Any,
    state: Mapping[str, Any],
    variant: str,
) -> int:
    """Strictly validate state keys, shapes, dtypes, and fixed buffers before loading."""
    expected_state = adapter.state_dict()
    if set(state.keys()) != set(expected_state.keys()):
        raise VerificationError(f"adapters.pt state_dict keys mismatch for {variant}")

    for key, ref_tensor in expected_state.items():
        loaded_tensor = state[key]
        if (
            loaded_tensor.shape != ref_tensor.shape
            or loaded_tensor.dtype != ref_tensor.dtype
        ):
            raise VerificationError(
                f"adapters.pt shape/dtype mismatch for {variant}:{key}"
            )

    for buf_name, ref_buf in adapter.named_buffers():
        loaded_buf = state[buf_name]
        if ref_buf.numel() == 0:
            continue
        if ref_buf.is_complex():
            diff = torch_mod.abs(
                torch_mod.view_as_real(loaded_buf).to(torch_mod.float64)
                - torch_mod.view_as_real(ref_buf).to(torch_mod.float64)
            )
            if float(torch_mod.max(diff).item()) > BUFFER_TOL:
                raise VerificationError(
                    f"adapters.pt buffer mismatch for {variant}:{buf_name}"
                )
        elif ref_buf.is_floating_point():
            diff = torch_mod.abs(
                loaded_buf.to(torch_mod.float64) - ref_buf.to(torch_mod.float64)
            )
            if float(torch_mod.max(diff).item()) > BUFFER_TOL:
                raise VerificationError(
                    f"adapters.pt buffer mismatch for {variant}:{buf_name}"
                )
        elif not bool(torch_mod.equal(loaded_buf, ref_buf)):
            raise VerificationError(
                f"adapters.pt buffer mismatch for {variant}:{buf_name}"
            )

    adapter.load_state_dict(state, strict=True)
    adapter.eval()

    trainable_count = sum(
        int(p.numel()) * (2 if p.is_complex() else 1)
        for p in adapter.parameters()
        if p.requires_grad
    )
    if trainable_count != EXPECTED_RESIDUAL_TRAINABLE[variant]:
        raise VerificationError(f"Trainable parameter count mismatch for {variant}")
    return trainable_count


def parse_predictions_csv(
    path: Path,
    expected_year: int,
    expected_ocean_seed: int,
    expected_adapter_seed: int,
    truth_slice: Sequence[float],
) -> Dict[Tuple[str, int, int], Tuple[float, float]]:
    """Parse and strictly validate one task's ``predictions.csv`` (192 rows)."""
    rm._require_regular_file(path, "predictions_csv")
    if len(truth_slice) != N_MONTHS:
        raise VerificationError("truth_slice must have length 12")

    expected_keys: Set[Tuple[str, int, int]] = {
        (variant, step, month)
        for variant, step in EXPECTED_VAR_STEPS
        for month in range(1, N_MONTHS + 1)
    }
    parsed: Dict[Tuple[str, int, int], Tuple[float, float]] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise VerificationError("predictions.csv is empty") from exc
        if header != EXPECTED_PRED_HEADER:
            raise VerificationError("predictions.csv header mismatch")

        for row in reader:
            if len(row) != 8:
                raise VerificationError("predictions.csv row has wrong column count")
            y_val = rm._parse_int_cell(row[0], "predictions.year")
            m_val = rm._parse_int_cell(row[1], "predictions.month")
            s_val = rm._parse_int_cell(row[2], "predictions.ocean_seed")
            a_val = rm._parse_int_cell(row[3], "predictions.adapter_seed")
            variant = row[4]
            step = rm._parse_int_cell(row[5], "predictions.step")
            truth_val = rm._parse_float_cell(row[6], "predictions.truth")
            pred_val = rm._parse_float_cell(row[7], "predictions.pred")

            if y_val != expected_year:
                raise VerificationError("predictions.csv year mismatch")
            if not (1 <= m_val <= N_MONTHS):
                raise VerificationError("predictions.csv month out of range")
            if s_val != expected_ocean_seed or a_val != expected_adapter_seed:
                raise VerificationError("predictions.csv seed mismatch")

            key = (variant, step, m_val)
            if key not in expected_keys:
                raise VerificationError(
                    "predictions.csv unexpected variant/step/month key"
                )
            if key in parsed:
                raise VerificationError("predictions.csv duplicate row key")

            ref_truth = float(truth_slice[m_val - 1])
            if abs(truth_val - ref_truth) > TRUTH_TOL:
                raise VerificationError("predictions.csv truth mismatch")

            parsed[key] = (truth_val, pred_val)

    if len(parsed) != EXPECTED_PRED_ROWS or set(parsed.keys()) != expected_keys:
        raise VerificationError("predictions.csv missing required rows")
    return parsed


def compute_ensemble_metrics(
    member_preds: Mapping[Tuple[str, int, int, int], Sequence[float]],
    truth_by_ym: Mapping[Tuple[int, int], float],
) -> Dict[Tuple[str, int, str], Dict[str, float]]:
    """Compute ensemble-mean seasonal metrics and equal-weight ``ALL`` row in float64.

    Requires exactly 3 ocean-seed members for ``("raw", 0)`` and 9 ensemble
    members for each adapted ``(variant, step)``.
    """
    np = rm._import_numpy()
    metrics: Dict[Tuple[str, int, str], Dict[str, float]] = {}

    for variant, step in EXPECTED_VAR_STEPS:
        expected_members = (
            EXPECTED_BASE_MEMBERS if variant == "raw" else N_ENSEMBLE_MEMBERS
        )
        seasonal_rows: List[Dict[str, float]] = []
        for m_idx, season in enumerate(SEASONS, start=1):
            p_vals: List[float] = []
            t_vals: List[float] = []
            for year in TEST_YEARS:
                p_key = (variant, step, year, m_idx)
                t_key = (year, m_idx)
                if p_key not in member_preds or t_key not in truth_by_ym:
                    raise VerificationError("Missing ensemble prediction or truth entry")
                members = member_preds[p_key]
                if len(members) != expected_members:
                    raise VerificationError(
                        f"Ensemble member count mismatch for {variant}"
                    )
                p_vals.append(
                    float(
                        np.mean(
                            np.asarray(members, dtype=np.float64),
                            dtype=np.float64,
                        )
                    )
                )
                t_vals.append(float(truth_by_ym[t_key]))

            p_arr = np.asarray(p_vals, dtype=np.float64)
            t_arr = np.asarray(t_vals, dtype=np.float64)
            diff = p_arr - t_arr
            rmse = float(np.sqrt(np.mean(diff ** 2, dtype=np.float64)))
            mae = float(np.mean(np.abs(diff), dtype=np.float64))
            bias = float(np.mean(diff, dtype=np.float64))

            p_c = p_arr - np.mean(p_arr, dtype=np.float64)
            t_c = t_arr - np.mean(t_arr, dtype=np.float64)
            p_var = float(np.mean(p_c ** 2, dtype=np.float64))
            t_var = float(np.mean(t_c ** 2, dtype=np.float64))
            if not (p_var > 0.0 and t_var > 0.0):
                raise VerificationError(
                    "Zero variance encountered while computing metrics"
                )
            r_val = float(
                np.mean(p_c * t_c, dtype=np.float64) / np.sqrt(p_var * t_var)
            )
            sd_ratio = float(np.sqrt(p_var) / np.sqrt(t_var))

            row = {
                "rmse": rmse,
                "r": r_val,
                "mae": mae,
                "bias": bias,
                "sd_ratio": sd_ratio,
            }
            if not bool(
                np.all(np.isfinite(np.asarray(list(row.values()), dtype=np.float64)))
            ):
                raise VerificationError("Non-finite metric computed")
            metrics[(variant, step, season)] = row
            seasonal_rows.append(row)

        all_row = {
            metric_name: float(
                np.mean(
                    np.asarray(
                        [sr[metric_name] for sr in seasonal_rows], dtype=np.float64
                    ),
                    dtype=np.float64,
                )
            )
            for metric_name in ("rmse", "r", "mae", "bias", "sd_ratio")
        }
        if not bool(
            np.all(np.isfinite(np.asarray(list(all_row.values()), dtype=np.float64)))
        ):
            raise VerificationError("Non-finite ALL metric computed")
        metrics[(variant, step, "ALL")] = all_row

    return metrics


def validate_metrics_csv(
    metrics_path: Path,
    expected_metrics: Mapping[Tuple[str, int, str], Dict[str, float]],
    expected_trainable: Optional[Mapping[str, int]] = None,
) -> float:
    """Validate 12-column, 208-row ``scores/metrics.csv`` against recomputed metrics."""
    rm._require_regular_file(metrics_path, "metrics_csv")
    expected_keys = set(expected_metrics.keys())
    if len(expected_keys) != EXPECTED_METRICS_ROWS:
        raise VerificationError("Internal error: expected metrics key count mismatch")

    all_variants = set(RESIDUAL_VARIANTS) | {"raw"}
    trainable_map = (
        dict(EXPECTED_RESIDUAL_TRAINABLE)
        if expected_trainable is None
        else dict(expected_trainable)
    )
    if set(trainable_map.keys()) != all_variants or not all(
        rm._is_exact_int(v) and v >= 0 for v in trainable_map.values()
    ):
        raise VerificationError("Internal error: expected trainable map mismatch")

    seen_raw_keys: Set[Tuple[str, str, str]] = set()
    matched_keys: Set[Tuple[str, int, str]] = set()
    valid_seasons = set(ALL_SEASON_NAMES)
    total_rows = 0
    max_score_err = 0.0

    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise VerificationError("metrics.csv is empty") from exc
        if header != EXPECTED_METRICS_HEADER:
            raise VerificationError("metrics.csv header mismatch")

        for row in reader:
            if len(row) != len(EXPECTED_METRICS_HEADER):
                raise VerificationError("metrics.csv row has wrong column count")
            (
                variant,
                step_str,
                season,
                n_years_str,
                windows_str,
                members_str,
                trainable_str,
                rmse_str,
                r_str,
                mae_str,
                bias_str,
                sd_ratio_str,
            ) = row

            if variant not in all_variants:
                raise VerificationError("metrics.csv unknown variant")
            if season not in valid_seasons:
                raise VerificationError("metrics.csv invalid season")

            step = rm._parse_int_cell(step_str, "metrics.step")
            if variant == "raw":
                if step != 0:
                    raise VerificationError("metrics.csv invalid step for raw")
            elif step not in STEPS:
                raise VerificationError("metrics.csv invalid step for variant")

            raw_key = (variant, step_str, season)
            if raw_key in seen_raw_keys:
                raise VerificationError("metrics.csv duplicate key")
            seen_raw_keys.add(raw_key)

            n_years = rm._parse_int_cell(n_years_str, "metrics.n_years")
            if n_years != EXPECTED_N_YEARS:
                raise VerificationError("metrics.csv n_years mismatch")

            windows = rm._parse_int_cell(windows_str, "metrics.windows")
            expected_windows = (
                EXPECTED_WINDOWS_ALL if season == "ALL" else EXPECTED_N_YEARS
            )
            if windows != expected_windows:
                raise VerificationError("metrics.csv windows mismatch")

            members = rm._parse_int_cell(members_str, "metrics.members")
            expected_members = (
                EXPECTED_BASE_MEMBERS if variant == "raw" else N_ENSEMBLE_MEMBERS
            )
            if members != expected_members:
                raise VerificationError("metrics.csv members mismatch")

            trainable = rm._parse_int_cell(trainable_str, "metrics.trainable")
            if trainable != trainable_map[variant]:
                raise VerificationError("metrics.csv trainable mismatch")

            parsed_vals = {
                "rmse": rm._parse_float_cell(rmse_str, "metrics.rmse"),
                "r": rm._parse_float_cell(r_str, "metrics.r"),
                "mae": rm._parse_float_cell(mae_str, "metrics.mae"),
                "bias": rm._parse_float_cell(bias_str, "metrics.bias"),
                "sd_ratio": rm._parse_float_cell(sd_ratio_str, "metrics.sd_ratio"),
            }
            total_rows += 1

            key = (variant, step, season)
            if key in matched_keys:
                raise VerificationError("metrics.csv duplicate key")
            if key not in expected_metrics:
                raise VerificationError("metrics.csv unexpected row key")
            ref_vals = expected_metrics[key]
            for metric_name in ("rmse", "r", "mae", "bias", "sd_ratio"):
                err = abs(parsed_vals[metric_name] - ref_vals[metric_name])
                if err > max_score_err:
                    max_score_err = err
                if err > METRICS_TOL:
                    raise VerificationError(
                        f"metrics.csv mismatch for {metric_name}"
                    )
            matched_keys.add(key)

    if matched_keys != expected_keys:
        raise VerificationError("metrics.csv missing required rows")
    if total_rows != EXPECTED_METRICS_ROWS:
        raise VerificationError("metrics.csv row count mismatch")
    return max_score_err


def _verify_scores(
    runs_root: Path,
    scores_dir: Path,
    base_fields: Mapping[str, Any],
    base_fields_sha: str,
    phys_fields_sha: str,
    post_shas: Mapping[int, str],
    ref_post: Mapping[Tuple[int, int, int], float],
    ref_pred_shas: Mapping[Tuple[int, int], str],
    consistency: Optional[Dict[str, Any]],
    expected_trainable: Optional[Mapping[str, int]] = None,
) -> float:
    rm._require_dir(scores_dir, "scores_dir")
    _check_not_failed(scores_dir, "scores directory")
    metrics_path = scores_dir / "metrics.csv"
    rm._require_regular_file(metrics_path, "metrics_csv")

    member_preds: Dict[Tuple[str, int, int, int], List[float]] = {
        (variant, step, year, month): []
        for variant, step in EXPECTED_VAR_STEPS
        for year in TEST_YEARS
        for month in range(1, N_MONTHS + 1)
    }
    truth_by_ym: Dict[Tuple[int, int], float] = {}
    n_checked_tasks = 0
    ctx = consistency

    for year in TEST_YEARS:
        start_idx = (year - TRAIN_FIRST_YEAR) * N_MONTHS
        truth_slice = [
            float(base_fields["truth"][start_idx + m - 1])
            for m in range(1, N_MONTHS + 1)
        ]
        truth_refs: Dict[int, List[float]] = {m: [] for m in range(1, N_MONTHS + 1)}

        for ocean_seed in OCEAN_SEEDS:
            raw_by_month: Dict[int, List[float]] = {
                m: [] for m in range(1, N_MONTHS + 1)
            }
            for adapter_seed in ADAPTER_SEEDS:
                task_dir = runs_root / f"Y{year}-S{ocean_seed}-A{adapter_seed}"
                _, ctx = _validate_task_run_json(
                    task_dir=task_dir,
                    year=year,
                    ocean_seed=ocean_seed,
                    adapter_seed=adapter_seed,
                    base_fields_sha=base_fields_sha,
                    phys_fields_sha=phys_fields_sha,
                    post_sha=post_shas[ocean_seed],
                    consistency=ctx,
                    check_adapters_sha=False,
                    ref_pred_shas=ref_pred_shas,
                )
                parsed = parse_predictions_csv(
                    task_dir / "predictions.csv",
                    expected_year=year,
                    expected_ocean_seed=ocean_seed,
                    expected_adapter_seed=adapter_seed,
                    truth_slice=truth_slice,
                )
                for m in range(1, N_MONTHS + 1):
                    t_val, raw_p = parsed[("raw", 0, m)]
                    truth_refs[m].append(t_val)
                    raw_by_month[m].append(raw_p)
                for (variant, step, m), (_, p_val) in parsed.items():
                    if variant != "raw":
                        member_preds[(variant, step, year, m)].append(p_val)
                n_checked_tasks += 1

            for m in range(1, N_MONTHS + 1):
                vals = raw_by_month[m]
                if max(vals) - min(vals) > REPLAY_TOL:
                    raise VerificationError(
                        "raw predictions inconsistent across adapter seeds"
                    )
                expected_raw = ref_post[(ocean_seed, m, year)]
                for raw_val in vals:
                    if abs(raw_val - expected_raw) > REPLAY_TOL:
                        raise VerificationError(
                            "raw prediction mismatch against reference forecast"
                        )
                # Use the symmetric mean of the 3 verified raw CSV values for this ocean seed.
                member_preds[("raw", 0, year, m)].append(float(sum(vals) / len(vals)))

        for m in range(1, N_MONTHS + 1):
            t_vals = truth_refs[m]
            if max(t_vals) - min(t_vals) > CROSS_MEMBER_TRUTH_TOL:
                raise VerificationError(
                    "CSV truth values inconsistent across ensemble members"
                )
            truth_by_ym[(year, m)] = float(sum(t_vals) / len(t_vals))

    if n_checked_tasks != N_TASKS:
        raise VerificationError("Unexpected task count during scores verification")
    expected_metrics = compute_ensemble_metrics(member_preds, truth_by_ym)
    return validate_metrics_csv(
        metrics_path,
        expected_metrics,
        expected_trainable=expected_trainable,
    )


def verify_replay(
    runs_root: Path,
    fields_path: Path,
    physical_fields_path: Path,
    pooled_dir: Path,
    reference_dir: Path,
    scores_dir: Optional[Path] = None,
    shard_count: int = 1,
    shard_index: int = 0,
    threads: int = 1,
) -> Dict[str, Any]:
    """Run independent residual replay verification across assigned shard years."""
    years = assigned_years(shard_count, shard_index)
    np = rm._import_numpy()
    torch = rm._import_torch()
    FusionAdapter, PhysicalAdapter, all_variants = rm._import_models()
    all_var_set = set(all_variants)
    if not set(RESIDUAL_BASE_VARIANTS).issubset(all_var_set):
        raise VerificationError("Residual base variants missing from models.multimodal")
    if not set(RESIDUAL_PHYSICAL_VARIANTS).issubset(all_var_set):
        raise VerificationError(
            "Residual physical variants missing from models.physical"
        )
    rm._configure_torch(torch, threads)

    runs_root = Path(runs_root)
    fields_path = Path(fields_path)
    physical_fields_path = Path(physical_fields_path)
    pooled_dir = Path(pooled_dir)
    reference_dir = Path(reference_dir)
    rm._require_dir(runs_root, "runs_root")

    base_fields, base_fields_sha = rm.validate_base_fields(fields_path)
    phys_fields, phys_fields_sha = rm.validate_physical_fields(physical_fields_path)
    post_shas = rm._validate_pooled_metadata(pooled_dir)
    backbones = rm._load_pooled_backbones(pooled_dir)
    ref_post, ref_pred_shas = _load_reference_forecasts_with_shas(
        reference_dir, base_fields
    )

    n_tasks = 0
    n_weights = 0
    n_predictions = 0
    max_replay_err = 0.0
    consistency: Optional[Dict[str, Any]] = None
    observed_trainable: Dict[str, int] = {}

    ocean_all = base_fields["ocean"]
    month_all = base_fields["month"]
    truth_all = base_fields["truth"]

    with torch.no_grad():
        for year in years:
            atm_fold = rm.standardize_atm_test(base_fields, year)
            phys_fold = rm.standardize_physical_test(
                phys_fields, year, base_fields=base_fields
            )
            train_idx = atm_fold["train"]
            test_idx = atm_fold["test"]

            if not np.array_equal(train_idx, phys_fold["train"]) or not np.array_equal(
                test_idx, phys_fold["test"]
            ):
                raise VerificationError("Base and physical fold indices mismatch")

            truth_test_list = [float(truth_all[int(idx)]) for idx in test_idx]
            # Test inputs are never shifted, including for shift and both_shift.
            slp_test_t = torch.from_numpy(
                np.ascontiguousarray(atm_fold["slp"], dtype=np.float32)
            )
            olr_test_t = torch.from_numpy(
                np.ascontiguousarray(atm_fold["olr"], dtype=np.float32)
            )
            olr5_test_t = torch.from_numpy(
                np.ascontiguousarray(atm_fold["olr5"], dtype=np.float32)
            )
            soi_test_t = torch.from_numpy(
                np.ascontiguousarray(atm_fold["soi"], dtype=np.float32)
            )
            wind_test_t = torch.from_numpy(
                np.ascontiguousarray(phys_fold["wind"], dtype=np.float32)
            )
            days_test_t = torch.from_numpy(
                np.ascontiguousarray(phys_fold["days"], dtype=np.int64)
            )
            salt_test_t = torch.from_numpy(
                np.ascontiguousarray(phys_fold["salt"], dtype=np.float32)
            )

            for ocean_seed in OCEAN_SEEDS:
                backbone = backbones[ocean_seed]
                z_train = rm._cache_tokens(
                    np, torch, backbone, ocean_all[train_idx], month_all[train_idx]
                )
                z_test = rm._cache_tokens(
                    np, torch, backbone, ocean_all[test_idx], month_all[test_idx]
                )
                expected_scale = rm._compute_expected_scale(torch, z_train)
                base_pooled = backbone.decode(z_test)
                _assert_expected_shape(
                    torch, base_pooled, (N_MONTHS,), "backbone base_pooled output"
                )

                p_ref_vals = [
                    ref_post[(ocean_seed, m, year)] for m in range(1, N_MONTHS + 1)
                ]
                p_ref_t = torch.tensor(p_ref_vals, dtype=torch.float32)

                for adapter_seed in ADAPTER_SEEDS:
                    task_id = (
                        (year - 2000) * 9
                        + (ocean_seed - 42) * 3
                        + (adapter_seed - 101)
                    )
                    task_dir = runs_root / f"Y{year}-S{ocean_seed}-A{adapter_seed}"
                    _, consistency = _validate_task_run_json(
                        task_dir=task_dir,
                        year=year,
                        ocean_seed=ocean_seed,
                        adapter_seed=adapter_seed,
                        base_fields_sha=base_fields_sha,
                        phys_fields_sha=phys_fields_sha,
                        post_sha=post_shas[ocean_seed],
                        consistency=consistency,
                        check_adapters_sha=True,
                        ref_pred_shas=ref_pred_shas,
                    )

                    adapters_path = task_dir / "adapters.pt"
                    payload = torch.load(
                        str(adapters_path), map_location="cpu", weights_only=True
                    )
                    expected_variants = (
                        None if consistency is None else consistency.get("variants")
                    )
                    _, validated_adapters, _ = _validate_adapters_payload(
                        torch,
                        payload,
                        task_id=task_id,
                        year=year,
                        ocean_seed=ocean_seed,
                        adapter_seed=adapter_seed,
                        expected_scale=expected_scale,
                        expected_variants=expected_variants,
                    )

                    parsed_preds = parse_predictions_csv(
                        task_dir / "predictions.csv",
                        expected_year=year,
                        expected_ocean_seed=ocean_seed,
                        expected_adapter_seed=adapter_seed,
                        truth_slice=truth_test_list,
                    )

                    for m in range(1, N_MONTHS + 1):
                        err = abs(p_ref_vals[m - 1] - parsed_preds[("raw", 0, m)][1])
                        if err > max_replay_err:
                            max_replay_err = err
                        if err > REPLAY_TOL:
                            raise VerificationError("Raw prediction replay mismatch")
                    n_predictions += N_MONTHS

                    for variant in RESIDUAL_VARIANTS:
                        is_physical = variant in RESIDUAL_PHYSICAL_SET
                        for step in STEPS:
                            if is_physical:
                                adapter = PhysicalAdapter(
                                    variant, init_seed=adapter_seed
                                )
                            else:
                                adapter = FusionAdapter(
                                    variant, init_seed=adapter_seed
                                )
                            trainable_count = _load_and_validate_adapter(
                                torch,
                                adapter,
                                validated_adapters[variant][step],
                                variant,
                            )
                            prev_trainable = observed_trainable.get(variant)
                            if prev_trainable is None:
                                observed_trainable[variant] = trainable_count
                            elif prev_trainable != trainable_count:
                                raise VerificationError(
                                    f"Inconsistent trainable parameter count for {variant}"
                                )

                            if is_physical:
                                z_out = adapter(
                                    z_test,
                                    slp_test_t,
                                    olr_test_t,
                                    olr5_test_t,
                                    soi_test_t,
                                    expected_scale,
                                    wind_test_t,
                                    days_test_t,
                                    salt_test_t,
                                )
                            else:
                                z_out = adapter(
                                    z_test,
                                    slp_test_t,
                                    olr_test_t,
                                    olr5_test_t,
                                    soi_test_t,
                                    expected_scale,
                                )
                            _assert_expected_shape(
                                torch, z_out, (N_MONTHS, 3, 32), f"{variant}:{step} z_out"
                            )

                            adapted_pred = backbone.decode(z_out)
                            _assert_expected_shape(
                                torch,
                                adapted_pred,
                                (N_MONTHS,),
                                f"{variant}:{step} adapted_pred",
                            )

                            # Residual forecast formula: P + (f(Adapter(z)) - f(z)).
                            pred = p_ref_t + (adapted_pred - base_pooled)
                            _assert_expected_shape(
                                torch, pred, (N_MONTHS,), f"{variant}:{step} pred"
                            )

                            for m in range(1, N_MONTHS + 1):
                                err = abs(
                                    float(pred[m - 1].item())
                                    - parsed_preds[(variant, step, m)][1]
                                )
                                if err > max_replay_err:
                                    max_replay_err = err
                                if err > REPLAY_TOL:
                                    raise VerificationError(
                                        f"Replay mismatch for {variant}:{step}"
                                    )
                            n_weights += 1
                            n_predictions += N_MONTHS

                    n_tasks += 1

    max_score_err: Optional[float] = None
    if scores_dir is not None:
        if set(observed_trainable.keys()) == set(RESIDUAL_VARIANTS):
            expected_trainable: Dict[str, int] = dict(observed_trainable)
            expected_trainable["raw"] = 0
        elif not years:
            expected_trainable = dict(EXPECTED_RESIDUAL_TRAINABLE)
        else:
            raise VerificationError("Incomplete observed trainable parameter counts")
        max_score_err = _verify_scores(
            runs_root=runs_root,
            scores_dir=Path(scores_dir),
            base_fields=base_fields,
            base_fields_sha=base_fields_sha,
            phys_fields_sha=phys_fields_sha,
            post_shas=post_shas,
            ref_post=ref_post,
            ref_pred_shas=ref_pred_shas,
            consistency=consistency,
            expected_trainable=expected_trainable,
        )

    return {
        "years": len(years),
        "tasks": n_tasks,
        "weights": n_weights,
        "predictions": n_predictions,
        "max_err": max_replay_err,
        "max_score_err": max_score_err,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = _SanitizedArgumentParser(
        description="Independently replay and verify seasonal residual Nino3.4 runs."
    )
    parser.add_argument(
        "--runs-root", type=Path, required=True, help="Root of 162 task dirs."
    )
    parser.add_argument(
        "--fields", type=Path, required=True, help="Path to base fields.npz."
    )
    parser.add_argument(
        "--physical-fields",
        type=Path,
        required=True,
        help="Path to physical fields.npz.",
    )
    parser.add_argument(
        "--pooled", type=Path, required=True, help="Root of pooled S42..S44 dirs."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Root of 36 reference L07-Mxx-Sxx dirs.",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=None,
        help="Optional scores directory containing metrics.csv.",
    )
    parser.add_argument(
        "--shard-count", type=int, default=1, help="Number of shards (>= 1)."
    )
    parser.add_argument(
        "--shard-index", type=int, default=0, help="Shard index in [0, count)."
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="CPU threads for PyTorch (>= 1)."
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    forbidden: List[Path] = []
    try:
        args = _build_parser().parse_args(argv)
        forbidden = [
            args.runs_root,
            args.fields,
            args.physical_fields,
            args.pooled,
            args.reference,
        ]
        if args.scores is not None:
            forbidden.append(args.scores)
        summary = verify_replay(
            runs_root=args.runs_root,
            fields_path=args.fields,
            physical_fields_path=args.physical_fields,
            pooled_dir=args.pooled,
            reference_dir=args.reference,
            scores_dir=args.scores,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
            threads=args.threads,
        )
        score_str = (
            "skipped"
            if summary["max_score_err"] is None
            else f"{summary['max_score_err']:.3e}"
        )
        sys.stdout.write(
            f"PASS years={summary['years']} tasks={summary['tasks']} "
            f"weights={summary['weights']} predictions={summary['predictions']} "
            f"max_err={summary['max_err']:.3e} max_score_err={score_str}\n"
        )
        return 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code
    except Exception as exc:
        sys.stderr.write(f"FAIL {sanitize_error(exc, forbidden)}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
