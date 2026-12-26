"""Independent read-only replay and statistical audit for runs/duration-v1.

Mode 1 (--kind weights):
  Re-reads raw GODAS NetCDF only (where variable "pr" is the archived Nino3.4
  3-month label, NOT precipitation), checks directory completeness across all
  396 tasks, validates run.json manifests and SHA-256 digests, strictly loads
  CPU weights (fno_tf / drop_tf), and replays predictions within atol.
  Supports deterministic sharding via --part i --parts N.

Mode 2 (--kind stats):
  Unsharded read-only recomputation of paired.csv (272 rows), cells.csv
  (1,320 rows), summary.csv (170 rows), and seeds.csv (459 rows) from the 6
  raw upstream sources (grid.npz, duration-v1, lead-v1, controls-v1, size-v1,
  anchored-v1), including seed-first averaging, 17 scopes, 16 paired contrasts
  (15 pairs + interaction), direct chunked circular block bootstrap marginal
  and simultaneous 95% CIs, and cross-run parity diagnostics.

Strictly read-only; lazy-imports numpy, torch, and audit_budget_stats.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from validation import replay_lead_controls as rlc  # noqa: E402
from validation import replay_size as rsz  # noqa: E402

SCHEMA_VERSION = "duration_v1"
LEADS: Tuple[int, ...] = tuple(range(13, 24))
MONTHS: Tuple[int, ...] = tuple(range(1, 13))
SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
SEEDS: Tuple[int, ...] = (42, 43, 44)
MATCH48_LEADS: Tuple[int, ...] = (15, 18, 21, 23)
NEW84_LEADS: Tuple[int, ...] = (13, 14, 16, 17, 19, 20, 22)
SIZE_CELLS: Tuple[Tuple[int, int], ...] = ((15, 4), (15, 12), (21, 4), (21, 12))
BASE_STAGES: Tuple[str, ...] = ("plain08_pre", "plain08_ft", "drop08_pre", "drop08_ft")
EXTRA_STAGES: Tuple[str, ...] = ("drop24_pre", "drop24_ft")
ALL_STAGES: Tuple[str, ...] = BASE_STAGES + EXTRA_STAGES
REQUIRED_CODE_FILES: Tuple[str, ...] = (
    "scripts/train_duration.py",
    "scripts/train_djf.py",
    "scripts/train_grid.py",
    "scripts/lead_controls.py",
    "models/lead_controls.py",
    "models/factorial.py",
)
IGNORED_DIRS: Tuple[str, ...] = ("logs", "smoke")

EXPECTED_PARAMS = 75155
PRE_EPOCHS_PLAIN = 8
PRE_EPOCHS_DROP_SHORT = 8
PRE_EPOCHS_DROP_LONG = 24
FT_EPOCHS = 10
PRE_BATCH_SIZE = 128
FT_BATCH_SIZE = rlc.BATCH_SIZE
PRE_LR = 0.002
FT_LR = 0.0005
WEIGHT_DECAY = 0.0001
GRAD_CLIP = 1.0
DEFAULT_ATOL = 2e-5
PARITY_TOL = 2e-5
TRUTH_TOL = 1e-6
POINT_TOL = 1e-8
CI_TOL = 1e-7
TINY = 1e-12
DEFAULT_DRAWS = 10000
DEFAULT_BLOCK = 3
DEFAULT_BOOT_SEED = 20261225
DEFAULT_CHUNK = 200

PAIRED_METHODS: Tuple[str, ...] = ("drop08", "plain08", "drop24", "plain24", "xro_early", "ham")
INTERACTION_KEY: Tuple[str, str] = ("drop08-plain08", "drop24-plain24")
ALL_METHOD_STAGES: Tuple[Tuple[str, str], ...] = (
    ("drop08", "pre"), ("drop08", "ft"),
    ("plain08", "pre"), ("plain08", "ft"),
    ("drop24", "pre"), ("drop24", "ft"),
    ("plain24", "pre"), ("plain24", "ft"),
    ("xro_early", "ref"), ("ham", "ref"),
)
SEED_METHOD_STAGES: Tuple[Tuple[str, str], ...] = tuple(
    ms for ms in ALL_METHOD_STAGES if ms[0] != "ham"
)

PAIRED_HEADER: Tuple[str, ...] = (
    "scope", "a", "b", "cells", "n_years", "block_years", "draws",
    "delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high",
    "delta_r", "r_low", "r_high",
)
CELLS_HEADER: Tuple[str, ...] = (
    "lead", "month", "season", "method", "stage", "n_years", "r", "rmse", "bias", "sd_ratio",
)
SUMMARY_HEADER: Tuple[str, ...] = (
    "scope", "method", "stage", "cells", "n_years", "r", "rmse", "bias", "sd_ratio",
)
SEEDS_HEADER: Tuple[str, ...] = (
    "scope", "method", "stage", "seed", "cells", "n_years", "r", "rmse",
)

DurationTask = NamedTuple(
    "DurationTask",
    [("task_id", int), ("lead", int), ("month", int), ("seed", int), ("run_rel", str)],
)


def expected_stages(lead: int) -> Tuple[str, ...]:
    rlc._req(rlc._is_int(lead) and lead in LEADS, "invalid lead: %r" % (lead,))
    if lead in NEW84_LEADS:
        return BASE_STAGES + EXTRA_STAGES
    return BASE_STAGES


def expected_tasks() -> List[DurationTask]:
    return [
        DurationTask(
            rlc.encode_task_id(lead, month, seed),
            lead,
            month,
            seed,
            "L%02d-M%02d-S%d" % (lead, month, seed),
        )
        for lead in LEADS
        for month in MONTHS
        for seed in SEEDS
    ]


def calendar_spec(lead: int, month: int) -> Dict[str, Any]:
    rlc._req(
        rlc._is_int(lead) and lead in LEADS and rlc._is_int(month) and month in MONTHS,
        "invalid lead/month: lead=%r month=%r" % (lead, month),
    )
    cal = rlc.calendar_spec(lead, month)
    start, end = cal["input_slice"]
    k = month - 1
    rlc._req(
        start == 23 - lead + k
        and end == start + 3
        and 0 <= start < end <= rlc.RECORD_MONTHS
        and (24 + k + 1) - (end - 1) == lead
        and cal["col"] == k,
        "calendar_spec cross-check failed for lead=%d month=%d" % (lead, month),
    )
    return cal


def build_scopes() -> List[Tuple[str, List[int]]]:
    """Return 17 (scope_name, flat_cell_indices) pairs over the 11x12 grid."""
    size_set = set(SIZE_CELLS)
    n_m = len(MONTHS)
    grid_pairs = [(li, mi, LEADS[li], MONTHS[mi], li * n_m + mi) for li in range(len(LEADS)) for mi in range(n_m)]
    scopes: List[Tuple[str, List[int]]] = [
        ("ALL", [idx for _, _, _, _, idx in grid_pairs]),
        ("OTHER128", [idx for _, _, L, M, idx in grid_pairs if (L, M) not in size_set]),
        ("NEW84", [idx for _, _, L, _, idx in grid_pairs if L in NEW84_LEADS]),
        ("MATCH48", [idx for _, _, L, _, idx in grid_pairs if L in MATCH48_LEADS]),
        ("L13-18", [idx for _, _, L, _, idx in grid_pairs if 13 <= L <= 18]),
        ("L19-23", [idx for _, _, L, _, idx in grid_pairs if 19 <= L <= 23]),
    ]
    for li, L in enumerate(LEADS):
        scopes.append(("L%02d" % L, [li * n_m + mi for mi in range(n_m)]))
    return scopes


def build_paired_contrasts() -> List[Tuple[str, str]]:
    """Return the 16 contrasts per scope: 15 ordered method pairs + interaction."""
    pairs = [
        (PAIRED_METHODS[i], PAIRED_METHODS[j])
        for i in range(len(PAIRED_METHODS))
        for j in range(i + 1, len(PAIRED_METHODS))
    ]
    pairs.append(INTERACTION_KEY)
    return pairs


def check_runs_root(runs_root: Path, tasks: Sequence[DurationTask]) -> None:
    rlc._req(len(tasks) > 0, "expected task list is empty")
    rlc._req(runs_root.is_dir(), "--runs-root is not a directory")
    want = {t.run_rel for t in tasks}
    have = {p.name for p in runs_root.iterdir() if not (p.name in IGNORED_DIRS and p.is_dir())}
    rlc._req(have == want, "runs_root mismatch: %d missing, %d extra" % (len(want - have), len(have - want)))
    for task in tasks:
        rd = runs_root / task.run_rel
        rlc._req(rd.is_dir() and not (rd / "failed.json").exists(), "%s missing dir or has failed.json" % task.run_rel)


def validate_manifest(info: Dict[str, Any], task: DurationTask) -> None:
    rlc._req(isinstance(info, dict), "%s: manifest is not an object" % task.run_rel)
    stages = expected_stages(task.lead)
    rlc._req(rlc._is_int(task.month) and task.month in MONTHS, "%s: bad task month" % task.run_rel)

    # Optional hygiene/calendar fields if present.
    if "smoke" in info:
        rlc._req(info["smoke"] is False, "%s: smoke must be False" % task.run_rel)
    if "synthetic" in info:
        rlc._req(info["synthetic"] is False, "%s: synthetic must be False" % task.run_rel)
    if "error" in info:
        rlc._req(info["error"] is None, "%s: error must be None" % task.run_rel)
    if "predictions_file" in info:
        rlc._req(info["predictions_file"] == "predictions.npz", "%s: bad predictions_file" % task.run_rel)
    if "input_slice" in info or "target_months" in info:
        cal = calendar_spec(task.lead, task.month)
        if "input_slice" in info:
            rlc._req(rlc._int_list_eq(info["input_slice"], cal["input_slice"]), "%s: bad input_slice" % task.run_rel)
        if "target_months" in info:
            rlc._req(rlc._int_list_eq(info["target_months"], cal["target_months"]), "%s: bad target_months" % task.run_rel)

    # Required top-level fields.
    rlc._req(
        info.get("schema_version") == SCHEMA_VERSION
        and info.get("status") == "completed"
        and info.get("season") == SEASONS[task.month - 1]
        and info.get("weights_saved_before_eval") is True,
        "%s: invalid manifest header/status" % task.run_rel,
    )
    for key, want in (
        ("task_id", task.task_id),
        ("lead", task.lead),
        ("month", task.month),
        ("seed", task.seed),
        ("parameters", EXPECTED_PARAMS),
        ("months", rlc.INPUT_MONTHS),
        ("n_eval", rlc.GODAS_EVAL_ROWS),
        ("ft_epochs", FT_EPOCHS),
        ("pre_batch_size", PRE_BATCH_SIZE),
        ("ft_batch_size", FT_BATCH_SIZE),
        ("threads", 1),
    ):
        rlc._req(rlc._is_int(info.get(key)) and info[key] == want, "%s: bad %s" % (task.run_rel, key))
    for key, want in (
        ("pre_lr", PRE_LR),
        ("ft_lr", FT_LR),
        ("weight_decay", WEIGHT_DECAY),
        ("grad_clip", GRAD_CLIP),
    ):
        rlc._req(rlc._close(info.get(key), want), "%s: bad %s" % (task.run_rel, key))

    nt = info.get("n_train")
    rlc._req(
        isinstance(nt, dict) and set(nt) == {"CMIP5", "SODA"}
        and rlc._is_int(nt["CMIP5"]) and nt["CMIP5"] == rlc.CMIP5_ROWS
        and rlc._is_int(nt["SODA"]) and nt["SODA"] == rlc.SODA_ROWS,
        "%s: bad n_train" % task.run_rel,
    )

    drop_pre_ep = PRE_EPOCHS_DROP_LONG if task.lead in NEW84_LEADS else PRE_EPOCHS_DROP_SHORT
    pe = info.get("pre_epochs")
    rlc._req(
        isinstance(pe, dict) and set(pe) == {"plain", "drop"}
        and rlc._is_int(pe["plain"]) and pe["plain"] == PRE_EPOCHS_PLAIN
        and rlc._is_int(pe["drop"]) and pe["drop"] == drop_pre_ep,
        "%s: bad pre_epochs" % task.run_rel,
    )

    want_mse_lens: Dict[str, int] = {
        "plain_pre": PRE_EPOCHS_PLAIN,
        "drop_pre": drop_pre_ep,
        "plain08_ft": FT_EPOCHS,
        "drop08_ft": FT_EPOCHS,
    }
    if task.lead in NEW84_LEADS:
        want_mse_lens["drop24_ft"] = FT_EPOCHS
    mse = info.get("train_mse")
    rlc._req(isinstance(mse, dict) and set(mse) == set(want_mse_lens), "%s: bad train_mse keys" % task.run_rel)
    for key, n_ep in want_mse_lens.items():
        seq = mse[key]
        rlc._req(
            isinstance(seq, list) and len(seq) == n_ep
            and all(rlc._is_num(x) and float(x) >= 0.0 for x in seq),
            "%s: bad train_mse[%s]" % (task.run_rel, key),
        )

    want_weights = {st: "%s.pt" % st for st in stages}
    rlc._req(info.get("weights") == want_weights, "%s: bad weights mapping" % task.run_rel)

    wsha, osha, csha = info.get("weight_sha256"), info.get("output_sha256"), info.get("code_sha256")
    rlc._req(
        isinstance(wsha, dict) and set(wsha) == set(stages)
        and all(rsz._is_hex64(v) for v in wsha.values()),
        "%s: bad weight_sha256" % task.run_rel,
    )
    rlc._req(
        isinstance(osha, dict) and set(osha) == {"predictions.npz"}
        and rsz._is_hex64(osha["predictions.npz"]),
        "%s: bad output_sha256" % task.run_rel,
    )
    rlc._req(
        isinstance(csha, dict) and set(REQUIRED_CODE_FILES).issubset(csha)
        and all(isinstance(k, str) and bool(k) and k == k.strip() and rsz._is_hex64(v) for k, v in csha.items()),
        "%s: bad code_sha256" % task.run_rel,
    )


def _load_duration_npz(path: Path, stages: Sequence[str], run_rel: str) -> Dict[str, Any]:
    import numpy as np

    want_keys = {"years", "truth"} | set(stages)
    with np.load(str(path), allow_pickle=False) as npz:
        rlc._req(set(npz.files) == want_keys, "%s: predictions.npz keys mismatch" % run_rel)
        arrs = {k: np.array(npz[k], copy=True) for k in want_keys}
    years = arrs["years"]
    rlc._req(
        years.dtype == np.int32
        and years.shape == (rlc.GODAS_EVAL_ROWS,)
        and bool(np.array_equal(years, np.asarray(rlc.GODAS_YEARS, dtype=np.int32))),
        "%s: invalid years axis" % run_rel,
    )
    for key in ("truth",) + tuple(stages):
        arr = arrs[key]
        rlc._req(
            arr.dtype == np.float64
            and arr.shape == (rlc.GODAS_EVAL_ROWS,)
            and bool(np.isfinite(arr).all()),
            "%s: invalid %s array" % (run_rel, key),
        )
    return arrs


# --------------------------------------------------------------------------- Mode 1: weights replay
def verify_weights(
    runs_root: Path,
    data_dir: Path,
    *,
    part: int = 0,
    parts: int = 1,
    atol: float = DEFAULT_ATOL,
) -> Dict[str, Any]:
    rlc._req(rlc._is_num(atol) and float(atol) >= 0.0, "--atol must be finite and >= 0")
    runs_root, data_dir = Path(runs_root), Path(data_dir)
    tol = float(atol)
    all_tasks = expected_tasks()
    shard = rlc.shard_tasks(all_tasks, part, parts)
    check_runs_root(runs_root, all_tasks)

    import numpy as np
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    # Read raw GODAS only; NetCDF "pr" is the archived Nino3.4 3-month label, NOT precipitation.
    godas_rows = range(rlc.GODAS_SKIP, rlc.GODAS_ROWS)
    godas_x = rlc._read_nc(data_dir / rlc.INPUT_FILES["GODAS"], rlc.GODAS_ROWS, godas_rows, rlc.CHANNELS["GODAS"])
    godas_y = rlc._read_nc(data_dir / rlc.LABEL_FILES["GODAS"], rlc.GODAS_ROWS, godas_rows)

    cell_x: Dict[Tuple[int, int], Any] = {}
    cell_y: Dict[Tuple[int, int], Any] = {}
    for task in shard:
        cell = (task.lead, task.month)
        if cell not in cell_x:
            cal = calendar_spec(task.lead, task.month)
            s0, s1 = cal["input_slice"]
            cell_x[cell] = godas_x[:, s0:s1]
            cell_y[cell] = godas_y[:, cal["col"]].astype(np.float64)

    max_truth_err, max_pred_err, weights_replayed = 0.0, 0.0, 0
    code_variants = set()
    max_stage_err: Dict[str, float] = {st: 0.0 for st in ALL_STAGES}

    for task in shard:
        rd = runs_root / task.run_rel
        info = rlc.load_json_strict(rd / "run.json")
        validate_manifest(info, task)
        code_variants.add(json.dumps(info["code_sha256"], sort_keys=True))
        rlc._req(len(code_variants) == 1, "%s: code_sha256 inconsistent across tasks" % task.run_rel)

        stages = expected_stages(task.lead)
        pp = rd / "predictions.npz"
        rlc._req(
            pp.is_file() and pp.stat().st_size > 0
            and rlc._sha256_file(pp) == info["output_sha256"]["predictions.npz"],
            "%s: predictions.npz missing or sha256 mismatch" % task.run_rel,
        )
        arrs = _load_duration_npz(pp, stages, task.run_rel)
        cell = (task.lead, task.month)
        truth_err = float(np.max(np.abs(arrs["truth"] - cell_y[cell])))
        rlc._req(math.isfinite(truth_err) and truth_err <= tol, "%s: truth mismatch %.2e" % (task.run_rel, truth_err))
        max_truth_err = max(max_truth_err, truth_err)

        for stage in stages:
            wp = rd / ("%s.pt" % stage)
            rlc._req(
                wp.is_file() and wp.stat().st_size > 0
                and rlc._sha256_file(wp) == info["weight_sha256"][stage],
                "%s: %s.pt missing or sha256 mismatch" % (task.run_rel, stage),
            )
            variant = "fno_tf" if stage.startswith("plain") else "drop_tf"
            model = rlc._load_model_strict("controls", variant, wp)
            pred = rlc._predict_batches(model, cell_x[cell])
            err = float(np.max(np.abs(pred - arrs[stage])))
            rlc._req(math.isfinite(err) and err <= tol, "%s: %s replay mismatch %.2e" % (task.run_rel, stage, err))
            max_stage_err[stage] = max(max_stage_err[stage], err)
            max_pred_err = max(max_pred_err, err)
            weights_replayed += 1

    return {
        "kind": "weights",
        "part": part,
        "parts": parts,
        "tasks": len(shard),
        "expected_total": len(all_tasks),
        "weights_replayed": weights_replayed,
        "atol": tol,
        "max_truth_err": max_truth_err,
        "max_pred_err": max_pred_err,
        "max_stage_err": max_stage_err,
    }


# --------------------------------------------------------------------------- Mode 2: stats audit
def _full_cell_metrics(pred: Any, truth: Any) -> Tuple[Any, Any, Any, Any]:
    """Compute per-cell (r, rmse, bias, sd_ratio) along the last axis (float64, ddof=0)."""
    import numpy as np

    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    rlc._req(
        p.ndim >= 1 and t.ndim >= 1 and p.shape[-1] > 0 and p.shape[-1] == t.shape[-1]
        and bool(np.isfinite(p).all()) and bool(np.isfinite(t).all()),
        "bad metric inputs",
    )
    diff = p - t
    pd = p - p.mean(axis=-1, keepdims=True)
    td = t - t.mean(axis=-1, keepdims=True)
    sp = np.sqrt((pd * pd).mean(axis=-1))
    st = np.sqrt((td * td).mean(axis=-1))
    rlc._req(not bool(np.any(st <= TINY)), "zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sp > TINY, (pd * td).mean(axis=-1) / (sp * st), np.nan)
    rmse = np.sqrt((diff * diff).mean(axis=-1))
    bias = diff.mean(axis=-1)
    sd_ratio = sp / st
    return r, rmse, bias, sd_ratio


def _validate_upstream_meta(
    info: Dict[str, Any],
    schema: str,
    lead: int,
    month: int,
    seed: int,
    task_id: int,
    label: str,
    *,
    variant: Optional[str] = None,
) -> List[float]:
    rlc._req(
        info.get("schema_version") == schema
        and info.get("status") == "completed"
        and info.get("smoke") is False
        and (variant is None or info.get("variant") == variant),
        "%s: invalid run.json header" % label,
    )
    if "error" in info:
        rlc._req(info["error"] is None, "%s: run.json error is not None" % label)
    for k, want in (("lead", lead), ("month", month), ("seed", seed), ("task_id", task_id)):
        rlc._req(rlc._is_int(info.get(k)) and info[k] == want, "%s: bad run.json %s" % (label, k))
    tm = info.get("train_mse")
    rlc._req(
        isinstance(tm, dict) and isinstance(tm.get("pre"), list) and len(tm["pre"]) == 24
        and all(rlc._is_num(x) and float(x) >= 0.0 for x in tm["pre"]),
        "%s: bad train_mse[pre]" % label,
    )
    return [float(x) for x in tm["pre"][:8]]


def verify_stats(
    runs_root: Path,
    original_dir: Path,
    controls_dir: Path,
    size_dir: Path,
    grid_path: Path,
    anchored_dir: Path,
    scores_dir: Path,
    *,
    part: int = 0,
    parts: int = 1,
    draws: int = DEFAULT_DRAWS,
    block: int = DEFAULT_BLOCK,
    boot_seed: int = DEFAULT_BOOT_SEED,
    chunk: int = DEFAULT_CHUNK,
    horizon_root: Optional[Path] = None,
) -> Dict[str, Any]:
    rlc._req(
        rlc._is_int(part) and rlc._is_int(parts) and part == 0 and parts == 1,
        "--kind stats must run unsharded (--part 0 --parts 1)",
    )
    runs_root, original_dir, controls_dir = Path(runs_root), Path(original_dir), Path(controls_dir)
    size_dir, grid_path, anchored_dir, scores_dir = Path(size_dir), Path(grid_path), Path(anchored_dir), Path(scores_dir)
    horizon_dir = Path(horizon_root) if horizon_root is not None else (anchored_dir.parent / "horizon-v1")
    rlc._req(scores_dir.is_dir(), "--scores is not a directory")
    rlc._req(LEADS == tuple(range(13, 24)) and MONTHS == tuple(range(1, 13)) and SEEDS == (42, 43, 44),
             "stats mode requires canonical 11x12x3 duration geometry")

    import numpy as np
    from validation import audit_budget_stats as abs_mod

    n_l, n_m, n_s, n_y = len(LEADS), len(MONTHS), len(SEEDS), rlc.GODAS_EVAL_ROWS
    n_cells = n_l * n_m
    boot_idx = abs_mod.circular_block_indices(n_y, block, draws, boot_seed)
    rlc._req(rlc._is_int(chunk) and chunk >= 1, "--chunk must be a positive integer")

    # 1. grid.npz (leads 1..23 stored at indices 0..22 -> leads 13..23 are [12:23],
    #    matching anchored-v1's [11:22] on leads 2..23).
    grid = abs_mod.load_grid(grid_path)
    with np.load(str(grid_path), allow_pickle=False) as npz:
        rlc._req(
            "post" in npz.files
            and npz["post"].shape == (23, 12, n_y)
            and npz["post"].dtype == np.float64
            and bool(np.isfinite(npz["post"]).all()),
            "grid.npz[post] malformed",
        )
        grid_post_full = np.array(npz["post"], dtype=np.float64, copy=True)
    grid_truth = grid["truth"][12:23]
    grid_ham = grid["ham"][12:23]
    grid_post = grid_post_full[12:23]

    # 2. runs/duration-v1 (396 tasks, 2,088 weights SHA-verified).
    all_tasks = expected_tasks()
    check_runs_root(runs_root, all_tasks)
    plain08_pre = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    plain08_ft = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    drop08_pre = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    drop08_ft = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    drop24_pre = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    drop24_ft = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    plain24_pre = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    plain24_ft = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)
    xro_early = np.full((n_l, n_m, n_s, n_y), np.nan, dtype=np.float64)

    code_variants = set()
    cell_truth: Dict[Tuple[int, int], Any] = {}
    dur_plain_mse: Dict[Tuple[int, int, int], List[float]] = {}
    dur_drop_mse: Dict[Tuple[int, int, int], List[float]] = {}
    weights_hashed = 0

    for task in all_tasks:
        li, mi, si = task.lead - 13, task.month - 1, SEEDS.index(task.seed)
        rd = runs_root / task.run_rel
        info = rlc.load_json_strict(rd / "run.json")
        validate_manifest(info, task)
        code_variants.add(json.dumps(info["code_sha256"], sort_keys=True))
        rlc._req(len(code_variants) == 1, "%s: code_sha256 inconsistent across tasks" % task.run_rel)

        stages = expected_stages(task.lead)
        pp = rd / "predictions.npz"
        rlc._req(
            pp.is_file() and pp.stat().st_size > 0
            and rlc._sha256_file(pp) == info["output_sha256"]["predictions.npz"],
            "%s: predictions.npz missing or sha256 mismatch" % task.run_rel,
        )
        for stage in stages:
            wp = rd / ("%s.pt" % stage)
            rlc._req(
                wp.is_file() and wp.stat().st_size > 0
                and rlc._sha256_file(wp) == info["weight_sha256"][stage],
                "%s: %s.pt missing or sha256 mismatch" % (task.run_rel, stage),
            )
            weights_hashed += 1

        arrs = _load_duration_npz(pp, stages, task.run_rel)
        t_err = float(np.max(np.abs(arrs["truth"] - grid_truth[li, mi])))
        rlc._req(math.isfinite(t_err) and t_err <= TRUTH_TOL, "%s: truth deviates from grid.npz" % task.run_rel)
        prev = cell_truth.setdefault((task.lead, task.month), arrs["truth"])
        rlc._req(bool(np.array_equal(prev, arrs["truth"])), "%s: truth differs across seeds" % task.run_rel)

        plain08_pre[li, mi, si] = arrs["plain08_pre"]
        plain08_ft[li, mi, si] = arrs["plain08_ft"]
        drop08_pre[li, mi, si] = arrs["drop08_pre"]
        drop08_ft[li, mi, si] = arrs["drop08_ft"]
        if task.lead in NEW84_LEADS:
            drop24_pre[li, mi, si] = arrs["drop24_pre"]
            drop24_ft[li, mi, si] = arrs["drop24_ft"]
        key3 = (task.lead, task.month, task.seed)
        dur_plain_mse[key3] = [float(x) for x in info["train_mse"]["plain_pre"]]
        dur_drop_mse[key3] = [float(x) for x in info["train_mse"]["drop_pre"][:8]]

    # 3. runs/lead-v1 (396 tasks for plain24 + hard check against grid.npz[post]).
    rlc._req(original_dir.is_dir(), "--original is not a directory")
    plain_mse_max, plain_mse_over_tol = 0.0, 0
    for task in all_tasks:
        li, mi, si = task.lead - 13, task.month - 1, SEEDS.index(task.seed)
        rd = original_dir / task.run_rel
        rlc._req(rd.is_dir() and not (rd / "failed.json").exists(), "original/%s missing or failed.json" % task.run_rel)
        info = rlc.load_json_strict(rd / "run.json")
        orig_mse8 = _validate_upstream_meta(
            info, "grid_v1", task.lead, task.month, task.seed, task.task_id, "original/" + task.run_rel,
        )
        pred = rlc.read_pred_csv(rd / "predictions.csv", ("year", "truth", "pre", "post", "scratch"), rlc.GODAS_YEARS)
        t_err = float(np.max(np.abs(pred["truth"] - grid_truth[li, mi])))
        rlc._req(math.isfinite(t_err) and t_err <= TRUTH_TOL, "original/%s truth mismatch" % task.run_rel)
        plain24_pre[li, mi, si] = pred["pre"]
        plain24_ft[li, mi, si] = pred["post"]
        mse_diff = max(abs(a - b) for a, b in zip(dur_plain_mse[(task.lead, task.month, task.seed)], orig_mse8))
        plain_mse_max = max(plain_mse_max, mse_diff)
        if mse_diff > PARITY_TOL:
            plain_mse_over_tol += 1

    plain24_vs_grid = float(np.max(np.abs(plain24_ft.mean(axis=2) - grid_post)))
    rlc._req(
        math.isfinite(plain24_vs_grid) and plain24_vs_grid <= PARITY_TOL,
        "plain24_ft mean vs grid.npz[post] mismatch %.2e" % plain24_vs_grid,
    )

    # 4. runs/controls-v1/drop_tf (144 MATCH48 tasks for drop24).
    ctrl_drop_dir = controls_dir / "drop_tf"
    rlc._req(ctrl_drop_dir.is_dir(), "--controls/drop_tf is not a directory")
    drop_mse_max, drop_mse_over_tol = 0.0, 0
    for lead in MATCH48_LEADS:
        for month in MONTHS:
            for seed in SEEDS:
                li, mi, si = lead - 13, month - 1, SEEDS.index(seed)
                tid = rlc.encode_task_id(lead, month, seed)
                name = "L%02d-M%02d-S%d" % (lead, month, seed)
                rd = ctrl_drop_dir / name
                rlc._req(rd.is_dir() and not (rd / "failed.json").exists(), "controls/drop_tf/%s missing or failed.json" % name)
                info = rlc.load_json_strict(rd / "run.json")
                ctrl_mse8 = _validate_upstream_meta(
                    info, "lead_controls_v1", lead, month, seed, tid, "controls/drop_tf/" + name, variant="drop_tf",
                )
                pred = rlc.read_pred_csv(rd / "predictions.csv", ("year", "truth", "pre", "post"), rlc.GODAS_YEARS)
                t_err = float(np.max(np.abs(pred["truth"] - grid_truth[li, mi])))
                rlc._req(math.isfinite(t_err) and t_err <= TRUTH_TOL, "controls/drop_tf/%s truth mismatch" % name)
                drop24_pre[li, mi, si] = pred["pre"]
                drop24_ft[li, mi, si] = pred["post"]
                mse_diff = max(abs(a - b) for a, b in zip(dur_drop_mse[(lead, month, seed)], ctrl_mse8))
                drop_mse_max = max(drop_mse_max, mse_diff)
                if mse_diff > PARITY_TOL:
                    drop_mse_over_tol += 1

    for name, arr in (
        ("plain08_pre", plain08_pre), ("plain08_ft", plain08_ft),
        ("drop08_pre", drop08_pre), ("drop08_ft", drop08_ft),
        ("drop24_pre", drop24_pre), ("drop24_ft", drop24_ft),
        ("plain24_pre", plain24_pre), ("plain24_ft", plain24_ft),
    ):
        rlc._req(bool(np.isfinite(arr).all()), "%s has missing/non-finite entries" % name)

    # 5. runs/size-v1 (12 tasks parity check against plain08).
    rlc._req(size_dir.is_dir(), "--size is not a directory")
    plain08_vs_size_pre_max, plain08_vs_size_ft_max, size_over_tol = 0.0, 0.0, 0
    for lead, month in SIZE_CELLS:
        for seed in SEEDS:
            li, mi, si = lead - 13, month - 1, SEEDS.index(seed)
            name = "L%02d-M%02d-S%d" % (lead, month, seed)
            rd = size_dir / name
            rlc._req(rd.is_dir() and not (rd / "failed.json").exists(), "size/%s missing or failed.json" % name)
            pp = rd / "predictions.npz"
            rlc._req(pp.is_file() and pp.stat().st_size > 0, "size/%s missing predictions.npz" % name)
            sarrs = rsz._load_predictions_npz(pp, "size/" + name)
            t_err = float(np.max(np.abs(sarrs["truth"] - grid_truth[li, mi])))
            rlc._req(math.isfinite(t_err) and t_err <= TRUTH_TOL, "size/%s truth mismatch" % name)
            pre_diff = float(np.max(np.abs(plain08_pre[li, mi, si] - sarrs["pre08"])))
            ft_diff = float(np.max(np.abs(plain08_ft[li, mi, si] - sarrs["ft08"])))
            plain08_vs_size_pre_max = max(plain08_vs_size_pre_max, pre_diff)
            plain08_vs_size_ft_max = max(plain08_vs_size_ft_max, ft_diff)
            if pre_diff > PARITY_TOL or ft_diff > PARITY_TOL:
                size_over_tol += 1

    rlc._req(
        plain_mse_over_tol == 0 and drop_mse_over_tol == 0 and size_over_tol == 0,
        "cross-run parity drift exceeds %.1e: plain_mse_over_tol=%d (max=%.3e), "
        "drop_mse_over_tol=%d (max=%.3e), size_over_tol=%d (pre_max=%.3e, ft_max=%.3e)"
        % (
            PARITY_TOL, plain_mse_over_tol, plain_mse_max,
            drop_mse_over_tol, drop_mse_max,
            size_over_tol, plain08_vs_size_pre_max, plain08_vs_size_ft_max,
        ),
    )

    # 6. Upstream horizon-v1/xro/S{42,43,44} + anchored-v1/labels/S{42,43,44}
    #    (leads 2..23 stored at 0..21 -> 13..23 at [11:22]).
    hor_xro = horizon_dir / "xro"
    rlc._req(hor_xro.is_dir(), "--horizon/xro is not a directory")
    anc_labels = anchored_dir / "labels"
    rlc._req(anc_labels.is_dir(), "--anchored/labels is not a directory")
    for si, seed in enumerate(SEEDS):
        xdir = hor_xro / ("S%d" % seed)
        rlc._req(
            xdir.is_dir() and not (xdir / "failed.json").exists() and not (xdir / "failed.json").is_symlink(),
            "horizon/xro/S%d missing or failed.json" % seed,
        )
        hrj = xdir / "run.json"
        rlc._req(hrj.is_file() and hrj.stat().st_size > 0, "horizon/xro/S%d missing or empty run.json" % seed)
        hinfo = rlc.load_json_strict(hrj)
        rlc._req(
            hinfo.get("schema_version") == "horizon_v1"
            and hinfo.get("variant") == "xro"
            and rlc._is_int(hinfo.get("seed")) and hinfo["seed"] == seed
            and hinfo.get("status") == "completed"
            and hinfo.get("smoke") is False
            and hinfo.get("error") is None,
            "horizon/xro/S%d bad run.json" % seed,
        )
        hsha = hinfo.get("sha256")
        hw = hsha.get("weights") if isinstance(hsha, dict) else None
        h_pre_sha = hw.get("pre.pt") if isinstance(hw, dict) else None
        rlc._req(rsz._is_hex64(h_pre_sha), "horizon/xro/S%d bad sha256.weights[pre.pt]" % seed)
        hpre = xdir / "pre.pt"
        rlc._req(
            hpre.is_file() and hpre.stat().st_size > 0 and rlc._sha256_file(hpre) == h_pre_sha,
            "horizon/xro/S%d pre.pt missing or sha256 mismatch" % seed,
        )
        h_run_sha = rlc._sha256_file(hrj)

        rd = anc_labels / ("S%d" % seed)
        rlc._req(
            rd.is_dir() and not (rd / "failed.json").exists() and not (rd / "failed.json").is_symlink(),
            "anchored/labels/S%d missing or failed.json" % seed,
        )
        rj = rd / "run.json"
        rlc._req(rj.is_file() and rj.stat().st_size > 0, "anchored/labels/S%d missing or empty run.json" % seed)
        info = rlc.load_json_strict(rj)
        rlc._req(
            info.get("schema_version") == "anchored_v1"
            and info.get("status") == "completed"
            and info.get("mode") == "labels"
            and rlc._is_int(info.get("seed")) and info["seed"] == seed
            and info.get("smoke", False) is False
            and info.get("error") is None,
            "anchored/labels/S%d bad run.json" % seed,
        )
        asha = info.get("sha256")
        aout = asha.get("outputs") if isinstance(asha, dict) else None
        g_sha = aout.get("godas.npz") if isinstance(aout, dict) else None
        rlc._req(rsz._is_hex64(g_sha), "anchored/labels/S%d bad sha256.outputs[godas.npz]" % seed)
        gp = rd / "godas.npz"
        rlc._req(
            gp.is_file() and gp.stat().st_size > 0 and rlc._sha256_file(gp) == g_sha,
            "anchored/labels/S%d godas.npz missing or sha256 mismatch" % seed,
        )
        source_xro = info.get("source_xro")
        rlc._req(
            isinstance(source_xro, dict)
            and source_xro.get("variant") == "xro"
            and rlc._is_int(source_xro.get("seed")) and source_xro["seed"] == seed
            and source_xro.get("run_json_sha256") == h_run_sha
            and source_xro.get("pre_pt_sha256") == h_pre_sha,
            "anchored/labels/S%d source_xro provenance mismatch" % seed,
        )
        src_sha = asha.get("source") if isinstance(asha, dict) else None
        rlc._req(
            isinstance(src_sha, dict)
            and src_sha.get("run.json") == h_run_sha
            and src_sha.get("pre.pt") == h_pre_sha,
            "anchored/labels/S%d sha256.source provenance mismatch" % seed,
        )
        with np.load(str(gp), allow_pickle=False) as npz:
            for key in ("truth", "post_early"):
                rlc._req(
                    key in npz.files
                    and np.issubdtype(npz[key].dtype, np.floating)
                    and npz[key].shape == (22, 12, n_y)
                    and bool(np.isfinite(npz[key]).all()),
                    "anchored/labels/S%d godas.npz[%s] malformed" % (seed, key),
                )
            anc_truth = np.array(npz["truth"][11:22], dtype=np.float64, copy=True)
            anc_pred = np.array(npz["post_early"][11:22], dtype=np.float64, copy=True)
        t_err = float(np.max(np.abs(anc_truth - grid_truth)))
        rlc._req(math.isfinite(t_err) and t_err <= TRUTH_TOL, "anchored/labels/S%d truth mismatch" % seed)
        xro_early[:, :, si, :] = anc_pred
    rlc._req(bool(np.isfinite(xro_early).all()), "xro_early has non-finite entries")

    # Seed-level arrays (11, 12, 3, 34) and seed-first ensemble means (11, 12, 34).
    seed_series: Dict[Tuple[str, str], Any] = {
        ("drop08", "pre"): drop08_pre,
        ("drop08", "ft"): drop08_ft,
        ("plain08", "pre"): plain08_pre,
        ("plain08", "ft"): plain08_ft,
        ("drop24", "pre"): drop24_pre,
        ("drop24", "ft"): drop24_ft,
        ("plain24", "pre"): plain24_pre,
        ("plain24", "ft"): plain24_ft,
        ("xro_early", "ref"): xro_early,
    }
    ens_series: Dict[Tuple[str, str], Any] = {k: v.mean(axis=2) for k, v in seed_series.items()}
    ens_series[("ham", "ref")] = grid_ham

    scopes = build_scopes()
    contrasts = build_paired_contrasts()

    # Load and validate score CSVs + audit.json.
    audit_path = scores_dir / "audit.json"
    rlc._req(audit_path.is_file() and audit_path.stat().st_size > 0, "missing or empty audit.json")
    rlc.load_json_strict(audit_path)

    paired_rows = abs_mod.read_csv_keyed(scores_dir / "paired.csv", PAIRED_HEADER, ("scope", "a", "b"))
    cells_rows = abs_mod.read_csv_keyed(scores_dir / "cells.csv", CELLS_HEADER, ("lead", "month", "method", "stage"))
    summary_rows = abs_mod.read_csv_keyed(scores_dir / "summary.csv", SUMMARY_HEADER, ("scope", "method", "stage"))
    seeds_rows = abs_mod.read_csv_keyed(scores_dir / "seeds.csv", SEEDS_HEADER, ("scope", "method", "stage", "seed"))

    rlc._req(
        set(paired_rows) == {(sn, a, b) for sn, _ in scopes for a, b in contrasts},
        "paired.csv key mismatch",
    )
    rlc._req(
        set(cells_rows) == {(str(L), str(M), meth, st) for L in LEADS for M in MONTHS for meth, st in ALL_METHOD_STAGES},
        "cells.csv key mismatch",
    )
    rlc._req(
        set(summary_rows) == {(sn, meth, st) for sn, _ in scopes for meth, st in ALL_METHOD_STAGES},
        "summary.csv key mismatch",
    )
    rlc._req(
        set(seeds_rows) == {(sn, meth, st, str(S)) for sn, _ in scopes for meth, st in SEED_METHOD_STAGES for S in SEEDS},
        "seeds.csv key mismatch",
    )

    max_point_err, max_ci_err, max_sim_err = 0.0, 0.0, 0.0
    truth_2d = grid_truth.reshape(n_cells, n_y)

    # Verify cells.csv (1,320 rows) and summary.csv (170 rows).
    ens_metrics: Dict[Tuple[str, str], Tuple[Any, Any, Any, Any]] = {}
    for ms in ALL_METHOD_STAGES:
        meth, st = ms
        r_c, m_c, b_c, sr_c = _full_cell_metrics(ens_series[ms].reshape(n_cells, n_y), truth_2d)
        ens_metrics[ms] = (r_c, m_c, b_c, sr_c)
        for li, L in enumerate(LEADS):
            for mi, M in enumerate(MONTHS):
                ci = li * n_m + mi
                rec = cells_rows[(str(L), str(M), meth, st)]
                lbl = "cells[L%d,M%d,%s,%s]" % (L, M, meth, st)
                rlc._req(rec["season"] == SEASONS[mi], "%s: season mismatch" % lbl)
                abs_mod.check_int_field(rec["n_years"], n_y, "%s.n_years" % lbl)
                max_point_err = max(
                    max_point_err,
                    abs_mod.check_num(rec["r"], float(r_c[ci]), POINT_TOL, allow_blank=True, label="%s.r" % lbl),
                    abs_mod.check_num(rec["rmse"], float(m_c[ci]), POINT_TOL, allow_blank=False, label="%s.rmse" % lbl),
                    abs_mod.check_num(rec["bias"], float(b_c[ci]), POINT_TOL, allow_blank=False, label="%s.bias" % lbl),
                    abs_mod.check_num(rec["sd_ratio"], float(sr_c[ci]), POINT_TOL, allow_blank=False, label="%s.sd_ratio" % lbl),
                )
        for sn, ci_list in scopes:
            rec = summary_rows[(sn, meth, st)]
            lbl = "summary[%s,%s,%s]" % (sn, meth, st)
            abs_mod.check_int_field(rec["cells"], len(ci_list), "%s.cells" % lbl)
            abs_mod.check_int_field(rec["n_years"], n_y, "%s.n_years" % lbl)
            max_point_err = max(
                max_point_err,
                abs_mod.check_num(rec["r"], float(r_c[ci_list].mean()), POINT_TOL, allow_blank=True, label="%s.r" % lbl),
                abs_mod.check_num(rec["rmse"], float(m_c[ci_list].mean()), POINT_TOL, allow_blank=False, label="%s.rmse" % lbl),
                abs_mod.check_num(rec["bias"], float(b_c[ci_list].mean()), POINT_TOL, allow_blank=False, label="%s.bias" % lbl),
                abs_mod.check_num(rec["sd_ratio"], float(sr_c[ci_list].mean()), POINT_TOL, allow_blank=False, label="%s.sd_ratio" % lbl),
            )

    # Verify seeds.csv (459 rows).
    for ms in SEED_METHOD_STAGES:
        meth, st = ms
        arr4 = seed_series[ms]
        for si, seed in enumerate(SEEDS):
            r_s, m_s = abs_mod.cell_metrics(arr4[:, :, si, :].reshape(n_cells, n_y), truth_2d)
            for sn, ci_list in scopes:
                rec = seeds_rows[(sn, meth, st, str(seed))]
                lbl = "seeds[%s,%s,%s,S%d]" % (sn, meth, st, seed)
                abs_mod.check_int_field(rec["cells"], len(ci_list), "%s.cells" % lbl)
                abs_mod.check_int_field(rec["n_years"], n_y, "%s.n_years" % lbl)
                max_point_err = max(
                    max_point_err,
                    abs_mod.check_num(rec["r"], float(r_s[ci_list].mean()), POINT_TOL, allow_blank=True, label="%s.r" % lbl),
                    abs_mod.check_num(rec["rmse"], float(m_s[ci_list].mean()), POINT_TOL, allow_blank=False, label="%s.rmse" % lbl),
                )

    # Synchronized direct circular block bootstrap for paired.csv (272 rows).
    paired_stage_map = {
        "drop08": ("drop08", "ft"),
        "plain08": ("plain08", "ft"),
        "drop24": ("drop24", "ft"),
        "plain24": ("plain24", "ft"),
        "xro_early": ("xro_early", "ref"),
        "ham": ("ham", "ref"),
    }
    boot_r: Dict[str, Any] = {}
    boot_m: Dict[str, Any] = {}
    pt_r_cells: Dict[str, Any] = {}
    pt_m_cells: Dict[str, Any] = {}
    for pm in PAIRED_METHODS:
        ms = paired_stage_map[pm]
        pt_r_cells[pm], pt_m_cells[pm] = ens_metrics[ms][0], ens_metrics[ms][1]
        boot_r[pm], boot_m[pm] = abs_mod.direct_boot_metrics(
            ens_series[ms].reshape(n_cells, n_y), truth_2d, boot_idx, chunk=chunk,
        )

    n_con = len(contrasts)
    for sn, ci_list in scopes:
        pt_m_sc = {pm: float(pt_m_cells[pm][ci_list].mean()) for pm in PAIRED_METHODS}
        pt_r_sc = {pm: float(pt_r_cells[pm][ci_list].mean()) for pm in PAIRED_METHODS}
        bm_sc = {pm: boot_m[pm][:, ci_list].mean(axis=1) for pm in PAIRED_METHODS}
        br_sc = {pm: boot_r[pm][:, ci_list].mean(axis=1) for pm in PAIRED_METHODS}

        pt_dm = np.empty((n_con,), dtype=np.float64)
        pt_dr = np.empty((n_con,), dtype=np.float64)
        boot_dm = np.empty((draws, n_con), dtype=np.float64)
        boot_dr = np.empty((draws, n_con), dtype=np.float64)
        for j, (a, b) in enumerate(contrasts):
            if (a, b) == INTERACTION_KEY:
                pt_dm[j] = (pt_m_sc["drop08"] - pt_m_sc["plain08"]) - (pt_m_sc["drop24"] - pt_m_sc["plain24"])
                pt_dr[j] = (pt_r_sc["drop08"] - pt_r_sc["plain08"]) - (pt_r_sc["drop24"] - pt_r_sc["plain24"])
                boot_dm[:, j] = (bm_sc["drop08"] - bm_sc["plain08"]) - (bm_sc["drop24"] - bm_sc["plain24"])
                boot_dr[:, j] = (br_sc["drop08"] - br_sc["plain08"]) - (br_sc["drop24"] - br_sc["plain24"])
            else:
                pt_dm[j] = pt_m_sc[a] - pt_m_sc[b]
                pt_dr[j] = pt_r_sc[a] - pt_r_sc[b]
                boot_dm[:, j] = bm_sc[a] - bm_sc[b]
                boot_dr[:, j] = br_sc[a] - br_sc[b]

        rlc._req(
            bool(np.isfinite(pt_dm).all()) and bool(np.isfinite(boot_dm).all()),
            "paired[%s]: non-finite RMSE contrasts" % sn,
        )
        hw = float(np.percentile(np.max(np.abs(boot_dm - pt_dm[None, :]), axis=1), 95.0))

        for j, (a, b) in enumerate(contrasts):
            rec = paired_rows[(sn, a, b)]
            lbl = "paired[%s,%s,%s]" % (sn, a, b)
            for col, want in (("cells", len(ci_list)), ("n_years", n_y), ("block_years", block), ("draws", draws)):
                abs_mod.check_int_field(rec[col], want, "%s.%s" % (lbl, col))

            ml, mh = np.percentile(boot_dm[:, j], [2.5, 97.5])
            max_point_err = max(
                max_point_err,
                abs_mod.check_num(rec["delta_rmse"], float(pt_dm[j]), POINT_TOL, allow_blank=False, label="%s.delta_rmse" % lbl),
            )
            max_ci_err = max(
                max_ci_err,
                abs_mod.check_num(rec["rmse_low"], float(ml), CI_TOL, allow_blank=False, label="%s.rmse_low" % lbl),
                abs_mod.check_num(rec["rmse_high"], float(mh), CI_TOL, allow_blank=False, label="%s.rmse_high" % lbl),
            )
            max_sim_err = max(
                max_sim_err,
                abs_mod.check_num(rec["sim_low"], float(pt_dm[j] - hw), CI_TOL, allow_blank=False, label="%s.sim_low" % lbl),
                abs_mod.check_num(rec["sim_high"], float(pt_dm[j] + hw), CI_TOL, allow_blank=False, label="%s.sim_high" % lbl),
            )

            pt_r_val = float(pt_dr[j])
            dr_draws = boot_dr[:, j]
            if math.isnan(pt_r_val):
                abs_mod.check_num(rec["delta_r"], float("nan"), POINT_TOL, allow_blank=True, label="%s.delta_r" % lbl)
                abs_mod.check_num(rec["r_low"], float("nan"), CI_TOL, allow_blank=True, label="%s.r_low" % lbl)
                abs_mod.check_num(rec["r_high"], float("nan"), CI_TOL, allow_blank=True, label="%s.r_high" % lbl)
            elif bool(np.isnan(dr_draws).any()):
                if rec["delta_r"] != "":
                    max_point_err = max(
                        max_point_err,
                        abs_mod.check_num(rec["delta_r"], pt_r_val, POINT_TOL, allow_blank=False, label="%s.delta_r" % lbl),
                    )
                abs_mod.check_num(rec["r_low"], float("nan"), CI_TOL, allow_blank=True, label="%s.r_low" % lbl)
                abs_mod.check_num(rec["r_high"], float("nan"), CI_TOL, allow_blank=True, label="%s.r_high" % lbl)
            else:
                rlc._req(bool(np.isfinite(dr_draws).all()), "%s: non-finite bootstrap delta_r" % lbl)
                rl, rh = np.percentile(dr_draws, [2.5, 97.5])
                max_point_err = max(
                    max_point_err,
                    abs_mod.check_num(rec["delta_r"], pt_r_val, POINT_TOL, allow_blank=False, label="%s.delta_r" % lbl),
                )
                max_ci_err = max(
                    max_ci_err,
                    abs_mod.check_num(rec["r_low"], float(rl), CI_TOL, allow_blank=False, label="%s.r_low" % lbl),
                    abs_mod.check_num(rec["r_high"], float(rh), CI_TOL, allow_blank=False, label="%s.r_high" % lbl),
                )

    return {
        "kind": "stats",
        "tasks": len(all_tasks),
        "weights_hashed": weights_hashed,
        "paired_rows": len(paired_rows),
        "cells_rows": len(cells_rows),
        "summary_rows": len(summary_rows),
        "seeds_rows": len(seeds_rows),
        "max_point_err": max_point_err,
        "max_ci_err": max_ci_err,
        "max_sim_err": max_sim_err,
        "plain24_vs_grid": plain24_vs_grid,
        "plain08_vs_size_pre": plain08_vs_size_pre_max,
        "plain08_vs_size_ft": plain08_vs_size_ft_max,
        "size_over_tol": size_over_tol,
        "plain_mse_max": plain_mse_max,
        "plain_mse_over_tol": plain_mse_over_tol,
        "drop_mse_max": drop_mse_max,
        "drop_mse_over_tol": drop_mse_over_tol,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Independent read-only replay and stats audit for runs/duration-v1.")
    ap.add_argument("--kind", choices=("weights", "stats"), required=True)
    ap.add_argument("--runs-root", type=Path, default=Path("runs/duration-v1"))
    ap.add_argument("--original", type=Path, default=Path("runs/lead-v1"))
    ap.add_argument("--controls", type=Path, default=Path("runs/controls-v1"))
    ap.add_argument("--size", type=Path, default=Path("runs/size-v1"))
    ap.add_argument("--grid", type=Path, default=Path("runs/lead-scores-v1/grid.npz"))
    ap.add_argument("--anchored", type=Path, default=Path("runs/anchored-v1"))
    ap.add_argument("--horizon", type=Path, default=None)
    ap.add_argument("--scores", type=Path, default=Path("runs/duration-scores-v1"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    ap.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    ap.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    ap.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED)
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.kind == "weights":
            res = verify_weights(args.runs_root, args.data, part=args.part, parts=args.parts, atol=args.atol)
            st = res["max_stage_err"]
            msg = (
                "PASS: kind=weights part=%d/%d tasks=%d weights=%d max_truth=%.3e max_pred=%.3e "
                "plain08_pre=%.3e plain08_ft=%.3e drop08_pre=%.3e drop08_ft=%.3e "
                "drop24_pre=%.3e drop24_ft=%.3e atol=%.1e"
                % (
                    res["part"], res["parts"], res["tasks"], res["weights_replayed"],
                    res["max_truth_err"], res["max_pred_err"],
                    st["plain08_pre"], st["plain08_ft"], st["drop08_pre"], st["drop08_ft"],
                    st["drop24_pre"], st["drop24_ft"], res["atol"],
                )
            )
            print(rlc.sanitize_message(msg, limit=500))
        else:
            res = verify_stats(
                args.runs_root, args.original, args.controls, args.size,
                args.grid, args.anchored, args.scores,
                part=args.part, parts=args.parts,
                draws=args.draws, block=args.block, boot_seed=args.seed, chunk=args.chunk,
                horizon_root=args.horizon,
            )
            msg = (
                "PASS: kind=stats tasks=%d paired_rows=%d cells_rows=%d summary_rows=%d seeds_rows=%d "
                "max_point_err=%.3e max_ci_err=%.3e max_sim_err=%.3e "
                "plain24_vs_grid=%.3e plain08_vs_size_pre=%.3e plain08_vs_size_ft=%.3e "
                "plain_mse_max=%.3e drop_mse_max=%.3e "
                "plain_mse_over_tol=%d drop_mse_over_tol=%d size_over_tol=%d"
                % (
                    res["tasks"], res["paired_rows"], res["cells_rows"], res["summary_rows"], res["seeds_rows"],
                    res["max_point_err"], res["max_ci_err"], res["max_sim_err"],
                    res["plain24_vs_grid"], res["plain08_vs_size_pre"], res["plain08_vs_size_ft"],
                    res["plain_mse_max"], res["drop_mse_max"],
                    res["plain_mse_over_tol"], res["drop_mse_over_tol"], res["size_over_tol"],
                )
            )
            print(rlc.sanitize_message(msg, limit=500))
        return 0
    except Exception as exc:
        print("FAIL: %s" % rlc.sanitize_message(str(exc)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
