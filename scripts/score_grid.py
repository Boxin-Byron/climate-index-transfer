"""Score the 23-lead x 12-season Nino3.4 grid (828 frozen runs) against GODAS.

Protocol: docs/lead-season.md.  Run records: scripts/train_grid.py (schema grid_v1).
Pipeline: validate everything (fail hard, no fallback) -> average the 3 seeds per
cell -> score pre/post/scratch/ham/persistence/zero -> paired circular block
bootstrap -> write a brand-new output directory (temp sibling, then rename).
Per-year values appear only in grid.npz.

Usage notes
- python scripts/score_grid.py --runs-root runs/grid-v1 --data data
      --ham third_party/DL_ENSO --out runs/grid-scores-v1
- runs-root must hold only the 828 run directories L##-M##-S##.  The only
  tolerated extras are the directories "smoke" and "logs".  A failed task has
  failed.json and no run.json, which is reported as a failed run.
- --out must not exist and must not be under results/.  Output is built in
  <out>.partial and renamed on success.  On failure the partial directory is
  removed; a STALE <out>.partial (e.g. from a killed process) blocks the rerun
  by design -- inspect and delete it by hand.
- Recorded code_sha256 (4 source digests) must be identical in all runs AND equal
  the digests of the files currently on disk; --allow-code-hash-drift permits the
  latter to differ (recorded in audit.json).  Default off.  Editing any of the 4
  hashed sources mid-campaign splits code_sha256 and is rejected by design; a fix
  confined to the Slurm wrapper (not hashed) is fine.

Conventions pinned here
- Truth: GODAS label archive, variable "pr" (this is the Nino3.4 label, NOT
  precipitation).  Lead 1 uses GODAS.label.12mn_2mv*.nc (2-month target); leads
  2-23 use GODAS.label.12mn_3mv*.nc (3-month target).  Rows [2:] are the years
  1984..2017 and column k = month-1 is the target start month (same as
  replication/check_ham.py).
- Input window: zero-based slice [23-L+k, 26-L+k) (L>=2) or [21+k, 24+k) (L=1)
  of the 36-month record whose last year is the target year.  The 3-month input
  mean therefore equals the same-definition label starting L+1 months earlier
  than the target start (for L=1: the 2-month label starting 2 = L+1 months
  earlier, i.e. the last two input months).  Persistence = that label.
- Undefined correlation (a forecast with zero variance): r is blank, RMSE/MAE/
  bias/sd_ratio are still computed; leads.csv r is blank if any of the 12 seasons
  is undefined (plain mean of NaN); in paired outputs delta_r, r_low, r_high are
  blank when either method's point r (any season) or any bootstrap draw is
  undefined.  Zero-variance TRUTH is always a hard error.
- Bootstrap RNG: numpy RandomState([BOOTSTRAP_SEED, block_years]); one index
  matrix per block length, shared by all leads, seasons and comparisons.

Python 3.9, numpy + scipy (scipy only through replication/_archive.py).
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replication"))
from _archive import ensure_unarchived, new_directory, observed_labels  # noqa: E402

SCRIPT_VERSION = "grid_score_v2"

LEADS = tuple(range(1, 24))
MONTHS = tuple(range(1, 13))
SEEDS = (42, 43, 44)
N_YEARS = 34
FIRST_YEAR = 1984
YEARS = tuple(range(FIRST_YEAR, FIRST_YEAR + N_YEARS))
N_TASKS = len(LEADS) * len(MONTHS) * len(SEEDS)  # 828
STAGES = ("pre", "post", "scratch")
WEIGHT_FILES = ("pre.pt", "post.pt", "scratch.pt")
PRED_HEADER = ["year", "truth", "pre", "post", "scratch"]
ARRAY_KEYS = ("truth", "pre", "post", "scratch", "ham", "persistence")
METHODS = ("pre", "post", "scratch", "ham", "persistence", "zero")
METRIC_COLS = ("r", "rmse", "mae", "bias", "sd_ratio")
SEASONS_3 = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
SEASONS_2 = "JF FM MA AM MJ JJ JA AS SO ON ND DJ".split()
IGNORED_DIRS = ("smoke", "logs")  # only these may sit next to the 828 run directories

# --- trainer recipe (scripts/train_grid.py + scripts/train_djf.py, schema grid_v1) ---
SCHEMA_VERSION = "grid_v1"
SPATIAL, TEMPORAL = "fno", "transformer"
PRE_EPOCHS, FT_EPOCHS = 24, 10
RECIPE_FLOATS = {"pre_lr": 0.002, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0}
RECIPE_INTS = {"pre_batch_size": 128, "ft_batch_size": 20, "pre_epochs": PRE_EPOCHS,
               "ft_epochs": FT_EPOCHS, "n_eval": N_YEARS, "months": 3}
WEIGHTS_MANIFEST = {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"}
TRAIN_LABEL_SOURCE = {"2mv": "sst_reconstructed_2mv", "3mv": "archive_3mv"}
DROPPED_RULE = {True: "last row of each member segment dropped (January from same member's "
                      "next row)", False: "none"}
GODAS_LABEL_FILES = {"2mv": "GODAS.label.12mn_2mv.1982_2017.nc",
                     "3mv": "GODAS.label.12mn_3mv.1982_2017.nc"}
# Training layout (train_grid.SOURCES): rows and member-segment length.
CMIP5_ROWS, CMIP5_SEGMENT = 2961, 141
SODA_ROWS, SODA_SEGMENT = 100, 100
# Keys of run.json["code_sha256"] -> file relative to the repo (train_grid.compute_code_sha256).
CODE_FILES = {"factorial.py": "models/factorial.py", "train_djf.py": "scripts/train_djf.py",
              "train_grid.py": "scripts/train_grid.py",
              "climate_indices.py": "indices/climate_indices.py"}

TRUTH_TOL = 1e-6  # float32 round-trip
HAM_TOL = 2e-6
TINY = 1e-12

BOOTSTRAP_SEED = 20261225
DEFAULT_DRAWS = 10000
CHUNK_DRAWS = 500
BLOCKS = (3, 2, 5)  # 3 = primary, 2 and 5 = sensitivity
PRIMARY_BLOCK = 3
PAIRED_B = ("ham", "pre", "scratch", "persistence")

PAIRED_HEADER = ["lead", "a", "b", "block_years", "delta_r", "r_low", "r_high",
                 "delta_rmse", "rmse_low", "rmse_high"]
PAIRED_CELLS_HEADER = ["lead", "month", "season", "target_months", "block_years",
                       "delta_r", "r_low", "r_high", "delta_rmse", "rmse_low", "rmse_high"]
CELLS_HEADER = ["lead", "month", "season", "target_months", "method", "n", *METRIC_COLS]
LEADS_HEADER = ["lead", "method", "target_months", "n_seasons", *METRIC_COLS]
SEEDS_HEADER = ["lead", "month", "season", "target_months", "seed", "method", "n", *METRIC_COLS]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")


# ----------------------------------------------------------------- naming ---

def task_id(lead, month, seed):
    """((L-1)*12 + (M-1))*3 + (seed-42); k = M-1 is the zero-based start month."""
    return ((lead - 1) * 12 + (month - 1)) * 3 + (seed - SEEDS[0])


def run_name(lead, month, seed):
    return "L%02d-M%02d-S%02d" % (lead, month, seed)


def expected_tasks():
    """All 828 (lead, month, seed, task_id, dirname) tuples in task-id order."""
    return [(L, M, S, task_id(L, M, S), run_name(L, M, S))
            for L in LEADS for M in MONTHS for S in SEEDS]


def target_months(lead):
    """Length (2 or 3) of the target season; this is the OUTPUT column value."""
    return 2 if lead == 1 else 3


def target_month_list(lead, month):
    """Calendar months of the target as recorded by the trainer, e.g. [12, 1, 2]."""
    k = month - 1
    return [(k + i) % 12 + 1 for i in range(target_months(lead))]


def season_names(lead):
    return SEASONS_2 if lead == 1 else SEASONS_3


def input_slice(lead, k):
    """Zero-based right-open slice into the 36-month record (k = month-1)."""
    return (21 + k, 24 + k) if lead == 1 else (23 - lead + k, 26 - lead + k)


def expected_n_train(lead, month):
    """Training rows per source, mirroring train_grid.select_rows.

    Only the reconstructed two-month label with a December start (L=1, M=12) needs the
    next row's January, so the last row of every member segment is dropped:
    CMIP5 2961 - 21 = 2940, SODA 100 - 1 = 99.  Everything else uses all rows.
    """
    cross = lead == 1 and month == 12
    return {"CMIP5": CMIP5_ROWS - (CMIP5_ROWS // CMIP5_SEGMENT if cross else 0),
            "SODA": SODA_ROWS - (SODA_ROWS // SODA_SEGMENT if cross else 0)}


# ------------------------------------------------------------- manifest -----

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _close(v, x):
    return _is_num(v) and abs(v - x) <= 1e-12


def _int_list(v, want):
    return isinstance(v, list) and len(v) == len(want) and all(_is_int(x) for x in v) and v == want


def _mse_ok(v):
    lengths = {"pre": PRE_EPOCHS, "post": FT_EPOCHS, "scratch": FT_EPOCHS}
    return (isinstance(v, dict) and set(v) == set(lengths)
            and all(isinstance(v[s], list) and len(v[s]) == n
                    and all(_is_num(x) and x >= 0 for x in v[s]) for s, n in lengths.items()))


def _hash_ok(v):
    return (isinstance(v, dict) and set(v) == set(CODE_FILES)
            and all(isinstance(x, str) and _HEX64.match(x) for x in v.values()))


def _dict_ints(v, want):
    return isinstance(v, dict) and v == want and all(_is_int(x) for x in v.values())


def manifest_rules(lead, month, seed, tid):
    """Table (key, required, predicate, message), pinned to train_grid.py's record.

    Optional keys: synthetic (not written by the trainer) and error (only in failed.json).
    """
    k = month - 1
    cross = lead == 1 and month == 12
    kind = "2mv" if lead == 1 else "3mv"
    dropped = {"CMIP5": CMIP5_ROWS // CMIP5_SEGMENT if cross else 0,
               "SODA": SODA_ROWS // SODA_SEGMENT if cross else 0}
    rules = [
        ("schema_version", True, lambda v: v == SCHEMA_VERSION, "schema_version must be grid_v1"),
        ("status", True, lambda v: v == "completed", "status must be 'completed'"),
        ("smoke", True, lambda v: v is False, "smoke must be false"),
        ("synthetic", False, lambda v: v is False, "synthetic must be false if present"),
        ("error", False, lambda v: v is None, "error must be null if present"),
        ("spatial", True, lambda v: v == SPATIAL, "spatial must be fno"),
        ("temporal", True, lambda v: v == TEMPORAL, "temporal must be transformer"),
        ("lead", True, lambda v: _is_int(v) and v == lead, "lead mismatch"),
        ("month", True, lambda v: _is_int(v) and v == month, "month mismatch"),
        ("seed", True, lambda v: _is_int(v) and v == seed, "seed mismatch"),
        ("task_id", True, lambda v: _is_int(v) and v == tid, "task id mismatch"),
        ("target_months", True, lambda v: _int_list(v, target_month_list(lead, month)),
         "target_months must be the calendar-month list %s" % target_month_list(lead, month)),
        ("input_slice", True, lambda v: _int_list(v, list(input_slice(lead, k))),
         "input_slice must be %s" % list(input_slice(lead, k))),
        ("label_kind", True, lambda v: v == kind, "label_kind must be %s" % kind),
        ("train_label_source", True, lambda v: v == TRAIN_LABEL_SOURCE[kind],
         "train_label_source must be %s" % TRAIN_LABEL_SOURCE[kind]),
        ("godas_label_file", True, lambda v: v == GODAS_LABEL_FILES[kind], "godas_label_file mismatch"),
        ("cross_year", True, lambda v: v is cross, "cross_year must be %s" % cross),
        ("n_train", True, lambda v: _dict_ints(v, expected_n_train(lead, month)),
         "n_train must be %s" % expected_n_train(lead, month)),
        ("dropped_rows", True,
         lambda v: isinstance(v, dict) and v.get("rule") == DROPPED_RULE[cross]
         and all(_is_int(v.get(s)) and v[s] == n for s, n in dropped.items()),
         "dropped_rows must be %s with rule %r" % (dropped, DROPPED_RULE[cross])),
        ("train_mse", True, _mse_ok, "train_mse needs pre/post/scratch of length 24/10/10, finite"),
        ("parameters", True, lambda v: _is_int(v) and v > 0, "parameters must be a positive int"),
        ("weights", True, lambda v: v == WEIGHTS_MANIFEST, "weights manifest mismatch"),
        ("weights_saved_before_eval", True, lambda v: v is True,
         "weights_saved_before_eval must be true"),
        ("code_sha256", True, _hash_ok, "code_sha256 must be a dict of %d hex digests" % len(CODE_FILES)),
    ]
    for key, want in RECIPE_INTS.items():
        rules.append((key, True, lambda v, w=want: _is_int(v) and v == w, "%s must be %d" % (key, want)))
    for key, want in RECIPE_FLOATS.items():
        rules.append((key, True, lambda v, w=want: _close(v, w), "%s must be %g" % (key, want)))
    return rules


def validate_manifest(info, lead, month, seed, task_id):
    """Every trainer-dependent run.json check lives here.  Raises ValueError listing all faults."""
    if not isinstance(info, dict):
        raise ValueError("run.json must be a JSON object")
    problems = []
    for key, required, pred, message in manifest_rules(lead, month, seed, task_id):
        if key not in info:
            if required:
                problems.append("missing field %r" % key)
            continue
        if not pred(info[key]):
            problems.append("%s (got %r)" % (message, info[key]))
    if problems:
        raise ValueError("; ".join(problems))


def disk_code_hashes(repo_root):
    """sha256 of the source files named in CODE_FILES, as train_grid.compute_code_sha256."""
    return {name: hashlib.sha256((Path(repo_root) / rel).read_bytes()).hexdigest()
            for name, rel in CODE_FILES.items()}


# -------------------------------------------------------------- loading -----

def check_listing(runs_root, tasks=None):
    """Exactly the 828 expected directories (plus the allow-listed smoke/logs directories)."""
    tasks = expected_tasks() if tasks is None else tasks
    want = set(t[4] for t in tasks)
    have = set(p.name for p in Path(runs_root).iterdir()
               if not (p.name in IGNORED_DIRS and p.is_dir()))
    missing, extra = sorted(want - have), sorted(have - want)
    if missing or extra:
        raise ValueError("runs-root mismatch: %d missing (e.g. %s), %d unexpected (e.g. %s)"
                         % (len(missing), missing[:3], len(extra), extra[:3]))
    for name in sorted(want):
        if not (Path(runs_root) / name).is_dir():
            raise ValueError("%s is not a directory" % name)


def read_predictions(path):
    """predictions.csv -> dict of float64 arrays [34]; header/years/finiteness enforced."""
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != PRED_HEADER:
        raise ValueError("predictions.csv header must be %s" % ",".join(PRED_HEADER))
    body = rows[1:]
    if len(body) != N_YEARS or any(len(r) != len(PRED_HEADER) for r in body):
        raise ValueError("predictions.csv needs exactly %d complete rows" % N_YEARS)
    years = [int(r[0]) for r in body]
    if years != list(YEARS):
        raise ValueError("predictions.csv years must be %d..%d ascending" % (YEARS[0], YEARS[-1]))
    out = {}
    for j, name in enumerate(PRED_HEADER[1:], start=1):
        out[name] = np.array([float(r[j]) for r in body], dtype=np.float64)
        if not np.isfinite(out[name]).all():
            raise ValueError("non-finite %s in predictions.csv" % name)
    return out


def truth_array(labels2, labels3):
    """[23,12,34]: lead 1 from the 2mv archive, leads 2-23 from 3mv; rows [2:] = 1984..2017."""
    t = np.empty((len(LEADS), 12, N_YEARS))
    for L in LEADS:
        lab = labels2 if L == 1 else labels3
        t[L - 1] = np.asarray(lab, dtype=np.float64)[2:].T
    return t


def last_input_month(lead, f):
    """Absolute month (same flat axis as f) of the last input month, from the LEAD definition.

    L>=2: the last input month is L months before the centre of the 3-month target that
    starts at f (centre f+1).  L=1: input stops the month before the target starts.
    """
    return f + 1 - lead if lead >= 2 else f - 1


def persistence_index(lead, k, i):
    """Flat label-axis index of the persistence forecast for target year 1984+i, start month k.

    Flat axis A: index = row*12 + col, row r = year 1982+r, col = target start month
    (3mv labels for L>=2, 2mv labels for L=1).  The target sits in row 2+i, so its flat
    index is f = (2+i)*12 + k.  The 36-month record of that target starts at flat month
    (row-2)*12 and the input window is input_slice(lead, k).  The persistence label is
    the same-definition label (target_months wide) ending on the last input month, so it
    starts at slice_end - target_months, i.e. f - (lead+1).  Worked example, DJF (k=11),
    L=7, 1984 (i=0): slice (27, 30), source 27 = row 2, col 3 = AMJ of the same year.
    L=1, k=0, i=0: slice (21, 24), source 22 = row 1, col 10 (Nov-Dec 1983, 2mv label).

    Cross-checks (independent of each other): the slice end, the lead definition
    (last_input_month) and the label window must all agree on the last input month.
    """
    row = 2 + i
    f = row * 12 + k
    _, end = input_slice(lead, k)
    tm = target_months(lead)
    src = (row - 2) * 12 + end - tm
    last_from_slice = (row - 2) * 12 + end - 1
    if not (last_from_slice == last_input_month(lead, f) == src + tm - 1) or src != f - (lead + 1):
        raise AssertionError("persistence window inconsistent with the input-month definition")
    if not 0 <= src < 36 * 12:
        raise ValueError("persistence source outside the label archive")
    return src


def persistence_array(labels2, labels3):
    """[23,12,34] persistence forecasts from the flat label axis."""
    flat = {True: np.asarray(labels2, dtype=np.float64).reshape(-1),
            False: np.asarray(labels3, dtype=np.float64).reshape(-1)}
    out = np.empty((len(LEADS), 12, N_YEARS))
    for L in LEADS:
        a = flat[L == 1]
        for k in range(12):
            out[L - 1, k] = [a[persistence_index(L, k, i)] for i in range(N_YEARS)]
    return out


def _load_json_strict(path):
    def bad(token):
        raise ValueError("non-finite constant %s in json" % token)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad)


def load_ham(ham, truth, ham_scores):
    """Ham combination.gdat predictions [23,12,34] and their agreement with Ham_scores.json."""
    out = np.empty((len(LEADS), 12, N_YEARS))
    for L in LEADS:
        for M in MONTHS:
            p = Path(ham) / "CNN" / "output" / ("nino34_%dmonth_%d" % (L, M)) / "combination.gdat"
            v = np.fromfile(str(p), dtype="<f4")
            if v.size != 36:
                raise ValueError("Ham lead %d month %d: expected 36 values, found %d" % (L, M, v.size))
            out[L - 1, M - 1] = v[2:].astype(np.float64)
    if not np.isfinite(out).all() or np.abs(out).max() > 100:
        raise ValueError("invalid Ham predictions")
    r = metrics(out, truth)["r"]
    js = _load_json_strict(ham_scores)
    per = np.asarray(js["per_season"], dtype=np.float64)
    mean = np.asarray(js["mean"], dtype=np.float64)
    if per.shape != (23, 12) or mean.shape != (23,):
        raise ValueError("Ham_scores.json has unexpected shapes %s, %s" % (per.shape, mean.shape))
    dev_cell = float(np.abs(r - per).max())
    dev_mean = float(np.abs(r.mean(1) - mean).max())
    if not dev_cell <= HAM_TOL or not dev_mean <= HAM_TOL:  # NaN also fails
        raise ValueError("Ham scores disagree with Ham_scores.json (cell %.3g, mean %.3g, tol %.1g)"
                         % (dev_cell, dev_mean, HAM_TOL))
    return out, dev_cell, dev_mean


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_one_run(run_dir, lead, month, seed, tid):
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        if (run_dir / "failed.json").is_file():
            raise ValueError("failed run (failed.json present, no run.json)")
        raise ValueError("run.json missing")
    try:
        info = json.loads(run_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("unreadable run.json: %s" % type(exc).__name__)
    validate_manifest(info, lead, month, seed, tid)
    for name in WEIGHT_FILES:
        f = run_dir / name
        if not f.is_file() or f.stat().st_size <= 0:
            raise ValueError("missing or empty %s" % name)
    try:
        pred = read_predictions(run_dir / "predictions.csv")
        digests = (_sha(run_json), _sha(run_dir / "predictions.csv"))
    except OSError as exc:
        raise ValueError("unreadable predictions.csv: %s" % type(exc).__name__)
    return info, pred, digests


def _load_all(runs_root, data, ham, ham_scores, labels_loader, repo_root=ROOT,
              allow_code_hash_drift=False):
    runs_root = Path(runs_root)
    if not runs_root.is_dir():
        raise FileNotFoundError("runs-root is not a directory")
    tasks = expected_tasks()
    check_listing(runs_root, tasks)
    labels2 = labels_loader(Path(data), "12mn_2mv")
    labels3 = labels_loader(Path(data), "12mn_3mv")
    for lab in (labels2, labels3):
        if np.shape(lab) != (36, 12) or not np.isfinite(lab).all():
            raise ValueError("invalid GODAS label array")
    truth = truth_array(labels2, labels3)
    seeds = {s: np.full((len(LEADS), 12, len(SEEDS), N_YEARS), np.nan) for s in STAGES}
    codes = {}
    truth_dev = 0.0
    cell_truth = {}
    fingerprint = []
    for L, M, S, tid, name in tasks:
        try:
            info, pred, digests = _check_one_run(runs_root / name, L, M, S, tid)
        except ValueError as exc:
            raise ValueError("%s: %s" % (name, exc))
        dev = float(np.abs(pred["truth"] - truth[L - 1, M - 1]).max())
        if not dev <= TRUTH_TOL:
            raise ValueError("%s: truth differs from the GODAS archive by %.3g" % (name, dev))
        truth_dev = max(truth_dev, dev)
        codes[json.dumps(info["code_sha256"], sort_keys=True)] = info["code_sha256"]
        fingerprint.append((name,) + digests)
        first = cell_truth.setdefault((L, M), pred["truth"])
        if not np.array_equal(first, pred["truth"]):
            raise ValueError("%s: truth differs between seeds of the same cell" % name)
        for s in STAGES:
            seeds[s][L - 1, M - 1, SEEDS.index(S)] = pred[s]
    if len(codes) != 1:
        raise ValueError("code_sha256 is not identical across runs (%d variants)" % len(codes))
    code = next(iter(codes.values()))
    on_disk = disk_code_hashes(repo_root)
    drift = code != on_disk
    if drift and not allow_code_hash_drift:
        raise ValueError("recorded code_sha256 differs from the source files on disk "
                         "(%s); use --allow-code-hash-drift only if the change is understood"
                         % ", ".join(sorted(k for k in code if code[k] != on_disk[k])))
    fp = hashlib.sha256()
    for item in sorted(fingerprint):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))
    ham_arr, dev_cell, dev_mean = load_ham(ham, truth, ham_scores)
    arrays = {"truth": truth,
              "pre": seeds["pre"].mean(axis=2),
              "post": seeds["post"].mean(axis=2),
              "scratch": seeds["scratch"].mean(axis=2),
              "ham": ham_arr,
              "persistence": persistence_array(labels2, labels3)}
    for key, arr in arrays.items():
        if arr.shape != (23, 12, N_YEARS) or not np.isfinite(arr).all():
            raise ValueError("array %s is malformed" % key)
    audit = {"n_tasks": len(tasks), "n_cells": len(LEADS) * 12, "n_seeds": len(SEEDS),
             "code_sha256": code, "code_sha256_on_disk": on_disk, "code_hash_drift": drift,
             "allow_code_hash_drift": bool(allow_code_hash_drift),
             "unique_code_sha256_variants": len(codes),
             "input_fingerprint": fp.hexdigest(),
             "input_fingerprint_spec": "sha256 over sorted (run dir name, sha256 run.json, "
                                       "sha256 predictions.csv), NUL-joined, newline-terminated",
             "max_truth_dev_vs_archive": truth_dev, "truth_tol": TRUTH_TOL,
             "max_ham_dev_per_season": dev_cell, "max_ham_dev_mean": dev_mean, "ham_tol": HAM_TOL,
             "lead1_truth": "GODAS.label.12mn_2mv", "leads2_23_truth": "GODAS.label.12mn_3mv"}
    return arrays, seeds, audit


def load_grid(runs_root, data, ham, ham_scores=None, labels_loader=observed_labels,
              repo_root=ROOT, allow_code_hash_drift=False):
    """Validated arrays {truth,pre,post,scratch,ham,persistence}, each float64 [23,12,34].

    pre/post/scratch are 3-seed means.  Same validation as the CLI; raises on any defect.
    """
    ham_scores = ROOT / "results" / "Ham_scores.json" if ham_scores is None else ham_scores
    return _load_all(runs_root, data, ham, ham_scores, labels_loader, repo_root,
                     allow_code_hash_drift)[0]


# -------------------------------------------------------------- metrics -----

def metrics(pred, truth):
    """r, rmse, mae, bias, sd_ratio along the last axis (float64, ddof=0).

    r is NaN when the prediction has zero variance (constant or zero forecast); never 0.
    Zero-variance truth raises.
    """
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
    return {"r": r, "rmse": np.sqrt((err * err).mean(-1)), "mae": np.abs(err).mean(-1),
            "bias": err.mean(-1), "sd_ratio": sp / st}


def method_arrays(arrays):
    out = {m: arrays[m] for m in METHODS if m != "zero"}
    out["zero"] = np.zeros_like(arrays["truth"])
    return out


def undefined_r_counts(arrays):
    """Number of (lead, month) cells with undefined r per method (zero baseline: all 276)."""
    return {name: int(np.isnan(metrics(a, arrays["truth"])["r"]).sum())
            for name, a in method_arrays(arrays).items()}


def undefined_r_seed_counts(seeds, truth):
    """Number of (lead, month, seed) cells with undefined r per stage."""
    tb = np.broadcast_to(truth[:, :, None, :], seeds["pre"].shape)
    return {s: int(np.isnan(metrics(seeds[s], tb)["r"]).sum()) for s in STAGES}


# ------------------------------------------------------------ bootstrap -----

def block_indices(n, block, draws, seed):
    """Circular block bootstrap year indices [draws, n] (integers in [0, n))."""
    if not 1 <= block <= n or draws < 1 or not 0 <= seed < 2 ** 32:
        raise ValueError("invalid bootstrap configuration")
    rng = np.random.RandomState([seed, block])
    n_blocks = -(-n // block)
    starts = rng.randint(0, n, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, n_blocks * block)[:, :n].astype(np.intp)


def boot_metrics(pred, truth, idx, chunk=CHUNK_DRAWS):
    """Per-season r and RMSE for each resample: arrays [draws, seasons].

    pred, truth: [seasons, n]; idx: [draws, n].  The same year indices are used for every
    season.  A zero-variance resampled forecast gives r = NaN (RMSE still computed);
    a zero-variance resampled truth raises.
    """
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    draws, seasons = idx.shape[0], pred.shape[0]
    r = np.empty((draws, seasons))
    rmse = np.empty((draws, seasons))
    for a in range(0, draws, chunk):
        sel = idx[a:a + chunk]
        p, t = pred[:, sel], truth[:, sel]  # [seasons, c, n]
        pd = p - p.mean(-1, keepdims=True)
        td = t - t.mean(-1, keepdims=True)
        sp = np.sqrt((pd * pd).mean(-1))
        st = np.sqrt((td * td).mean(-1))
        if (st <= TINY).any():
            raise ValueError("zero-variance truth in a bootstrap resample")
        with np.errstate(invalid="ignore", divide="ignore"):
            rc = np.where(sp > TINY, (pd * td).mean(-1) / (sp * st), np.nan)
        r[a:a + chunk] = rc.T
        rmse[a:a + chunk] = np.sqrt(((p - t) ** 2).mean(-1)).T
    return r, rmse


def _ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def _r_interval(point, draws):
    """(delta, low, high); all NaN (blank) when the point estimate or any draw is undefined."""
    if np.isnan(point) or np.isnan(draws).any():
        return float("nan"), float("nan"), float("nan")
    lo, hi = _ci(draws)
    return float(point), lo, hi


def paired_tables(arrays, blocks=BLOCKS, draws=DEFAULT_DRAWS, seed=BOOTSTRAP_SEED, chunk=CHUNK_DRAWS):
    """(paired rows, paired_cells rows) as lists of lists; a = post, b in PAIRED_B."""
    idx = {b: block_indices(N_YEARS, b, draws, seed) for b in blocks}
    rows, cell_rows_ = [], []
    for L in LEADS:
        t = arrays["truth"][L - 1]
        pred = {m: arrays[m][L - 1] for m in ("post",) + PAIRED_B}
        point = {m: metrics(pred[m], t) for m in pred}
        for b in blocks:
            boot = {m: boot_metrics(pred[m], t, idx[b], chunk) for m in pred}
            ra, rma = boot["post"]
            for other in PAIRED_B:
                rb, rmb = boot[other]
                dm = float(point["post"]["rmse"].mean() - point[other]["rmse"].mean())
                if not math.isfinite(dm):
                    raise ValueError("non-finite paired RMSE (lead %d, %s)" % (L, other))
                dr, rl, rh = _r_interval(point["post"]["r"].mean() - point[other]["r"].mean(),
                                         (ra - rb).mean(1))
                ml, mh = _ci((rma - rmb).mean(1))
                rows.append([L, "post", other, b, dr, rl, rh, dm, ml, mh])
            if b == PRIMARY_BLOCK:
                rb, rmb = boot["ham"]
                for k in range(12):
                    dr, rl, rh = _r_interval(point["post"]["r"][k] - point["ham"]["r"][k],
                                             ra[:, k] - rb[:, k])
                    ml, mh = _ci(rma[:, k] - rmb[:, k])
                    cell_rows_.append([L, k + 1, season_names(L)[k], target_months(L), b, dr, rl, rh,
                                       float(point["post"]["rmse"][k] - point["ham"]["rmse"][k]),
                                       ml, mh])
    return rows, cell_rows_


# -------------------------------------------------------------- outputs -----

def fmt(x):
    if isinstance(x, (float, np.floating)):
        return "" if math.isnan(x) else repr(float(x))
    return str(x)


def cell_rows(arrays):
    m = {name: metrics(a, arrays["truth"]) for name, a in method_arrays(arrays).items()}
    rows = []
    for L in LEADS:
        for k in range(12):
            for name in METHODS:
                vals = [m[name][c][L - 1, k] for c in METRIC_COLS]
                if not np.isfinite(vals[1:]).all():  # r alone may be undefined
                    raise ValueError("non-finite metric for %s lead %d month %d" % (name, L, k + 1))
                rows.append([L, k + 1, season_names(L)[k], target_months(L), name, N_YEARS] + vals)
    return rows


def lead_rows(arrays):
    m = {name: metrics(a, arrays["truth"]) for name, a in method_arrays(arrays).items()}
    return [[L, name, target_months(L), 12] + [m[name][c][L - 1].mean() for c in METRIC_COLS]
            for L in LEADS for name in METHODS]


def seed_rows(seeds):
    tb = np.broadcast_to(seeds["truth"][:, :, None, :], seeds["pre"].shape)
    m = {s: metrics(seeds[s], tb) for s in STAGES}
    rows = []
    for L in LEADS:
        for k in range(12):
            for si, seed in enumerate(SEEDS):
                for s in STAGES:
                    rows.append([L, k + 1, season_names(L)[k], target_months(L), seed, s, N_YEARS]
                                + [m[s][c][L - 1, k, si] for c in METRIC_COLS])
    return rows


def _csv_text(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for row in rows:
        w.writerow([fmt(v) for v in row])
    text = buf.getvalue()
    if _PATHLIKE.search(text):
        raise ValueError("path-like text in csv output")
    return text


def check_json_clean(obj, max_list=N_YEARS - 1):
    """No path-like strings and no per-year-length lists anywhere in a JSON-able object."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_json_clean(k, max_list)
            check_json_clean(v, max_list)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > max_list:
            raise ValueError("long list in audit output")
        for v in obj:
            check_json_clean(v, max_list)
    elif isinstance(obj, str) and _PATHLIKE.search(obj):
        raise ValueError("path-like string in audit output")


def write_outputs(out_dir, arrays, seeds, audit, draws, seed, chunk=CHUNK_DRAWS):
    """Write every output file (exclusive creation) into the fresh directory out_dir."""
    out_dir = Path(out_dir)
    paired, paired_cells = paired_tables(arrays, BLOCKS, draws, seed, chunk)
    undefined = {"undefined_r_cells": undefined_r_counts(arrays),
                 "undefined_r_seed_cells": undefined_r_seed_counts(seeds, arrays["truth"])}
    seeds = dict(seeds, truth=arrays["truth"])
    files = {"cells.csv": _csv_text(CELLS_HEADER, cell_rows(arrays)),
             "leads.csv": _csv_text(LEADS_HEADER, lead_rows(arrays)),
             "seeds.csv": _csv_text(SEEDS_HEADER, seed_rows(seeds)),
             "paired.csv": _csv_text(PAIRED_HEADER, paired),
             "paired_cells.csv": _csv_text(PAIRED_CELLS_HEADER, paired_cells)}
    audit = dict(audit, script_version=SCRIPT_VERSION,
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 methods=list(METHODS), n_years=N_YEARS, first_year=YEARS[0], last_year=YEARS[-1],
                 rows={k: len(v.splitlines()) - 1 for k, v in files.items()}, **undefined,
                 bootstrap={"generator": "numpy.random.RandomState([seed, block_years])",
                            "seed": seed, "draws": draws, "blocks": list(BLOCKS),
                            "primary_block": PRIMARY_BLOCK, "chunk_draws": chunk,
                            "ci": "percentile 2.5 and 97.5 (linear)", "a": "post",
                            "b": list(PAIRED_B)})
    check_json_clean(audit)
    files["audit.json"] = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"
    for name, text in files.items():
        with (out_dir / name).open("x", encoding="utf-8", newline="") as fh:
            fh.write(text)
    with (out_dir / "grid.npz").open("xb") as fh:
        np.savez(fh, **{k: np.asarray(arrays[k], dtype=np.float64) for k in ARRAY_KEYS})


def run_scoring(runs_root, data, ham, out, ham_scores=None, draws=DEFAULT_DRAWS,
                seed=BOOTSTRAP_SEED, labels_loader=observed_labels, chunk=CHUNK_DRAWS,
                repo_root=ROOT, allow_code_hash_drift=False):
    """Validate, score, and publish into the brand-new directory `out` (temp sibling + rename)."""
    out = ensure_unarchived(Path(out))
    partial = out.with_name(out.name + ".partial")
    if out.exists():
        raise FileExistsError("output directory already exists; never overwritten")
    if partial.exists():
        raise FileExistsError("stale .partial directory present; inspect and remove it by hand")
    ham_scores = ROOT / "results" / "Ham_scores.json" if ham_scores is None else ham_scores
    arrays, seeds, audit = _load_all(runs_root, data, ham, ham_scores, labels_loader, repo_root,
                                     allow_code_hash_drift)
    tmp = new_directory(partial)
    try:
        write_outputs(tmp, arrays, seeds, audit, draws, seed, chunk)
        if out.exists():
            raise FileExistsError("output directory appeared during scoring")
        os.rename(str(tmp), str(out))
    except BaseException:
        shutil.rmtree(str(tmp), ignore_errors=True)
        raise
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--ham", type=Path, default=ROOT / "third_party" / "DL_ENSO")
    ap.add_argument("--ham-scores", type=Path, default=ROOT / "results" / "Ham_scores.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--allow-code-hash-drift", action="store_true",
                    help="accept recorded code hashes that differ from the files on disk")
    a = ap.parse_args(argv)
    out = run_scoring(a.runs_root, a.data, a.ham, a.out, a.ham_scores, a.draws, a.seed,
                      allow_code_hash_drift=a.allow_code_hash_drift)
    print("wrote %d files to %s" % (len(os.listdir(str(out))), out.name))


if __name__ == "__main__":
    main()
