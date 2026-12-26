"""Score the 2x2 pretraining-duration x dropout factorial completion experiment (L=13..23).

Validates 396 frozen duration-v1 runs (L=13..23 x M=1..12 x S=42..44, task_id 432..827),
396 lead-v1 runs (plain24), 144 controls-v1/drop_tf runs (drop24 on matched leads),
12 size-v1 runs (plain08 parity), 3 anchored-v1/labels runs (xro_early), and grid.npz
(truth + ham). Enforces strict plain24-vs-grid parity (<= 2e-5) and quantifies cross-CPU
trajectory/MSE parity checks. Averages 3 seeds before per-cell scoring, evaluates 17
scopes and 16 paired contrasts (15 pairwise + 1 interaction) with synchronized 3-year
circular block bootstrap (pointwise 95% CIs + per-scope simultaneous 95% RMSE CIs), and
publishes 4 CSVs + audit.json atomically via <out>.partial.

Python 3.9 & NumPy 1.21.5 compatible; top-level imports are stdlib-only (plus stdlib-only
local modules). Never imports torch.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts import score_anchored as sa  # noqa: E402
from scripts import size_control as sc  # noqa: E402
from scripts import train_grid as tg  # noqa: E402

SCRIPT_VERSION = "duration_score_v1"
SCHEMA_VERSION = "duration_v1"

LEADS: Tuple[int, ...] = tuple(range(13, 24))
MONTHS: Tuple[int, ...] = tuple(range(1, 13))
SEEDS: Tuple[int, ...] = (42, 43, 44)
SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
N_LEADS = len(LEADS)  # 11
N_MONTHS = len(MONTHS)  # 12
N_CELLS = N_LEADS * N_MONTHS  # 132
N_SEEDS = len(SEEDS)  # 3
N_TASKS = N_CELLS * N_SEEDS  # 396
N_YEARS = 34
FIRST_YEAR = 1984
YEARS: Tuple[int, ...] = tuple(range(FIRST_YEAR, FIRST_YEAR + N_YEARS))

MATCH_LEADS: Tuple[int, ...] = (15, 18, 21, 23)
NEW_LEADS: Tuple[int, ...] = (13, 14, 16, 17, 19, 20, 22)
SIZE_CELLS: Tuple[Tuple[int, int], ...] = ((15, 4), (15, 12), (21, 4), (21, 12))
IGNORED_DIRS: Tuple[str, ...] = ("smoke", "logs")

EXPECTED_PARAMETERS = 75155
EXPECTED_N_TRAIN: Dict[str, int] = {"CMIP5": 2961, "SODA": 100}
PRE_SHORT_EPOCHS = 8
PRE_LONG_EPOCHS = 24
FT_EPOCHS = 10
RECIPE_INTS: Dict[str, int] = {
    "parameters": EXPECTED_PARAMETERS,
    "months": 3,
    "n_eval": N_YEARS,
    "ft_epochs": FT_EPOCHS,
    "pre_batch_size": 128,
    "ft_batch_size": 20,
    "threads": 1,
}
RECIPE_FLOATS: Dict[str, float] = {
    "pre_lr": 0.002,
    "ft_lr": 0.0005,
    "weight_decay": 0.0001,
    "grad_clip": 1.0,
}
MATCH_PRED_KEYS: Tuple[str, ...] = ("plain08_pre", "plain08_ft", "drop08_pre", "drop08_ft")
NEW_PRED_KEYS: Tuple[str, ...] = (
    "plain08_pre", "plain08_ft", "drop08_pre", "drop08_ft", "drop24_pre", "drop24_ft",
)
REQUIRED_DURATION_CODE_FILES: Tuple[str, ...] = (
    "scripts/train_duration.py",
    "scripts/train_djf.py",
    "scripts/train_grid.py",
    "scripts/lead_controls.py",
    "models/lead_controls.py",
    "models/factorial.py",
)

TRUTH_TOL = 1e-6
PARITY_TOL = 2e-5
TINY = 1e-12
BLOCK_YEARS = 3
BOOTSTRAP_SEED = 20261225
DEFAULT_DRAWS = 10000
DEFAULT_CHUNK = 500

METHOD_SPECS: Tuple[Tuple[str, str], ...] = (
    ("drop08", "pre"),
    ("drop08", "ft"),
    ("plain08", "pre"),
    ("plain08", "ft"),
    ("drop24", "pre"),
    ("drop24", "ft"),
    ("plain24", "pre"),
    ("plain24", "ft"),
    ("xro_early", "ref"),
    ("ham", "ref"),
)
SEED_METHOD_SPECS: Tuple[Tuple[str, str], ...] = tuple(
    spec for spec in METHOD_SPECS if spec[0] != "ham"
)
PAIRED_METHODS: Tuple[str, ...] = ("drop08", "plain08", "drop24", "plain24", "xro_early", "ham")
PAIRED_METHOD_SPECS: Dict[str, Tuple[str, str]] = {
    "drop08": ("drop08", "ft"),
    "plain08": ("plain08", "ft"),
    "drop24": ("drop24", "ft"),
    "plain24": ("plain24", "ft"),
    "xro_early": ("xro_early", "ref"),
    "ham": ("ham", "ref"),
}
INTERACTION_PAIR: Tuple[str, str] = ("drop08-plain08", "drop24-plain24")
PAIRED_CONTRASTS: Tuple[Tuple[str, str], ...] = tuple(
    (PAIRED_METHODS[i], PAIRED_METHODS[j])
    for i in range(len(PAIRED_METHODS))
    for j in range(i + 1, len(PAIRED_METHODS))
) + (INTERACTION_PAIR,)

CELLS_HEADER: Tuple[str, ...] = (
    "lead", "month", "season", "method", "stage", "n_years", "r", "rmse", "bias", "sd_ratio",
)
SUMMARY_HEADER: Tuple[str, ...] = (
    "scope", "method", "stage", "cells", "n_years", "r", "rmse", "bias", "sd_ratio",
)
SEEDS_HEADER: Tuple[str, ...] = (
    "scope", "method", "stage", "seed", "cells", "n_years", "r", "rmse",
)
PAIRED_HEADER: Tuple[str, ...] = (
    "scope", "a", "b", "cells", "n_years", "block_years", "draws",
    "delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high",
    "delta_r", "r_low", "r_high",
)
EXPLORATORY_NOTE = "ALL is the exploratory focus; other scopes are descriptive and not formal conclusions"


# ------------------------------------------------------------------ lazy imports
def _np() -> Any:
    import numpy as np
    return np


def _sg() -> Any:
    from scripts import score_grid as sg
    return sg


def _slc() -> Any:
    from scripts import score_lead_controls as slc
    return slc


# ----------------------------------------------------------- grid & scope specs
def expected_duration_tasks() -> List[Tuple[int, int, int, int, str]]:
    """All 396 (lead, month, seed, task_id, dirname) tuples for L=13..23."""
    out: List[Tuple[int, int, int, int, str]] = []
    for lead in LEADS:
        for month in MONTHS:
            for seed in SEEDS:
                tid = tg.encode_task(lead, month, seed)
                name = tg.run_dir_name(tg.decode_task(tid))
                out.append((lead, month, seed, tid, name))
    return out


def pred_keys_for_lead(lead: int) -> Tuple[str, ...]:
    if lead in NEW_LEADS:
        return NEW_PRED_KEYS
    if lead in MATCH_LEADS:
        return MATCH_PRED_KEYS
    raise ValueError(f"lead must be in 13..23, got {lead!r}")


def scope_defs() -> List[Tuple[str, Tuple[int, ...]]]:
    """Ordered 17 (scope_name, flat_cell_indices) tuples over the 132 (L, M) cells."""
    all_cells = [(L, M) for L in LEADS for M in MONTHS]
    size_set = set(SIZE_CELLS)
    new_set = set(NEW_LEADS)
    match_set = set(MATCH_LEADS)

    def _idx(pred: Any) -> Tuple[int, ...]:
        return tuple(i for i, (L, M) in enumerate(all_cells) if pred(L, M))

    scopes: List[Tuple[str, Tuple[int, ...]]] = [
        ("ALL", _idx(lambda L, M: True)),
        ("OTHER128", _idx(lambda L, M: (L, M) not in size_set)),
        ("NEW84", _idx(lambda L, M: L in new_set)),
        ("MATCH48", _idx(lambda L, M: L in match_set)),
        ("L13-18", _idx(lambda L, M: 13 <= L <= 18)),
        ("L19-23", _idx(lambda L, M: 19 <= L <= 23)),
    ]
    for lead in LEADS:
        scopes.append((f"L{lead:02d}", _idx(lambda L, M, target=lead: L == target)))
    return scopes


def _sanitize_code_hashes(csha: Mapping[str, str]) -> Dict[str, str]:
    return {k.replace("/", "__"): str(v) for k, v in csha.items()}


def _has_failed_marker(rdir: Path) -> bool:
    fp = rdir / "failed.json"
    return fp.exists() or fp.is_symlink()


# ------------------------------------------------------------------ validation
def check_duration_listing(runs_root: Path) -> None:
    """Enforce exact 396 task dirs under runs/duration-v1 (tolerating only smoke/logs dirs)."""
    root = Path(runs_root)
    if not root.is_dir():
        raise FileNotFoundError(f"runs-root is not a directory: {root}")
    want = {t[4] for t in expected_duration_tasks()}
    have = {
        p.name
        for p in root.iterdir()
        if not (p.name in IGNORED_DIRS and p.is_dir() and not p.is_symlink())
    }
    missing = sorted(want - have)
    extra = sorted(have - want)
    if missing or extra:
        raise ValueError(
            f"duration runs-root mismatch: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )
    for name in sorted(want):
        if not (root / name).is_dir():
            raise ValueError(f"duration entry is not a directory: {name}")


def validate_duration_manifest(
    info: Any, lead: int, month: int, seed: int, tid: int, rdir: Path
) -> Dict[str, str]:
    """Strictly validate one duration_v1 run.json and its on-disk weight/output SHA-256."""
    if not isinstance(info, dict):
        raise ValueError("run.json must be a JSON object")
    sa.check_json_clean(info, max_list=None, check_paths=False)

    pred_keys = pred_keys_for_lead(lead)
    is_new = lead in NEW_LEADS
    exp_pre_epochs = {"plain": PRE_SHORT_EPOCHS, "drop": PRE_LONG_EPOCHS if is_new else PRE_SHORT_EPOCHS}
    exp_mse_lens: Dict[str, int] = {
        "plain_pre": PRE_SHORT_EPOCHS,
        "drop_pre": PRE_LONG_EPOCHS if is_new else PRE_SHORT_EPOCHS,
        "plain08_ft": FT_EPOCHS,
        "drop08_ft": FT_EPOCHS,
    }
    if is_new:
        exp_mse_lens["drop24_ft"] = FT_EPOCHS

    faults: List[str] = []
    if info.get("schema_version") != SCHEMA_VERSION:
        faults.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if info.get("status") != "completed":
        faults.append("status must be 'completed'")
    if "smoke" in info and info["smoke"] is not False:
        faults.append("smoke must be false when present")
    if "synthetic" in info and info["synthetic"] is not False:
        faults.append("synthetic must be false when present")
    if "error" in info and info["error"] is not None:
        faults.append("error must be null when present")
    if "predictions_file" in info and info["predictions_file"] != "predictions.npz":
        faults.append("predictions_file must be 'predictions.npz' when present")
    if "include_drop24" in info and info["include_drop24"] is not is_new:
        faults.append(f"include_drop24 must be {is_new} when present")
    if "variants" in info and info["variants"] != {"plain": "fno_tf", "drop": "drop_tf"}:
        faults.append("variants must be {'plain': 'fno_tf', 'drop': 'drop_tf'} when present")

    for key, want in (
        ("task_id", tid), ("lead", lead), ("month", month), ("seed", seed), *RECIPE_INTS.items(),
    ):
        val = info.get(key)
        if not (sa._is_int(val) and val == want):
            faults.append(f"{key} must be {want}")
    if info.get("season") != SEASONS[month - 1]:
        faults.append(f"season must be {SEASONS[month - 1]!r}")
    for key, want_f in RECIPE_FLOATS.items():
        if not sa._close(info.get(key), want_f):
            faults.append(f"{key} must be {want_f}")

    nt = info.get("n_train")
    if not (
        isinstance(nt, dict)
        and set(nt) == set(EXPECTED_N_TRAIN)
        and all(sa._is_int(nt[k]) and nt[k] == v for k, v in EXPECTED_N_TRAIN.items())
    ):
        faults.append(f"n_train must be {EXPECTED_N_TRAIN}")

    pe = info.get("pre_epochs")
    if not (
        isinstance(pe, dict)
        and set(pe) == set(exp_pre_epochs)
        and all(sa._is_int(pe[k]) and pe[k] == v for k, v in exp_pre_epochs.items())
    ):
        faults.append(f"pre_epochs must be {exp_pre_epochs}")

    tmse = info.get("train_mse")
    if not (
        isinstance(tmse, dict)
        and set(tmse) == set(exp_mse_lens)
        and all(
            isinstance(tmse[k], list)
            and len(tmse[k]) == n
            and all(sa._is_num(x) and float(x) >= 0.0 for x in tmse[k])
            for k, n in exp_mse_lens.items()
        )
    ):
        faults.append("train_mse keys, lengths, or values invalid")

    if info.get("weights_saved_before_eval") is not True:
        faults.append("weights_saved_before_eval must be true")

    exp_weights = {k: f"{k}.pt" for k in pred_keys}
    if info.get("weights") != exp_weights:
        faults.append("weights manifest mismatch")

    wsha = info.get("weight_sha256")
    if not (
        isinstance(wsha, dict)
        and set(wsha) == set(pred_keys)
        and all(sa._is_hex64(v) for v in wsha.values())
    ):
        faults.append("weight_sha256 keys or digests invalid")

    osha = info.get("output_sha256")
    if not (
        isinstance(osha, dict)
        and "predictions.npz" in osha
        and all(sa._is_clean_name(k) and sa._is_hex64(v) for k, v in osha.items())
    ):
        faults.append("output_sha256 missing predictions.npz or invalid entry")

    csha = info.get("code_sha256")
    if not (
        isinstance(csha, dict)
        and set(REQUIRED_DURATION_CODE_FILES).issubset(csha)
        and all(isinstance(k, str) and bool(k) and sa._is_hex64(v) for k, v in csha.items())
    ):
        faults.append("code_sha256 missing required keys or invalid digest")

    if faults:
        raise ValueError("; ".join(faults))

    w_by_file = {f"{k}.pt": str(wsha[k]) for k in pred_keys}
    sa._verify_sha_map(rdir, w_by_file, "weight_sha256", tuple(w_by_file.keys()))
    sa._verify_sha_map(rdir, osha, "output_sha256", ("predictions.npz",))
    return dict(csha)


def validate_horizon_xro_run_json(info: Any, seed: int, xdir: Path) -> str:
    """Validate upstream horizon-v1/xro/S{seed} run.json and on-disk pre.pt SHA-256."""
    if not isinstance(info, dict):
        raise ValueError("horizon run.json must be a JSON object")
    sa.check_json_clean(info, max_list=None, check_paths=False)
    if (
        info.get("schema_version") != "horizon_v1"
        or info.get("variant") != "xro"
        or not (sa._is_int(info.get("seed")) and info["seed"] == seed)
        or info.get("status") != "completed"
        or info.get("smoke") is not False
        or info.get("error") is not None
        or ("synthetic" in info and info["synthetic"] is not False)
    ):
        raise ValueError("horizon xro run.json metadata invalid")
    hsha = info.get("sha256")
    hw = hsha.get("weights") if isinstance(hsha, dict) else None
    h_pre_sha = hw.get("pre.pt") if isinstance(hw, dict) else None
    if not sa._is_hex64(h_pre_sha):
        raise ValueError("horizon sha256.weights[pre.pt] missing or invalid")
    hpre = xdir / "pre.pt"
    if not hpre.is_file() or hpre.stat().st_size <= 0 or sa._sha256_file(hpre) != h_pre_sha:
        raise ValueError("horizon pre.pt missing or sha256 mismatch")
    return str(h_pre_sha)


def validate_anchored_labels_run_json(
    info: Any, seed: int, rdir: Path, expected_source: Mapping[str, str]
) -> Dict[str, str]:
    """Validate one anchored-v1/labels/S{seed} run.json, upstream XRO provenance, and hashes."""
    if not isinstance(info, dict) or info.get("mode") != "labels":
        raise ValueError("anchored run.json must be a JSON object with mode='labels'")
    sa._check_common_meta(info, "labels", seed, allow_mode=True)
    hp = info["hyperparams"] if "hyperparams" in info else info.get("config")
    if not isinstance(hp, dict):
        raise ValueError("hyperparams/config must be a dict")
    ep = hp["ft_epochs"] if "ft_epochs" in hp else hp.get("epochs")
    lr = hp["ft_lr"] if "ft_lr" in hp else hp.get("lr")
    bs = hp["ft_batch_size"] if "ft_batch_size" in hp else hp.get("batch_size")
    if not (
        sa._is_int(ep)
        and ep == sa.FT_EPOCHS
        and sa._close(lr, sa.FT_LR)
        and sa._close(hp.get("weight_decay"), sa.WEIGHT_DECAY)
        and sa._close(hp.get("grad_clip"), sa.GRAD_CLIP)
        and sa._is_int(bs)
        and bs == sa.FT_BATCH_SIZE
    ):
        raise ValueError("anchored hyperparams scalar mismatch")
    for k, chk in (
        ("order_seed", lambda v: sa._is_int(v) and v == seed + 1),
        ("deterministic", lambda v: v is True),
        ("threads", lambda v: sa._is_int(v) and v == 1),
    ):
        if not ((k in hp or k in info) and chk(hp[k] if k in hp else info[k])):
            raise ValueError(f"anchored missing or invalid {k}")
    if "adapter_init_seed" in hp and hp["adapter_init_seed"] is not None:
        raise ValueError("anchored labels adapter_init_seed must be null")
    sp = hp["splits"] if "splits" in hp else info.get("splits")
    if not (
        isinstance(sp, dict)
        and set(sp) == set(sa.EXP_SPLITS)
        and all(
            isinstance(sp[k], list)
            and len(sp[k]) == 2
            and all(sa._is_int(x) for x in sp[k])
            and sp[k] == w
            for k, w in sa.EXP_SPLITS.items()
        )
    ):
        raise ValueError("anchored splits missing or mismatch")
    ls = hp["lambda_schedule"] if "lambda_schedule" in hp else info.get("lambda_schedule")
    ok_z = lambda seq: (
        isinstance(seq, list)
        and len(seq) == sa.FT_EPOCHS
        and all(sa._close(a, 0.0) for a in seq)
    )
    if not (ok_z(ls) or (isinstance(ls, dict) and set(ls) == {"dev", "post"} and ok_z(ls["dev"]) and ok_z(ls["post"]))):
        raise ValueError("anchored labels lambda_schedule must be all-zero length 10")
    if "samples" in info or "samples" in hp:
        samp = info["samples"] if "samples" in info else hp.get("samples")
        if not (isinstance(samp, dict) and all(samp.get(k) is None for k in sa.EXP_PHYS_MONTHS if k in samp)):
            raise ValueError("anchored labels samples phys_months must be null")
    sa._extract_steps(info, hp)
    sa._extract_params(info, "labels")

    sha = info.get("sha256")
    if not isinstance(sha, dict):
        raise ValueError("anchored sha256 must be a dict")
    w_ver = sa._verify_sha_map(
        rdir, sha["weights"] if "weights" in sha else info.get("weight_sha256"),
        "anchored.weights", sa.REQ_WEIGHTS,
    )
    sa._verify_sha_map(
        rdir, sha.get("outputs"), "anchored.outputs", ("godas.npz",),
    )
    rc = sha.get("code")
    if not isinstance(rc, dict) or not rc or not all(sa._is_clean_name(k) and sa._is_hex64(v) for k, v in rc.items()):
        raise ValueError("anchored sha256.code missing or invalid")

    source_xro = info.get("source_xro")
    if not (
        isinstance(source_xro, dict)
        and source_xro.get("variant") == "xro"
        and sa._is_int(source_xro.get("seed"))
        and source_xro["seed"] == seed
        and source_xro.get("run_json_sha256") == expected_source["run.json"]
        and source_xro.get("pre_pt_sha256") == expected_source["pre.pt"]
    ):
        raise ValueError("anchored source_xro provenance mismatch")
    src_sha = sha.get("source")
    if not (
        isinstance(src_sha, dict)
        and src_sha.get("run.json") == expected_source["run.json"]
        and src_sha.get("pre.pt") == expected_source["pre.pt"]
        and all(sa._is_clean_name(k) and sa._is_hex64(v) for k, v in src_sha.items())
    ):
        raise ValueError("anchored sha256.source provenance mismatch")

    proof = info["save_before_eval_proof"] if "save_before_eval_proof" in info else info.get("freeze_proof")
    t0, t1, t2 = (
        (
            proof.get("weights_saved_at_monotonic"),
            proof.get("dev_eval_started_at_monotonic"),
            proof.get("godas_opened_at_monotonic"),
        )
        if isinstance(proof, dict)
        else (None, None, None)
    )
    if (
        not isinstance(proof, dict)
        or proof.get("weights_saved_before_eval") is not True
        or proof.get("weights_unchanged_after_eval") is not True
        or proof.get("godas_opened") is not True
        or not (sa._is_num(t0) and sa._is_num(t1) and sa._is_num(t2) and float(t0) <= float(t1) <= float(t2))
    ):
        raise ValueError("anchored save_before_eval_proof invalid or timestamps out of order")
    pre_w = sa._verify_sha_map(rdir, proof.get("pre_eval_weight_sha256"), "anchored.pre_eval_weight", sa.REQ_WEIGHTS)
    post_w = sa._verify_sha_map(rdir, proof.get("post_eval_weight_sha256"), "anchored.post_eval_weight", sa.REQ_WEIGHTS)
    if not (pre_w == post_w == w_ver):
        raise ValueError("anchored pre/post eval weight sha256 mismatch")
    return dict(rc)


# -------------------------------------------------------------- source loading
def _hash_records(items: Sequence[Tuple[str, ...]]) -> str:
    h = hashlib.sha256()
    for item in sorted(items):
        h.update(("\0".join(item) + "\n").encode("utf-8"))
    return h.hexdigest()


def _load_grid(grid_path: Path) -> Tuple[Dict[str, Any], str]:
    np = _np()
    gp = Path(grid_path)
    if not gp.is_file() or gp.stat().st_size <= 0:
        raise FileNotFoundError(f"grid.npz not found or empty: {gp}")
    digest = sa._sha256_file(gp)
    out: Dict[str, Any] = {}
    with np.load(str(gp), allow_pickle=False) as z:
        for key in ("truth", "pre", "post", "ham"):
            if key not in z.files:
                raise ValueError(f"grid.npz missing required key {key!r}")
            arr = z[key]
            if arr.dtype != np.float64 or arr.shape != (23, N_MONTHS, N_YEARS) or not bool(np.isfinite(arr).all()):
                raise ValueError(f"grid.npz[{key!r}] must be finite float64 (23, 12, 34)")
            # Leads 13..23 live at 0-based indices 12..22 (L - 1).
            out[key] = np.array(arr[12:23], dtype=np.float64, copy=True)
    if bool(np.any(out["truth"].std(axis=-1) <= TINY)):
        raise ValueError("grid.npz truth has zero variance on leads 13..23")
    return out, digest


def _read_duration_npz(path: Path, pred_keys: Sequence[str], want_years: Any) -> Dict[str, Any]:
    np = _np()
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"predictions.npz missing or empty: {path.name}")
    exp_keys = {"years", "truth", *pred_keys}
    out: Dict[str, Any] = {}
    with np.load(str(path), allow_pickle=False) as z:
        if set(z.files) != exp_keys:
            raise ValueError(f"predictions.npz key mismatch: got {sorted(z.files)}, expected {sorted(exp_keys)}")
        yrs = z["years"]
        if yrs.dtype != np.int32 or yrs.shape != (N_YEARS,) or not np.array_equal(yrs, want_years):
            raise ValueError("predictions.npz years must be int32 1984..2017")
        for key in ("truth", *pred_keys):
            arr = z[key]
            if arr.dtype != np.float64 or arr.shape != (N_YEARS,) or not bool(np.isfinite(arr).all()):
                raise ValueError(f"predictions.npz[{key!r}] must be finite float64 (34,)")
            out[key] = np.array(arr, dtype=np.float64, copy=True)
    return out


def _read_size_npz(path: Path, want_years: Any) -> Dict[str, Any]:
    np = _np()
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"size predictions.npz missing or empty: {path.name}")
    out: Dict[str, Any] = {}
    with np.load(str(path), allow_pickle=False) as z:
        if "years" not in z.files:
            raise ValueError("size predictions.npz missing years")
        yrs = z["years"]
        if yrs.dtype != np.int32 or yrs.shape != (N_YEARS,) or not np.array_equal(yrs, want_years):
            raise ValueError("size predictions.npz years must be int32 1984..2017")
        for key in ("truth", "pre08", "ft08"):
            if key not in z.files:
                raise ValueError(f"size predictions.npz missing {key!r}")
            arr = z[key]
            if arr.dtype != np.float64 or arr.shape != (N_YEARS,) or not bool(np.isfinite(arr).all()):
                raise ValueError(f"size predictions.npz[{key!r}] must be finite float64 (34,)")
            out[key] = np.array(arr, dtype=np.float64, copy=True)
    return out


def _check_single_code_variant(codes: Mapping[str, Dict[str, str]], label: str) -> Dict[str, str]:
    if len(codes) != 1:
        raise ValueError(f"{label}: code_sha256 is not identical across tasks ({len(codes)} variants)")
    return next(iter(codes.values()))


def _compute_parity_checks(
    truth: Any,
    grid: Mapping[str, Any],
    ens: Mapping[Tuple[str, str], Any],
    seeds: Mapping[Tuple[str, str], Any],
    size_preds: Mapping[Tuple[int, int, int], Dict[str, Any]],
    dur_plain_mse: Mapping[Tuple[int, int, int], Any],
    orig_pre_mse: Mapping[Tuple[int, int, int], Any],
    dur_drop_mse: Mapping[Tuple[int, int, int], Any],
    ctrl_pre_mse: Mapping[Tuple[int, int, int], Any],
    allow_parity_drift: bool,
) -> Dict[str, Any]:
    np = _np()
    l_pos = {L: i for i, L in enumerate(LEADS)}
    m_pos = {M: i for i, M in enumerate(MONTHS)}

    # Check 1: plain24 (lead-v1 3-seed mean) vs grid.npz -- ALWAYS HARD FAIL > 2e-5.
    d_post = np.abs(ens[("plain24", "ft")] - grid["post"])
    d_pre = np.abs(ens[("plain24", "pre")] - grid["pre"])
    max_post = float(d_post.max())
    max_pre = float(d_pre.max())
    max_g = max(max_post, max_pre)
    ok_g = bool(math.isfinite(max_g) and max_g <= PARITY_TOL)
    chk1: Dict[str, Any] = {
        "max_abs_diff_post": max_post,
        "max_abs_diff_pre": max_pre,
        "max_abs_diff": max_g,
        "mean_abs_diff_post": float(d_post.mean()),
        "mean_abs_diff_pre": float(d_pre.mean()),
        "within_tol": ok_g,
    }
    if not ok_g:
        raise ValueError(
            f"plain24_vs_grid parity violation (always hard fail): "
            f"post={max_post:.3e}, pre={max_pre:.3e}, tol={PARITY_TOL:.1e}"
        )

    # Check 2: duration plain08 vs size-v1 (12 tasks: SIZE_CELLS x SEEDS).
    max_s_pre = max_s_ft = -1.0
    worst_s_pre = worst_s_ft = ""
    n_exc_pre = n_exc_ft = 0
    sum_s_pre = sum_s_ft = 0.0
    size_ft_stack = np.empty((len(SIZE_CELLS), N_SEEDS, N_YEARS), dtype=np.float64)
    dur_ft_stack = np.empty((len(SIZE_CELLS), N_SEEDS, N_YEARS), dtype=np.float64)
    truth4 = np.empty((len(SIZE_CELLS), N_YEARS), dtype=np.float64)
    for ci, (L, M) in enumerate(SIZE_CELLS):
        li, mi = l_pos[L], m_pos[M]
        truth4[ci] = truth[li, mi]
        for si, S in enumerate(SEEDS):
            name = tg.run_dir_name(tg.GridTask(0, L, M, S))
            dp_pre = np.abs(seeds[("plain08", "pre")][si, li, mi] - size_preds[(L, M, S)]["pre08"])
            dp_ft = np.abs(seeds[("plain08", "ft")][si, li, mi] - size_preds[(L, M, S)]["ft08"])
            mp_pre, mp_ft = float(dp_pre.max()), float(dp_ft.max())
            sum_s_pre += float(dp_pre.sum())
            sum_s_ft += float(dp_ft.sum())
            if mp_pre > PARITY_TOL:
                n_exc_pre += 1
            if mp_ft > PARITY_TOL:
                n_exc_ft += 1
            if mp_pre > max_s_pre:
                max_s_pre, worst_s_pre = mp_pre, name
            if mp_ft > max_s_ft:
                max_s_ft, worst_s_ft = mp_ft, name
            dur_ft_stack[ci, si] = seeds[("plain08", "ft")][si, li, mi]
            size_ft_stack[ci, si] = size_preds[(L, M, S)]["ft08"]
    m_dur4 = sa.compute_metrics(dur_ft_stack.mean(axis=1), truth4)
    m_size4 = sa.compute_metrics(size_ft_stack.mean(axis=1), truth4)
    dr_ft4 = float(m_dur4["r"].mean() - m_size4["r"].mean())
    dm_ft4 = float(m_dur4["rmse"].mean() - m_size4["rmse"].mean())
    max_s = max(max_s_pre, max_s_ft)
    ok_s = bool(math.isfinite(max_s) and max_s <= PARITY_TOL)
    chk2: Dict[str, Any] = {
        "max_abs_diff_pre": max_s_pre,
        "max_abs_diff_ft": max_s_ft,
        "max_abs_diff": max_s,
        "mean_abs_diff_pre": sum_s_pre / float(len(SIZE_CELLS) * N_SEEDS * N_YEARS),
        "mean_abs_diff_ft": sum_s_ft / float(len(SIZE_CELLS) * N_SEEDS * N_YEARS),
        "n_tasks": len(SIZE_CELLS) * N_SEEDS,
        "n_exceeding_tol_pre": n_exc_pre,
        "n_exceeding_tol_ft": n_exc_ft,
        "worst_task_pre": worst_s_pre,
        "worst_task_ft": worst_s_ft,
        "ensemble_mean4_delta_r_ft": None if math.isnan(dr_ft4) else dr_ft4,
        "ensemble_mean4_delta_rmse_ft": dm_ft4,
        "within_tol": ok_s,
    }

    # Helper for MSE trajectory checks (Checks 3 & 4).
    def _mse_check(
        leads_seq: Sequence[int],
        a_map: Mapping[Tuple[int, int, int], Any],
        b_map: Mapping[Tuple[int, int, int], Any],
    ) -> Dict[str, Any]:
        max_d = -1.0
        worst_task = ""
        worst_epoch = 1
        sum_d = 0.0
        n_tasks_c = 0
        n_points_c = 0
        n_exc_pts = 0
        n_exc_tasks = 0
        for L in leads_seq:
            for M in MONTHS:
                for S in SEEDS:
                    n_tasks_c += 1
                    diff = np.abs(a_map[(L, M, S)] - b_map[(L, M, S)])
                    n_points_c += int(diff.size)
                    sum_d += float(diff.sum())
                    exc = int((diff > PARITY_TOL).sum())
                    n_exc_pts += exc
                    if exc > 0:
                        n_exc_tasks += 1
                    ep_idx = int(np.argmax(diff))
                    val = float(diff[ep_idx])
                    if val > max_d:
                        max_d = val
                        worst_task = tg.run_dir_name(tg.GridTask(0, L, M, S))
                        worst_epoch = ep_idx + 1
        return {
            "max_abs_diff": max_d,
            "mean_abs_diff": sum_d / float(n_points_c),
            "n_tasks": n_tasks_c,
            "n_points": n_points_c,
            "n_exceeding_tol": n_exc_pts,
            "n_tasks_exceeding_tol": n_exc_tasks,
            "worst_task": worst_task,
            "worst_epoch": worst_epoch,
            "within_tol": bool(math.isfinite(max_d) and max_d <= PARITY_TOL),
        }

    chk3 = _mse_check(LEADS, dur_plain_mse, orig_pre_mse)
    chk4 = _mse_check(MATCH_LEADS, dur_drop_mse, ctrl_pre_mse)

    drift_detected = not (chk2["within_tol"] and chk3["within_tol"] and chk4["within_tol"])
    if drift_detected:
        summary = (
            f"plain08_vs_size_n3={chk2['max_abs_diff']:.3e}, "
            f"plain08_pre_mse_vs_original={chk3['max_abs_diff']:.3e}, "
            f"drop08_pre_mse_vs_controls={chk4['max_abs_diff']:.3e}, "
            f"tol={PARITY_TOL:.1e}"
        )
        if not allow_parity_drift:
            raise ValueError(
                f"Cross-campaign parity drift exceeded tolerance ({summary}); "
                f"pass --allow-parity-drift to record deviations and proceed"
            )
        print(
            f"WARNING: cross-CPU parity drift exceeded tolerance ({summary}); "
            f"proceeding with --allow-parity-drift and recording deviations in audit.json"
        )

    return {
        "tol": PARITY_TOL,
        "allow_parity_drift": bool(allow_parity_drift),
        "cross_cpu_drift_detected": drift_detected,
        "all_within_tol": bool(ok_g and not drift_detected),
        "plain24_vs_grid": chk1,
        "plain08_vs_size_n3": chk2,
        "plain08_pre_mse_vs_original": chk3,
        "drop08_pre_mse_vs_controls": chk4,
    }


def load_all(
    runs_root: Path,
    original_root: Path,
    controls_root: Path,
    size_root: Path,
    grid_path: Path,
    anchored_root: Path,
    allow_parity_drift: bool = False,
    horizon_root: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Strictly validate and assemble all input sources into dense float64 arrays."""
    np, sg, slc = _np(), _sg(), _slc()
    runs_root = Path(runs_root)
    original_root = Path(original_root)
    controls_root = Path(controls_root)
    size_root = Path(size_root)
    anchored_root = Path(anchored_root)
    horizon_dir = Path(horizon_root) if horizon_root is not None else (anchored_root.parent / "horizon-v1")

    check_duration_listing(runs_root)
    for label, path in (
        ("original", original_root),
        ("controls", controls_root),
        ("controls/drop_tf", controls_root / "drop_tf"),
        ("size", size_root),
        ("anchored", anchored_root),
        ("anchored/labels", anchored_root / "labels"),
        ("horizon", horizon_dir),
        ("horizon/xro", horizon_dir / "xro"),
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"{label} directory not found: {path}")

    grid, grid_sha256 = _load_grid(grid_path)
    truth = grid["truth"]  # (11, 12, 34)
    want_years = np.arange(FIRST_YEAR, FIRST_YEAR + N_YEARS, dtype=np.int32)

    l_pos = {L: i for i, L in enumerate(LEADS)}
    m_pos = {M: i for i, M in enumerate(MONTHS)}
    s_pos = {S: i for i, S in enumerate(SEEDS)}

    seeds: Dict[Tuple[str, str], Any] = {
        spec: np.full((N_SEEDS, N_LEADS, N_MONTHS, N_YEARS), np.nan, dtype=np.float64)
        for spec in SEED_METHOD_SPECS
    }

    # 1. Load runs/duration-v1 (396 tasks)
    dur_codes: Dict[str, Dict[str, str]] = {}
    dur_fp: List[Tuple[str, ...]] = []
    dur_cell_truth: Dict[Tuple[int, int], Any] = {}
    dur_plain_mse: Dict[Tuple[int, int, int], Any] = {}
    dur_drop_mse: Dict[Tuple[int, int, int], Any] = {}
    max_dev_dur = 0.0
    for L, M, S, tid, name in expected_duration_tasks():
        rdir = runs_root / name
        if _has_failed_marker(rdir):
            raise ValueError(f"duration/{name}: failed.json present")
        rj = rdir / "run.json"
        if not rj.is_file():
            raise ValueError(f"duration/{name}: run.json missing")
        try:
            info = sa._load_json_strict(rj)
            csha = validate_duration_manifest(info, L, M, S, tid, rdir)
            pkeys = pred_keys_for_lead(L)
            pred = _read_duration_npz(rdir / "predictions.npz", pkeys, want_years)
        except (ValueError, OSError, EOFError) as exc:
            raise ValueError(f"duration/{name}: {exc}") from exc

        li, mi, si = l_pos[L], m_pos[M], s_pos[S]
        dev = float(np.abs(pred["truth"] - truth[li, mi]).max())
        if not (math.isfinite(dev) and dev <= TRUTH_TOL):
            raise ValueError(f"duration/{name}: truth differs from grid.npz by {dev:.3e}")
        first = dur_cell_truth.setdefault((L, M), pred["truth"])
        if not np.array_equal(first, pred["truth"]):
            raise ValueError(f"duration/{name}: truth differs across seeds in cell (L={L}, M={M})")
        max_dev_dur = max(max_dev_dur, dev)

        seeds[("plain08", "pre")][si, li, mi] = pred["plain08_pre"]
        seeds[("plain08", "ft")][si, li, mi] = pred["plain08_ft"]
        seeds[("drop08", "pre")][si, li, mi] = pred["drop08_pre"]
        seeds[("drop08", "ft")][si, li, mi] = pred["drop08_ft"]
        if L in NEW_LEADS:
            seeds[("drop24", "pre")][si, li, mi] = pred["drop24_pre"]
            seeds[("drop24", "ft")][si, li, mi] = pred["drop24_ft"]
        dur_plain_mse[(L, M, S)] = np.asarray(info["train_mse"]["plain_pre"], dtype=np.float64)
        if L in MATCH_LEADS:
            dur_drop_mse[(L, M, S)] = np.asarray(info["train_mse"]["drop_pre"], dtype=np.float64)

        dur_codes[json.dumps(csha, sort_keys=True)] = csha
        dur_fp.append((name, sa._sha256_file(rj), sa._sha256_file(rdir / "predictions.npz")))
    dur_code = _check_single_code_variant(dur_codes, "duration")

    # 2. Load runs/lead-v1 (396 tasks -> plain24)
    orig_codes: Dict[str, Dict[str, str]] = {}
    orig_fp: List[Tuple[str, ...]] = []
    orig_cell_truth: Dict[Tuple[int, int], Any] = {}
    orig_pre_mse: Dict[Tuple[int, int, int], Any] = {}
    max_dev_orig = 0.0
    for L, M, S, tid, name in expected_duration_tasks():
        rdir = original_root / name
        if not rdir.is_dir():
            raise ValueError(f"original/{name}: directory missing")
        if _has_failed_marker(rdir):
            raise ValueError(f"original/{name}: failed.json present")
        rj = rdir / "run.json"
        if not rj.is_file():
            raise ValueError(f"original/{name}: run.json missing")
        try:
            info = sa._load_json_strict(rj)
            sg.validate_manifest(info, L, M, S, tid)
            pred = sg.read_predictions(rdir / "predictions.csv")
        except (ValueError, OSError) as exc:
            raise ValueError(f"original/{name}: {exc}") from exc

        li, mi, si = l_pos[L], m_pos[M], s_pos[S]
        dev = float(np.abs(pred["truth"] - truth[li, mi]).max())
        if not (math.isfinite(dev) and dev <= TRUTH_TOL):
            raise ValueError(f"original/{name}: truth differs from grid.npz by {dev:.3e}")
        first = orig_cell_truth.setdefault((L, M), pred["truth"])
        if not np.array_equal(first, pred["truth"]):
            raise ValueError(f"original/{name}: truth differs across seeds in cell (L={L}, M={M})")
        max_dev_orig = max(max_dev_orig, dev)

        seeds[("plain24", "pre")][si, li, mi] = pred["pre"]
        seeds[("plain24", "ft")][si, li, mi] = pred["post"]
        orig_pre_mse[(L, M, S)] = np.asarray(info["train_mse"]["pre"][:PRE_SHORT_EPOCHS], dtype=np.float64)
        orig_codes[json.dumps(info["code_sha256"], sort_keys=True)] = dict(info["code_sha256"])
        orig_fp.append((name, sa._sha256_file(rj), sa._sha256_file(rdir / "predictions.csv")))
    orig_code = _check_single_code_variant(orig_codes, "original")

    # 3. Load runs/controls-v1/drop_tf (144 tasks in MATCH_LEADS -> drop24 on matched leads)
    ctrl_codes: Dict[str, Dict[str, str]] = {}
    ctrl_fp: List[Tuple[str, ...]] = []
    ctrl_cell_truth: Dict[Tuple[int, int], Any] = {}
    ctrl_pre_mse: Dict[Tuple[int, int, int], Any] = {}
    max_dev_ctrl = 0.0
    for L in MATCH_LEADS:
        for M in MONTHS:
            for S in SEEDS:
                tid = tg.encode_task(L, M, S)
                name = sg.run_name(L, M, S)
                rdir = controls_root / "drop_tf" / name
                if not rdir.is_dir():
                    raise ValueError(f"controls/drop_tf/{name}: directory missing")
                if _has_failed_marker(rdir):
                    raise ValueError(f"controls/drop_tf/{name}: failed.json present")
                rj = rdir / "run.json"
                if not rj.is_file():
                    raise ValueError(f"controls/drop_tf/{name}: run.json missing")
                try:
                    info = sa._load_json_strict(rj)
                    slc.validate_manifest(info, "drop_tf", L, M, S, tid)
                    pred = slc.read_predictions(rdir / "predictions.csv")
                except (ValueError, OSError) as exc:
                    raise ValueError(f"controls/drop_tf/{name}: {exc}") from exc

                li, mi, si = l_pos[L], m_pos[M], s_pos[S]
                dev = float(np.abs(pred["truth"] - truth[li, mi]).max())
                if not (math.isfinite(dev) and dev <= TRUTH_TOL):
                    raise ValueError(f"controls/drop_tf/{name}: truth differs from grid.npz by {dev:.3e}")
                first = ctrl_cell_truth.setdefault((L, M), pred["truth"])
                if not np.array_equal(first, pred["truth"]):
                    raise ValueError(f"controls/drop_tf/{name}: truth differs across seeds in cell (L={L}, M={M})")
                max_dev_ctrl = max(max_dev_ctrl, dev)

                seeds[("drop24", "pre")][si, li, mi] = pred["pre"]
                seeds[("drop24", "ft")][si, li, mi] = pred["post"]
                ctrl_pre_mse[(L, M, S)] = np.asarray(info["train_mse"]["pre"][:PRE_SHORT_EPOCHS], dtype=np.float64)
                ctrl_codes[json.dumps(info["code_sha256"], sort_keys=True)] = dict(info["code_sha256"])
                ctrl_fp.append((name, sa._sha256_file(rj), sa._sha256_file(rdir / "predictions.csv")))
    ctrl_code = _check_single_code_variant(ctrl_codes, "controls")

    # 4. Load runs/size-v1 (12 tasks: SIZE_CELLS x SEEDS)
    size_codes: Dict[str, Dict[str, str]] = {}
    size_fp: List[Tuple[str, ...]] = []
    size_cell_truth: Dict[Tuple[int, int], Any] = {}
    size_preds: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    max_dev_size = 0.0
    for L, M in SIZE_CELLS:
        for S in SEEDS:
            task = sc.decode_task(sc.encode_task(L, M, S))
            name = tg.run_dir_name(task)
            rdir = size_root / name
            if not rdir.is_dir():
                raise ValueError(f"size/{name}: directory missing")
            if _has_failed_marker(rdir):
                raise ValueError(f"size/{name}: failed.json present")
            try:
                info = sc._validate_run(rdir, task)
                if info.get("synthetic", False) is not False or info.get("error") is not None:
                    raise ValueError("invalid synthetic/error field")
                pred = _read_size_npz(rdir / "predictions.npz", want_years)
            except (ValueError, OSError, EOFError) as exc:
                raise ValueError(f"size/{name}: {exc}") from exc

            li, mi = l_pos[L], m_pos[M]
            dev = float(np.abs(pred["truth"] - truth[li, mi]).max())
            if not (math.isfinite(dev) and dev <= TRUTH_TOL):
                raise ValueError(f"size/{name}: truth differs from grid.npz by {dev:.3e}")
            first = size_cell_truth.setdefault((L, M), pred["truth"])
            if not np.array_equal(first, pred["truth"]):
                raise ValueError(f"size/{name}: truth differs across seeds in cell (L={L}, M={M})")
            max_dev_size = max(max_dev_size, dev)

            size_preds[(L, M, S)] = pred
            size_codes[json.dumps(info["code_sha256"], sort_keys=True)] = dict(info["code_sha256"])
            size_fp.append((name, sa._sha256_file(rdir / "run.json"), sa._sha256_file(rdir / "predictions.npz")))
    size_code = _check_single_code_variant(size_codes, "size")

    # 5. Load upstream horizon-v1/xro/S{42,43,44} + anchored-v1/labels/S{42,43,44} -> xro_early (post_early[11:22])
    anc_codes: Dict[str, Dict[str, str]] = {}
    anc_fp: List[Tuple[str, ...]] = []
    hor_fp: List[Tuple[str, ...]] = []
    anc_truth_ref: Any = None
    max_dev_anc = 0.0
    godas_shapes = {k: (sa.N_LEADS, N_MONTHS, N_YEARS) for k in sa.GODAS_KEYS_OTHER}
    for si, S in enumerate(SEEDS):
        xdir = horizon_dir / "xro" / f"S{S}"
        if not xdir.is_dir():
            raise ValueError(f"horizon/xro/S{S}: directory missing")
        if _has_failed_marker(xdir):
            raise ValueError(f"horizon/xro/S{S}: failed.json present")
        hrj = xdir / "run.json"
        if not hrj.is_file() or hrj.stat().st_size <= 0:
            raise ValueError(f"horizon/xro/S{S}: run.json missing or empty")
        try:
            hinfo = sa._load_json_strict(hrj)
            h_pre_sha = validate_horizon_xro_run_json(hinfo, S, xdir)
            h_run_sha = sa._sha256_file(hrj)
        except (ValueError, OSError) as exc:
            raise ValueError(f"horizon/xro/S{S}: {exc}") from exc
        expected_source = {"run.json": h_run_sha, "pre.pt": h_pre_sha}
        hor_fp.append((f"S{S}", h_run_sha, h_pre_sha))

        rdir = anchored_root / "labels" / f"S{S}"
        if not rdir.is_dir():
            raise ValueError(f"anchored/labels/S{S}: directory missing")
        if _has_failed_marker(rdir):
            raise ValueError(f"anchored/labels/S{S}: failed.json present")
        rj = rdir / "run.json"
        if not rj.is_file():
            raise ValueError(f"anchored/labels/S{S}: run.json missing")
        try:
            info = sa._load_json_strict(rj)
            csha = validate_anchored_labels_run_json(info, S, rdir, expected_source)
            god_a = sa.load_npz_strict(rdir / "godas.npz", godas_shapes, exact_keys=True)
        except (ValueError, OSError, EOFError) as exc:
            raise ValueError(f"anchored/labels/S{S}: {exc}") from exc

        # Leads 13..23 on 22-lead (L=2..23) arrays live at indices 11..21.
        t_sub = god_a["truth"][11:22]
        dev = float(np.abs(t_sub - truth).max())
        if not (math.isfinite(dev) and dev <= TRUTH_TOL):
            raise ValueError(f"anchored/labels/S{S}: truth differs from grid.npz by {dev:.3e}")
        if anc_truth_ref is None:
            anc_truth_ref = t_sub
        elif not np.array_equal(anc_truth_ref, t_sub):
            raise ValueError(f"anchored/labels/S{S}: truth differs across seeds")
        max_dev_anc = max(max_dev_anc, dev)

        seeds[("xro_early", "ref")][si] = god_a["post_early"][11:22]
        anc_codes[json.dumps(csha, sort_keys=True)] = csha
        anc_fp.append((f"S{S}", sa._sha256_file(rj), sa._sha256_file(rdir / "godas.npz")))
    anc_code = _check_single_code_variant(anc_codes, "anchored")

    # Verify dense completeness of every seed and ensemble array.
    for spec, arr in seeds.items():
        if arr.shape != (N_SEEDS, N_LEADS, N_MONTHS, N_YEARS) or not bool(np.isfinite(arr).all()):
            raise ValueError(f"Seed array malformed or incomplete for {spec}")

    ens: Dict[Tuple[str, str], Any] = {spec: arr.mean(axis=0) for spec, arr in seeds.items()}
    ens[("ham", "ref")] = grid["ham"].copy()
    for spec, arr in ens.items():
        if arr.shape != (N_LEADS, N_MONTHS, N_YEARS) or not bool(np.isfinite(arr).all()):
            raise ValueError(f"Ensemble array malformed or incomplete for {spec}")

    parity = _compute_parity_checks(
        truth=truth,
        grid=grid,
        ens=ens,
        seeds=seeds,
        size_preds=size_preds,
        dur_plain_mse=dur_plain_mse,
        orig_pre_mse=orig_pre_mse,
        dur_drop_mse=dur_drop_mse,
        ctrl_pre_mse=ctrl_pre_mse,
        allow_parity_drift=allow_parity_drift,
    )

    data = {"truth": truth, "ens": ens, "seeds": seeds}
    meta = {
        "counts": {
            "n_duration_tasks": N_TASKS,
            "n_original_tasks": N_TASKS,
            "n_controls_tasks": len(MATCH_LEADS) * N_MONTHS * N_SEEDS,
            "n_size_tasks": len(SIZE_CELLS) * N_SEEDS,
            "n_anchored_runs": N_SEEDS,
            "n_leads": N_LEADS,
            "n_months": N_MONTHS,
            "n_cells": N_CELLS,
            "n_seeds": N_SEEDS,
            "n_scopes": len(scope_defs()),
            "n_methods": len(METHOD_SPECS),
            "n_seed_methods": len(SEED_METHOD_SPECS),
            "n_contrasts": len(PAIRED_CONTRASTS),
        },
        "leads": list(LEADS),
        "match_leads": list(MATCH_LEADS),
        "new_leads": list(NEW_LEADS),
        "months": list(MONTHS),
        "seeds": list(SEEDS),
        "size_cells": [list(c) for c in SIZE_CELLS],
        "code_sha256": {
            "duration": _sanitize_code_hashes(dur_code),
            "original": _sanitize_code_hashes(orig_code),
            "controls": _sanitize_code_hashes(ctrl_code),
            "size": _sanitize_code_hashes(size_code),
            "anchored": _sanitize_code_hashes(anc_code),
        },
        "code_sha256_key_note": "slash replaced by double underscore for path-free audit",
        "unique_code_sha256_variants": {
            "duration": len(dur_codes),
            "original": len(orig_codes),
            "controls": len(ctrl_codes),
            "size": len(size_codes),
            "anchored": len(anc_codes),
        },
        "grid_sha256": grid_sha256,
        "input_fingerprints": {
            "duration": _hash_records(dur_fp),
            "original": _hash_records(orig_fp),
            "controls": _hash_records(ctrl_fp),
            "size": _hash_records(size_fp),
            "anchored": _hash_records(anc_fp),
            "horizon_xro": _hash_records(hor_fp),
        },
        "truth_audit": {
            "tol": TRUTH_TOL,
            "max_dev_duration_vs_grid": max_dev_dur,
            "max_dev_original_vs_grid": max_dev_orig,
            "max_dev_controls_vs_grid": max_dev_ctrl,
            "max_dev_size_vs_grid": max_dev_size,
            "max_dev_anchored_vs_grid": max_dev_anc,
        },
        "parity": parity,
    }
    return data, meta


# ----------------------------------------------------------- metrics & tables
def _contrast_vector(values_by_method: Mapping[str, Any]) -> List[Any]:
    out: List[Any] = [
        values_by_method[a] - values_by_method[b]
        for a, b in PAIRED_CONTRASTS[:-1]
    ]
    out.append(
        (values_by_method["drop08"] - values_by_method["plain08"])
        - (values_by_method["drop24"] - values_by_method["plain24"])
    )
    return out


def _build_all_tables(
    data: Mapping[str, Any],
    draws: int,
    seed: int,
    chunk: int,
) -> Tuple[Dict[str, List[List[Any]]], Dict[str, Any]]:
    np, sg, slc = _np(), _sg(), _slc()
    truth = data["truth"]
    ens = data["ens"]
    seeds = data["seeds"]
    scopes = scope_defs()

    # Ensemble metrics: each array is (11, 12) -> reshape to (132,) for scope indexing.
    emet = {spec: sa.compute_metrics(ens[spec], truth) for spec in METHOD_SPECS}
    emet_flat = {
        spec: {k: v.reshape(N_CELLS) for k, v in m.items()}
        for spec, m in emet.items()
    }

    # Per-seed metrics: each array is (3, 11, 12) -> reshape to (3, 132).
    truth_b = np.broadcast_to(truth[None, ...], (N_SEEDS, N_LEADS, N_MONTHS, N_YEARS))
    smet = {spec: sa.compute_metrics(seeds[spec], truth_b) for spec in SEED_METHOD_SPECS}
    smet_flat = {
        spec: {k: v.reshape(N_SEEDS, N_CELLS) for k, v in m.items()}
        for spec, m in smet.items()
    }

    # 1. cells.csv (1,320 rows)
    cells_rows: List[List[Any]] = []
    for li, L in enumerate(LEADS):
        for mi, M in enumerate(MONTHS):
            season = SEASONS[mi]
            for method, stage in METHOD_SPECS:
                m = emet[(method, stage)]
                r_v = float(m["r"][li, mi])
                rm_v = float(m["rmse"][li, mi])
                bi_v = float(m["bias"][li, mi])
                sd_v = float(m["sd_ratio"][li, mi])
                if not (math.isfinite(rm_v) and math.isfinite(bi_v) and math.isfinite(sd_v)) or math.isinf(r_v):
                    raise ValueError(f"Non-finite metric in cells for L{L}-M{M} {method}/{stage}")
                cells_rows.append([L, M, season, method, stage, N_YEARS, r_v, rm_v, bi_v, sd_v])

    # 2. summary.csv (170 rows)
    summary_rows: List[List[Any]] = []
    for sname, c_idx in scopes:
        idx_arr = np.asarray(c_idx, dtype=np.intp)
        n_c = len(c_idx)
        for method, stage in METHOD_SPECS:
            mf = emet_flat[(method, stage)]
            r_v = float(mf["r"][idx_arr].mean())
            rm_v = float(mf["rmse"][idx_arr].mean())
            bi_v = float(mf["bias"][idx_arr].mean())
            sd_v = float(mf["sd_ratio"][idx_arr].mean())
            if not (math.isfinite(rm_v) and math.isfinite(bi_v) and math.isfinite(sd_v)) or math.isinf(r_v):
                raise ValueError(f"Non-finite metric in summary for {sname} {method}/{stage}")
            summary_rows.append([sname, method, stage, n_c, N_YEARS, r_v, rm_v, bi_v, sd_v])

    # 3. seeds.csv (459 rows)
    seeds_rows: List[List[Any]] = []
    for sname, c_idx in scopes:
        idx_arr = np.asarray(c_idx, dtype=np.intp)
        n_c = len(c_idx)
        for method, stage in SEED_METHOD_SPECS:
            smf = smet_flat[(method, stage)]
            for si, S in enumerate(SEEDS):
                r_v = float(smf["r"][si, idx_arr].mean())
                rm_v = float(smf["rmse"][si, idx_arr].mean())
                if not math.isfinite(rm_v) or math.isinf(r_v):
                    raise ValueError(f"Non-finite metric in seeds for {sname} {method}/{stage} S{S}")
                seeds_rows.append([sname, method, stage, S, n_c, N_YEARS, r_v, rm_v])

    # 4. Synchronized 3-year circular block bootstrap -> paired.csv (272 rows)
    idx = sg.block_indices(N_YEARS, BLOCK_YEARS, draws, seed)
    truth_2d = truth.reshape(N_CELLS, N_YEARS)
    pred_2d = {
        pm: ens[PAIRED_METHOD_SPECS[pm]].reshape(N_CELLS, N_YEARS)
        for pm in PAIRED_METHODS
    }
    scope_idx_arrs = [(sname, np.asarray(c_idx, dtype=np.intp), len(c_idx)) for sname, c_idx in scopes]

    boot_r: Dict[str, Dict[str, Any]] = {
        pm: {sname: np.empty(draws, dtype=np.float64) for sname, _ in scopes}
        for pm in PAIRED_METHODS
    }
    boot_rmse: Dict[str, Dict[str, Any]] = {
        pm: {sname: np.empty(draws, dtype=np.float64) for sname, _ in scopes}
        for pm in PAIRED_METHODS
    }

    for a in range(0, draws, chunk):
        b = min(a + chunk, draws)
        sub_idx = idx[a:b]
        w_sub = slc.bootstrap_weights(sub_idx, N_YEARS)
        for pm in PAIRED_METHODS:
            r_sub, rmse_sub = slc.boot_metrics_moments(pred_2d[pm], truth_2d, w_sub, sub_idx)
            for sname, idx_arr, _ in scope_idx_arrs:
                boot_r[pm][sname][a:b] = r_sub[:, idx_arr].mean(axis=1)
                boot_rmse[pm][sname][a:b] = rmse_sub[:, idx_arr].mean(axis=1)

    paired_rows: List[List[Any]] = []
    sim_hw_by_scope: Dict[str, float] = {}
    nan_f = float("nan")

    for sname, idx_arr, n_c in scope_idx_arrs:
        pt_rmse_m = {
            pm: float(emet_flat[PAIRED_METHOD_SPECS[pm]]["rmse"][idx_arr].mean())
            for pm in PAIRED_METHODS
        }
        pt_r_m = {
            pm: float(emet_flat[PAIRED_METHOD_SPECS[pm]]["r"][idx_arr].mean())
            for pm in PAIRED_METHODS
        }
        pt_dm = np.asarray(_contrast_vector(pt_rmse_m), dtype=np.float64)
        pt_dr = np.asarray(_contrast_vector(pt_r_m), dtype=np.float64)
        bt_dm = np.column_stack(_contrast_vector({pm: boot_rmse[pm][sname] for pm in PAIRED_METHODS}))
        bt_dr = np.column_stack(_contrast_vector({pm: boot_r[pm][sname] for pm in PAIRED_METHODS}))

        hw = float(np.percentile(np.max(np.abs(bt_dm - pt_dm[None, :]), axis=1), 95.0))
        sim_hw_by_scope[sname] = hw

        for j, (ca, cb) in enumerate(PAIRED_CONTRASTS):
            dm = float(pt_dm[j])
            ml, mh = (float(x) for x in np.percentile(bt_dm[:, j], [2.5, 97.5]))
            sl_v, sh_v = dm - hw, dm + hw
            if not all(math.isfinite(v) for v in (dm, ml, mh, sl_v, sh_v)):
                raise ValueError(f"Non-finite paired RMSE stats for {sname} {ca} vs {cb}")

            dr_pt = float(pt_dr[j])
            b_dr = bt_dr[:, j]
            if math.isnan(dr_pt):
                dr, rl, rh = nan_f, nan_f, nan_f
            elif bool(np.isnan(b_dr).any()):
                dr, rl, rh = dr_pt, nan_f, nan_f
            else:
                rl, rh = (float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                dr = dr_pt

            paired_rows.append([
                sname, ca, cb, n_c, N_YEARS, BLOCK_YEARS, draws,
                dm, ml, mh, sl_v, sh_v, dr, rl, rh,
            ])

    undef_cells = {
        f"{m}_{st}": int(np.isnan(emet[(m, st)]["r"]).sum())
        for m, st in METHOD_SPECS
    }
    undef_seed_cells = {
        f"{m}_{st}": int(np.isnan(smet[(m, st)]["r"]).sum())
        for m, st in SEED_METHOD_SPECS
    }
    tables = {
        "cells.csv": cells_rows,
        "summary.csv": summary_rows,
        "seeds.csv": seeds_rows,
        "paired.csv": paired_rows,
    }
    stats_meta = {
        "scopes": [sname for sname, _ in scopes],
        "undefined_r_cells": undef_cells,
        "undefined_r_seed_cells": undef_seed_cells,
        "sim_half_width_by_scope": sim_hw_by_scope,
    }
    return tables, stats_meta


# --------------------------------------------------------------- orchestration
def run_scoring(
    runs_root: Path = Path("runs/duration-v1"),
    original_root: Path = Path("runs/lead-v1"),
    controls_root: Path = Path("runs/controls-v1"),
    size_root: Path = Path("runs/size-v1"),
    grid_path: Path = Path("runs/lead-scores-v1/grid.npz"),
    anchored_root: Path = Path("runs/anchored-v1"),
    out: Path = Path("runs/duration-scores-v1"),
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = DEFAULT_CHUNK,
    allow_parity_drift: bool = False,
    repo_root: Path = REPO_ROOT,
    horizon_root: Optional[Path] = None,
) -> Path:
    """Validate all inputs, score, bootstrap, and atomically publish 4 CSVs + audit.json."""
    if not (
        sa._is_int(draws)
        and draws >= 1
        and sa._is_int(seed)
        and 0 <= seed < 2 ** 32
        and sa._is_int(chunk)
        and chunk >= 1
    ):
        raise ValueError(f"Invalid bootstrap parameters: draws={draws!r}, seed={seed!r}, chunk={chunk!r}")

    out_p, partial = sa._ensure_safe_out(out, repo_root)
    np = _np()
    data, meta = load_all(
        runs_root=runs_root,
        original_root=original_root,
        controls_root=controls_root,
        size_root=size_root,
        grid_path=grid_path,
        anchored_root=anchored_root,
        allow_parity_drift=allow_parity_drift,
        horizon_root=horizon_root,
    )
    tables, stats_meta = _build_all_tables(data, draws=draws, seed=seed, chunk=chunk)

    specs: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
        ("cells.csv", CELLS_HEADER, ("r",)),
        ("summary.csv", SUMMARY_HEADER, ("r",)),
        ("seeds.csv", SEEDS_HEADER, ("r",)),
        ("paired.csv", PAIRED_HEADER, ("delta_r", "r_low", "r_high")),
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir(parents=False, exist_ok=False)
    try:
        csv_meta: Dict[str, Dict[str, Any]] = {}
        for fn, hdr, nan_cols in specs:
            raw = sa._serialize_csv(hdr, tables[fn], nan_cols).encode("utf-8")
            with (partial / fn).open("xb") as fh:
                fh.write(raw)
            csv_meta[fn] = {
                "rows": len(tables[fn]),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

        audit: Dict[str, Any] = dict(
            meta,
            script_version=SCRIPT_VERSION,
            schema_version=SCHEMA_VERSION,
            script_sha256=sa._sha256_file(Path(__file__)),
            versions={"python": platform.python_version(), "numpy": str(np.__version__)},
            n_years=N_YEARS,
            year_range=[FIRST_YEAR, FIRST_YEAR + N_YEARS - 1],
            scopes=stats_meta["scopes"],
            csv_files=csv_meta,
            undefined_r_cells=stats_meta["undefined_r_cells"],
            undefined_r_seed_cells=stats_meta["undefined_r_seed_cells"],
            bootstrap={
                "generator": "numpy.random.RandomState([seed, block_years])",
                "seed": int(seed),
                "draws": int(draws),
                "chunk": int(chunk),
                "block_years": BLOCK_YEARS,
                "n_years": N_YEARS,
                "n_blocks": -(-N_YEARS // BLOCK_YEARS),
                "synchronized": True,
                "ci": "percentile 2.5 and 97.5 (linear)",
                "simultaneous": "percentile 95 of max_j |boot_j - point_j| per scope across all 16 RMSE contrasts",
                "paired_methods": list(PAIRED_METHODS),
                "contrasts": [[a, b] for a, b in PAIRED_CONTRASTS],
                "sim_half_width_by_scope": stats_meta["sim_half_width_by_scope"],
            },
            exploratory_note=EXPLORATORY_NOTE,
        )
        sa.check_json_clean(audit, max_list=22)
        audit_bytes = (json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        with (partial / "audit.json").open("xb") as fh:
            fh.write(audit_bytes)

        if out_p.exists() or out_p.is_symlink():
            raise FileExistsError("Output directory appeared during scoring")
        os.rename(str(partial), str(out_p))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return out_p


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Score the 2x2 pretraining-duration x dropout factorial completion experiment (L=13..23)."
    )
    p.add_argument("--runs-root", type=Path, default=Path("runs/duration-v1"))
    p.add_argument("--original", type=Path, default=Path("runs/lead-v1"))
    p.add_argument("--controls", type=Path, default=Path("runs/controls-v1"))
    p.add_argument("--size", type=Path, default=Path("runs/size-v1"))
    p.add_argument("--grid", type=Path, default=Path("runs/lead-scores-v1/grid.npz"))
    p.add_argument("--anchored", type=Path, default=Path("runs/anchored-v1"))
    p.add_argument(
        "--horizon",
        type=Path,
        default=None,
        help="upstream horizon-v1 root (default: <anchored>/../horizon-v1)",
    )
    p.add_argument("--out", type=Path, default=Path("runs/duration-scores-v1"))
    p.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    p.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    p.add_argument(
        "--allow-parity-drift",
        action="store_true",
        help="allow cross-CPU drift > 2e-5 on size/trajectory parity checks (recorded in audit.json)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out = run_scoring(
        runs_root=a.runs_root,
        original_root=a.original,
        controls_root=a.controls,
        size_root=a.size,
        grid_path=a.grid,
        anchored_root=a.anchored,
        out=a.out,
        draws=a.draws,
        seed=a.seed,
        chunk=a.chunk,
        allow_parity_drift=a.allow_parity_drift,
        horizon_root=a.horizon,
    )
    print(f"wrote {len(os.listdir(str(out)))} files to {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
