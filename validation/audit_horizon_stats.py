"""Independent statistical verification for multi-horizon (L=2..23) Nino3.4 scores.

Verifies all 27 frozen training runs (9 variants x 3 seeds), grid baselines,
raw forecast arrays, per-cell and aggregated metrics, Murphy MSE decompositions,
explicit leave-one-year-out (LOYO) extrema, direct-slicing circular block
bootstrap CIs and simultaneous 95% bands, all 8 published CSV tables (single
or split parts), and audit metadata.

Design constraints:
- Python 3.9 compatible; strictly Python stdlib at top-level (lazy numpy import).
- Completely independent of repository modules (never imports scripts/models).
- Independent statistical algorithms: direct year slicing and two-pass centering
  for bootstrap resamples, explicit boolean-mask year deletion for LOYO.
- Zero-leakage CLI output: emits only sanitized server-side summaries or failure
  codes without file paths, filenames, or raw per-year/per-cell values.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = "horizon_v1"
VARIANTS: Tuple[str, ...] = (
    "blind", "shared", "local", "state", "both", "ro", "xro", "shrink", "linear",
)
SEEDS: Tuple[int, ...] = (42, 43, 44)
DISTILL_VARIANTS: Tuple[str, ...] = ("ro", "xro", "linear", "shrink")
PHYSICS_VARIANTS: Tuple[str, ...] = ("ro", "xro", "linear")
_FLAG_MAP: Dict[str, Tuple[bool, bool, bool]] = {
    "blind": (False, False, False),
    "shared": (False, False, True),
    "local": (True, False, True),
    "state": (False, True, True),
}
VARIANT_FLAGS: Dict[str, Dict[str, bool]] = {
    v: dict(zip(("local", "state", "season"), _FLAG_MAP.get(v, (True, True, True))))
    for v in VARIANTS
}
IGNORED_TOP_DIRS: Tuple[str, ...] = ("smoke", "logs")
N_LEADS, N_SEASONS = 22, 12
LEADS: Tuple[int, ...] = tuple(range(2, 24))
MONTHS: Tuple[int, ...] = tuple(range(1, 13))
SEASONS_3: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
SEASON_LABELS: Tuple[str, ...] = SEASONS_3 + ("ALL",)
N_GODAS_YEARS, GODAS_FIRST_YEAR = 34, 1984
N_SODA_YEARS, SODA_FIRST_YEAR = 23, 1950
BANDS: Tuple[Tuple[str, slice], ...] = (
    ("2-6", slice(0, 5)),
    ("7-12", slice(5, 11)),
    ("13-18", slice(11, 17)),
    ("19-23", slice(17, 22)),
    ("13-23", slice(11, 22)),
    ("2-23", slice(0, 22)),
)
MAIN_BAND = "13-23"
PRE_EPOCHS, FT_EPOCHS = 24, 10

EXP_HYPER_INTS: Dict[str, int] = {
    "pre_epochs": 24, "ft_epochs": 10, "pre_batch_size": 128, "ft_batch_size": 20, "threads": 1,
}
EXP_HYPER_FLOATS: Dict[str, float] = {
    "pre_lr": 0.002, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0,
}
EXP_SPLITS: Dict[str, List[int]] = {
    "cmip": [0, 141], "soda_dev_train": [0, 74], "soda_dev_val": [77, 100],
    "soda_post_train": [0, 100], "godas_eval": [2, 36],
}
EXP_SAMPLES_COMMON: Dict[str, int] = {
    "cmip_members": 21, "pre_issues": 35973, "pre_valid_targets": 781704,
    "dev_issues": 909, "dev_valid_targets": 19536, "post_issues": 1221,
    "post_valid_targets": 26400, "dev_val_issues": 297, "dev_val_valid_targets": 6072,
    "godas_issues": 429, "godas_valid_targets": 8976,
}
EXP_PHYS_MONTHS: Dict[str, int] = {
    "cmip_phys_months": 1716, "soda_dev_phys_months": 912, "soda_post_phys_months": 1224,
}
EXP_WEIGHTS: Dict[str, str] = {"pre": "pre.pt", "dev": "dev.pt", "post": "post.pt"}
EXP_OUTPUTS: Dict[str, str] = {"dev": "dev.npz", "godas": "godas.npz"}
ELAPSED_KEYS: Tuple[str, ...] = ("pre", "dev", "post", "dev_eval", "godas_eval", "total")
REQUIRED_CODE_FILES: Tuple[str, ...] = ("train_horizon.py", "horizon_data.py", "horizon.py", "recharge.py")
GRID_REQUIRED_KEYS: Tuple[str, ...] = ("truth", "pre", "post", "ham", "persistence")

TRUTH_TOL = 1e-6
TINY = 1e-12
MURPHY_TOL = 1e-10
DEFAULT_DRAWS = 10000
DEFAULT_SEED = 20261225
DEFAULT_CHUNK = 100
DEFAULT_TOL = 1e-9
DEFAULT_BOOT_TOL = 1e-8
PRIMARY_BLOCKS: Tuple[int, ...] = (3, 2, 5)
PAIRED_BLOCK = 3
AUDIT_MAX_LIST = 22

METRIC_COLS: Tuple[str, ...] = (
    "r", "rmse", "bias", "mae", "sd_ratio", "obs_sd", "pred_sd",
    "murphy_bias", "murphy_scale", "murphy_unexplained",
)
NAN_METRIC_COLS: Tuple[str, ...] = ("r", "murphy_scale", "murphy_unexplained")

GODAS_METHODS: Tuple[Tuple[str, str], ...] = (
    tuple((v, "pre") for v in VARIANTS)
    + tuple((v, "post") for v in VARIANTS)
    + (("old", "post"), ("old_pre", "pre"), ("ham", "ref"), ("persistence", "ref"))
)
SODA_METHODS: Tuple[Tuple[str, str], ...] = (
    tuple((v, "pre") for v in VARIANTS) + tuple((v, "dev") for v in VARIANTS)
)
PRIMARY_GODAS_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("xro", "post", "old", "post"),
    ("xro", "post", "ham", "ref"),
    ("xro", "post", "both", "post"),
)
PRIMARY_SODA_PAIR: Tuple[str, str, str, str] = ("xro", "dev", "both", "dev")
_POST_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("xro", "old"), ("xro", "ham"), ("xro", "both"), ("xro", "shrink"), ("xro", "ro"), ("xro", "linear"),
    ("shared", "blind"), ("shared", "old"), ("shared", "ham"), ("local", "shared"), ("state", "shared"),
    ("both", "shared"), ("both", "local"), ("both", "state"), ("both", "old"), ("both", "ham"),
    ("xro", "shared"), ("old", "ham"),
)
GODAS_PAIRED: Tuple[Tuple[str, str, str, str], ...] = (
    tuple((a, "post", b, "ref" if b == "ham" else "post") for a, b in _POST_PAIRS)
    + (("xro", "post", "xro", "pre"), ("both", "post", "both", "pre"))
)
SODA_PAIRED: Tuple[Tuple[str, str, str, str], ...] = tuple(
    (a, "dev" if ast == "post" else ast, b, "dev" if bst == "post" else bst)
    for a, ast, b, bst in GODAS_PAIRED
    if a not in ("old", "ham") and b not in ("old", "ham")
)

CELLS_HEADER: Tuple[str, ...] = ("dataset", "lead", "month", "season", "method", "stage", "n_years") + METRIC_COLS
LEADS_HEADER: Tuple[str, ...] = ("dataset", "lead", "season", "method", "stage", "cells", "n_years") + METRIC_COLS
BANDS_HEADER: Tuple[str, ...] = ("dataset", "band", "season", "method", "stage", "cells", "n_years") + METRIC_COLS
MEMBER_BANDS_HEADER: Tuple[str, ...] = (
    "dataset", "band", "season", "variant", "stage", "seed", "cells", "n_years",
) + METRIC_COLS
MEMBER_LEADS_HEADER: Tuple[str, ...] = (
    "dataset", "lead", "season", "variant", "stage", "seed", "cells", "n_years",
) + METRIC_COLS
PRIMARY_HEADER: Tuple[str, ...] = (
    "dataset", "band", "season", "metric", "a", "a_stage", "b", "b_stage", "block_years",
    "draws", "n_years", "cells", "delta", "ci_low", "ci_high", "sim_half_width",
    "sim_low", "sim_high", "loyo_min", "loyo_min_year", "loyo_max", "loyo_max_year",
    "seed42_delta", "seed43_delta", "seed44_delta",
)
PAIRED_HEADER: Tuple[str, ...] = (
    "dataset", "band", "season", "a", "a_stage", "b", "b_stage", "block_years", "draws",
    "n_years", "cells", "delta_r", "r_low", "r_high", "delta_rmse", "rmse_low",
    "rmse_high", "loyo_rmse_min", "loyo_rmse_max",
)
TABLE_HEADERS: Dict[str, Tuple[str, ...]] = {
    "godas_cells": CELLS_HEADER,
    "soda_cells": CELLS_HEADER,
    "leads": LEADS_HEADER,
    "bands": BANDS_HEADER,
    "member_bands": MEMBER_BANDS_HEADER,
    "member_leads": MEMBER_LEADS_HEADER,
    "primary": PRIMARY_HEADER,
    "paired": PAIRED_HEADER,
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_INT_RE = re.compile(r"^-?[0-9]+$")
_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")
_FILENAME_RE = re.compile(r"\b[\w.-]+\.(?:py|csv|json|npz|pt|txt|log)\b", re.IGNORECASE)


class AuditError(ValueError):
    """Sanitized statistical or contract verification failure."""

    def __init__(self, code: str, reason: str) -> None:
        self.code = str(code)
        self.reason = str(reason)
        super().__init__(f"{self.code}: {self.reason}")


class _CLIArgError(ValueError):
    """Sanitized command-line argument error."""


class _SanitizedArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that never echoes raw user paths or argv[0] on error."""

    def error(self, message: str) -> None:
        raise _CLIArgError("invalid command-line arguments")


def _np() -> Any:
    import numpy as np
    return np


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _close(v: Any, target: float, tol: float = 1e-12) -> bool:
    return _is_num(v) and abs(float(v) - target) <= tol


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(_HEX64.match(v))


def _sanitize_text(text: str, fallback: str = "verification failed") -> str:
    if not text or _PATHLIKE.search(text) or _FILENAME_RE.search(text):
        return fallback
    return text


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_strict(path: Path, label: str = "json") -> Any:
    def _reject_const(tok: str) -> None:
        raise AuditError("JSON_NONFINITE", f"{label}: non-finite constant rejected")

    try:
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw, parse_constant=_reject_const)
    except AuditError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError("JSON_INVALID", f"{label}: unreadable or invalid JSON") from exc


def check_json_clean(obj: Any, max_list: int = AUDIT_MAX_LIST) -> None:
    """Reject path-like strings, non-finite numbers, or overly long arrays."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_json_clean(k, max_list)
            check_json_clean(v, max_list)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > max_list:
            raise AuditError("JSON_LEAK", f"audit list length exceeds limit {max_list}")
        for item in obj:
            check_json_clean(item, max_list)
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise AuditError("JSON_NONFINITE", "non-finite float in audit metadata")
    elif isinstance(obj, str):
        if _PATHLIKE.search(obj):
            raise AuditError("JSON_LEAK", "path-like string detected in audit metadata")


def expected_lambda_schedule(variant: str, stage: str, epochs: int) -> List[float]:
    if variant not in DISTILL_VARIANTS:
        return [0.0] * epochs
    if stage == "pre":
        return [0.5] * epochs
    return [max(0.0, 0.5 - 0.125 * i) for i in range(epochs)]


# ------------------------------------------------------ run validation ---
def check_runs_listing(runs_root: Path) -> None:
    root = Path(runs_root)
    if not root.is_dir():
        raise AuditError("MISSING_RUNS_ROOT", "runs root directory does not exist")
    want_v = set(VARIANTS)
    have_v = {p.name for p in root.iterdir() if not (p.name in IGNORED_TOP_DIRS and p.is_dir())}
    if have_v != want_v:
        raise AuditError("RUNS_LISTING", "variant directory set mismatch")
    want_s = {f"S{s}" for s in SEEDS}
    for v in VARIANTS:
        vdir = root / v
        if not vdir.is_dir():
            raise AuditError("RUNS_LISTING", f"{v}: variant entry is not a directory")
        have_s = {p.name for p in vdir.iterdir()}
        if have_s != want_s or any(not (vdir / sd).is_dir() for sd in want_s):
            raise AuditError("RUNS_LISTING", f"{v}: seed directory set mismatch")


def validate_run_json(info: Any, variant: str, seed: int) -> None:
    """Validate run metadata strictly against train_horizon.py schema."""
    if not isinstance(info, dict):
        raise AuditError("RUN_SCHEMA", f"{variant}:S{seed}: run metadata must be an object")
    errs: List[str] = []

    def req(cond: bool, msg: str) -> None:
        if not cond:
            errs.append(msg)

    mf = info.get("model_flags")
    hp = info.get("hyperparams")
    samp = info.get("samples")
    el = info.get("epoch_losses")
    es = info.get("elapsed_seconds")
    sha = info.get("sha256")
    pr = info.get("save_before_eval_proof")

    req(info.get("schema_version") == SCHEMA_VERSION, "schema_version mismatch")
    req(info.get("status") == "completed" and info.get("smoke") is False, "status or smoke invalid")
    req(info.get("variant") == variant and _is_int(info.get("seed")) and info["seed"] == seed, "variant or seed mismatch")
    req(
        isinstance(mf, dict) and mf == VARIANT_FLAGS[variant] and all(type(v) is bool for v in mf.values()),
        "model_flags mismatch",
    )
    req(info.get("distill_mode") == (variant if variant in DISTILL_VARIANTS else None), "distill_mode mismatch")
    req(_is_int(info.get("parameters")) and info["parameters"] > 0, "parameters invalid")

    exp_ls = {
        s: expected_lambda_schedule(variant, s, PRE_EPOCHS if s == "pre" else FT_EPOCHS)
        for s in ("pre", "dev", "post")
    }
    req(
        isinstance(hp, dict)
        and all(_is_int(hp.get(k)) and hp[k] == w for k, w in EXP_HYPER_INTS.items())
        and all(_close(hp.get(k), w) for k, w in EXP_HYPER_FLOATS.items())
        and hp.get("deterministic") is True,
        "hyperparams scalar mismatch",
    )
    ls = hp.get("lambda_schedule") if isinstance(hp, dict) else None
    sp = hp.get("splits") if isinstance(hp, dict) else None
    req(
        isinstance(ls, dict)
        and set(ls) == set(exp_ls)
        and all(
            isinstance(ls[s], list)
            and len(ls[s]) == len(w)
            and all(_close(a, b) for a, b in zip(ls[s], w))
            for s, w in exp_ls.items()
        ),
        "lambda_schedule mismatch",
    )
    req(
        isinstance(sp, dict)
        and set(sp) == set(EXP_SPLITS)
        and all(
            isinstance(sp[k], list) and len(sp[k]) == 2 and all(_is_int(x) for x in sp[k]) and sp[k] == w
            for k, w in EXP_SPLITS.items()
        ),
        "splits mismatch",
    )

    exp_samp_keys = set(EXP_SAMPLES_COMMON) | set(EXP_PHYS_MONTHS)
    if not (isinstance(samp, dict) and set(samp) == exp_samp_keys):
        errs.append("samples keys mismatch")
    else:
        ok_common = all(_is_int(samp[k]) and samp[k] == w for k, w in EXP_SAMPLES_COMMON.items())
        if variant in PHYSICS_VARIANTS:
            ok_phys = all(_is_int(samp[k]) and samp[k] == w for k, w in EXP_PHYS_MONTHS.items())
        else:
            ok_phys = all(samp[k] is None for k in EXP_PHYS_MONTHS)
        req(ok_common and ok_phys, "samples values mismatch")

    el_lens = {"pre": PRE_EPOCHS, "dev": FT_EPOCHS, "post": FT_EPOCHS}
    if not (isinstance(el, dict) and set(el) == set(el_lens)):
        errs.append("epoch_losses stages invalid")
    else:
        for stage, n_ep in el_lens.items():
            entries = el[stage]
            if not (isinstance(entries, list) and len(entries) == n_ep):
                errs.append(f"epoch_losses {stage} length invalid")
                continue
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    errs.append(f"epoch_losses {stage} entry invalid")
                    break
                ok_ep = _is_int(entry.get("epoch")) and entry["epoch"] == idx + 1
                ok_lam = _close(entry.get("lambda"), exp_ls[stage][idx])
                ok_loss = _is_num(entry.get("loss")) and float(entry["loss"]) >= 0.0
                ok_obs = _is_num(entry.get("obs_mse")) and float(entry["obs_mse"]) >= 0.0
                has_dist = "distill_mse" in entry
                d_val = entry.get("distill_mse")
                ok_dist = (
                    has_dist
                    and (
                        (_is_num(d_val) and float(d_val) >= 0.0)
                        if variant in DISTILL_VARIANTS
                        else (d_val is None)
                    )
                )
                if not (ok_ep and ok_lam and ok_loss and ok_obs and ok_dist):
                    errs.append(f"epoch_losses {stage} values invalid")
                    break

    req(
        isinstance(es, dict)
        and set(es) == set(ELAPSED_KEYS)
        and all(_is_num(es[k]) and float(es[k]) >= 0.0 for k in ELAPSED_KEYS),
        "elapsed_seconds invalid",
    )
    req(info.get("weights") == EXP_WEIGHTS and info.get("outputs") == EXP_OUTPUTS, "weights or outputs manifest mismatch")

    csha = sha.get("code") if isinstance(sha, dict) else None
    wsha = sha.get("weights") if isinstance(sha, dict) else None
    osha = sha.get("outputs") if isinstance(sha, dict) else None
    req(
        isinstance(csha, dict)
        and set(REQUIRED_CODE_FILES).issubset(csha)
        and all(_is_hex64(v) for v in csha.values()),
        "code sha256 invalid",
    )
    req(
        isinstance(wsha, dict) and set(wsha) == set(EXP_WEIGHTS.values()) and all(_is_hex64(v) for v in wsha.values()),
        "weight sha256 invalid",
    )
    req(
        isinstance(osha, dict) and set(osha) == set(EXP_OUTPUTS.values()) and all(_is_hex64(v) for v in osha.values()),
        "output sha256 invalid",
    )

    t0 = pr.get("weights_saved_at_monotonic") if isinstance(pr, dict) else None
    t1 = pr.get("dev_eval_started_at_monotonic") if isinstance(pr, dict) else None
    t2 = pr.get("godas_opened_at_monotonic") if isinstance(pr, dict) else None
    req(
        isinstance(pr, dict)
        and pr.get("weights_saved_before_eval") is True
        and pr.get("godas_opened") is True
        and pr.get("weights_unchanged_after_eval") is True
        and _is_num(t0) and _is_num(t1) and _is_num(t2)
        and float(t0) <= float(t1) <= float(t2)
        and isinstance(wsha, dict)
        and pr.get("pre_eval_weight_sha256") == pr.get("post_eval_weight_sha256") == wsha,
        "save_before_eval_proof invalid",
    )

    if errs:
        raise AuditError("RUN_SCHEMA", f"{variant}:S{seed}: " + "; ".join(errs))


def load_npz_strict(
    path: Path, keys: Sequence[str], shape: Tuple[int, ...], exact_keys: bool = True, label: str = "archive",
) -> Dict[str, Any]:
    np = _np()
    if not path.is_file() or path.stat().st_size <= 0:
        raise AuditError("MISSING_ARCHIVE", f"{label}: archive missing or empty")
    out: Dict[str, Any] = {}
    try:
        with np.load(str(path), allow_pickle=False) as z:
            have, want = set(z.files), set(keys)
            if (exact_keys and have != want) or (not exact_keys and not want.issubset(have)):
                raise AuditError("ARCHIVE_KEYS", f"{label}: array key mismatch")
            for k in keys:
                arr = z[k]
                if not np.issubdtype(arr.dtype, np.floating) or arr.shape != shape:
                    raise AuditError("ARCHIVE_SHAPE", f"{label}[{k}]: invalid dtype or shape")
                f64 = np.asarray(arr, dtype=np.float64)
                if not bool(np.isfinite(f64).all()):
                    raise AuditError("ARCHIVE_NONFINITE", f"{label}[{k}]: non-finite values")
                out[k] = f64.copy()
    except AuditError:
        raise
    except (OSError, ValueError) as exc:
        raise AuditError("ARCHIVE_READ", f"{label}: failed to load archive") from exc
    return out


def load_raw_inputs(runs_root: Path, grid_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Validate all 27 runs and baseline grid archive; return raw forecast arrays and meta."""
    np = _np()
    root, grid_p = Path(runs_root), Path(grid_path)
    check_runs_listing(root)
    grid = load_npz_strict(grid_p, GRID_REQUIRED_KEYS, (23, N_SEASONS, N_GODAS_YEARS), exact_keys=False, label="grid")
    grid_truth = grid["truth"][1:]
    if bool(np.any(grid_truth.std(axis=-1) <= TINY)):
        raise AuditError("ZERO_VAR_TRUTH", "grid truth has zero-variance cell")

    g_seeds: Dict[Tuple[str, str], Any] = {
        (v, st): np.empty((len(SEEDS), N_LEADS, N_SEASONS, N_GODAS_YEARS), dtype=np.float64)
        for v in VARIANTS for st in ("pre", "post")
    }
    s_seeds: Dict[Tuple[str, str], Any] = {
        (v, st): np.empty((len(SEEDS), N_LEADS, N_SEASONS, N_SODA_YEARS), dtype=np.float64)
        for v in VARIANTS for st in ("pre", "dev")
    }
    params_by_var: Dict[str, int] = {}
    code_hashes: Dict[str, Dict[str, str]] = {}
    fp_items: List[Tuple[str, str, str, str, str]] = []
    ref_soda, ref_godas = None, None
    max_s_dev, max_g_dev, max_grid_dev = 0.0, 0.0, 0.0

    for v in VARIANTS:
        for si, seed in enumerate(SEEDS):
            tag = f"{v}:S{seed}"
            rdir = root / v / f"S{seed}"
            if (rdir / "failed.json").exists():
                raise AuditError("FAILED_RUN", f"{tag}: failure marker present")
            rj = rdir / "run.json"
            if not rj.is_file():
                raise AuditError("MISSING_RUN_META", f"{tag}: run metadata missing")
            info = _load_json_strict(rj, label=f"{tag} run metadata")
            validate_run_json(info, v, seed)

            for kind, smap in (("weight", info["sha256"]["weights"]), ("output", info["sha256"]["outputs"])):
                for fn, want_sha in smap.items():
                    fpath = rdir / fn
                    if not fpath.is_file() or fpath.stat().st_size <= 0 or _sha256_file(fpath) != want_sha:
                        raise AuditError("HASH_MISMATCH", f"{tag}: {kind} file missing, empty, or sha256 mismatch")

            dev_a = load_npz_strict(
                rdir / "dev.npz", ("truth", "pre", "dev"), (N_LEADS, N_SEASONS, N_SODA_YEARS), label=f"{tag} dev"
            )
            god_a = load_npz_strict(
                rdir / "godas.npz", ("truth", "pre", "post"), (N_LEADS, N_SEASONS, N_GODAS_YEARS), label=f"{tag} godas"
            )

            p_cnt = int(info["parameters"])
            if params_by_var.setdefault(v, p_cnt) != p_cnt:
                raise AuditError("PARAM_MISMATCH", f"{tag}: parameter count differs within variant")
            code_hashes[json.dumps(info["sha256"]["code"], sort_keys=True)] = info["sha256"]["code"]

            if bool(np.any(dev_a["truth"].std(axis=-1) <= TINY)) or bool(np.any(god_a["truth"].std(axis=-1) <= TINY)):
                raise AuditError("ZERO_VAR_TRUTH", f"{tag}: zero-variance truth cell")
            if ref_soda is None:
                ref_soda = dev_a["truth"].copy()
            if ref_godas is None:
                ref_godas = god_a["truth"].copy()

            d_s = float(np.abs(dev_a["truth"] - ref_soda).max())
            d_g = float(np.abs(god_a["truth"] - ref_godas).max())
            d_gr = float(np.abs(god_a["truth"] - grid_truth).max())
            if d_s > TRUTH_TOL or d_g > TRUTH_TOL or d_gr > TRUTH_TOL:
                raise AuditError("TRUTH_MISMATCH", f"{tag}: truth consistency tolerance exceeded")
            max_s_dev = max(max_s_dev, d_s)
            max_g_dev = max(max_g_dev, d_g)
            max_grid_dev = max(max_grid_dev, d_gr)

            g_seeds[(v, "pre")][si] = god_a["pre"]
            g_seeds[(v, "post")][si] = god_a["post"]
            s_seeds[(v, "pre")][si] = dev_a["pre"]
            s_seeds[(v, "dev")][si] = dev_a["dev"]
            fp_items.append((
                v, f"S{seed}", _sha256_file(rj),
                info["sha256"]["outputs"]["dev.npz"], info["sha256"]["outputs"]["godas.npz"],
            ))

    if len(code_hashes) != 1:
        raise AuditError("CODE_HASH_MISMATCH", "code sha256 differs across runs")

    # Average the 3 seeds BEFORE computing any ensemble metric.
    g_ens: Dict[Tuple[str, str], Any] = {k: arr.mean(axis=0) for k, arr in g_seeds.items()}
    for (name, st), gk in (
        (("old", "post"), "post"),
        (("old_pre", "pre"), "pre"),
        (("ham", "ref"), "ham"),
        (("persistence", "ref"), "persistence"),
    ):
        g_ens[(name, st)] = grid[gk][1:].copy()
    s_ens: Dict[Tuple[str, str], Any] = {k: arr.mean(axis=0) for k, arr in s_seeds.items()}

    fp = hashlib.sha256()
    for item in sorted(fp_items):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))

    meta: Dict[str, Any] = {
        "n_variants": len(VARIANTS),
        "n_seeds": len(SEEDS),
        "n_runs": len(VARIANTS) * len(SEEDS),
        "variants": list(VARIANTS),
        "seeds": list(SEEDS),
        "parameters_by_variant": params_by_var,
        "code_sha256": next(iter(code_hashes.values())),
        "input_fingerprint": fp.hexdigest(),
        "grid_sha256": _sha256_file(grid_p),
        "max_soda_truth_dev": max_s_dev,
        "max_godas_truth_dev": max_g_dev,
        "max_godas_vs_grid_dev": max_grid_dev,
        "truth_tol": TRUTH_TOL,
    }
    return (
        {"truth": grid_truth.copy(), "ens": g_ens, "seeds": g_seeds},
        {"truth": ref_soda, "ens": s_ens, "seeds": s_seeds},
        meta,
    )


# ------------------------------------ independent metrics, LOYO, bootstrap ---
def compute_cell_metrics(pred: Any, truth: Any) -> Tuple[Dict[str, Any], float]:
    """Per-cell float64 (ddof=0) metrics and Murphy MSE decomposition check."""
    np = _np()
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if p.shape != t.shape or p.ndim < 1 or p.shape[-1] < 2:
        raise AuditError("SHAPE_ERROR", "invalid array shape for cell metrics")
    if not (bool(np.isfinite(p).all()) and bool(np.isfinite(t).all())):
        raise AuditError("NONFINITE_INPUT", "non-finite values in metric inputs")

    err = p - t
    bias = err.mean(axis=-1)
    mse = (err * err).mean(axis=-1)
    rmse = np.sqrt(mse)
    mae = np.abs(err).mean(axis=-1)

    p_mean = p.mean(axis=-1, keepdims=True)
    t_mean = t.mean(axis=-1, keepdims=True)
    dp = p - p_mean
    dt = t - t_mean
    var_p = (dp * dp).mean(axis=-1)
    var_t = (dt * dt).mean(axis=-1)
    pred_sd = np.sqrt(var_p)
    obs_sd = np.sqrt(var_t)

    t_thr = np.maximum(TINY, 1e-12 * np.abs(t_mean[..., 0]))
    if bool(np.any(obs_sd <= t_thr)):
        raise AuditError("ZERO_VAR_TRUTH", "zero-variance truth cell")

    p_thr = np.maximum(TINY, 1e-12 * np.abs(p_mean[..., 0]))
    valid_p = pred_sd > p_thr
    cov = (dp * dt).mean(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(valid_p, cov / (pred_sd * obs_sd), np.nan)
        murphy_scale = np.where(valid_p, (pred_sd - r * obs_sd) ** 2, np.nan)
        murphy_unexplained = np.where(valid_p, var_t * np.maximum(0.0, 1.0 - r * r), np.nan)
    murphy_bias = bias * bias
    sd_ratio = pred_sd / obs_sd

    max_murphy_resid = 0.0
    if bool(np.any(valid_p)):
        mask = np.asarray(valid_p, dtype=bool)
        recon = (
            np.asarray(murphy_bias)[mask]
            + np.asarray(murphy_scale)[mask]
            + np.asarray(murphy_unexplained)[mask]
        )
        mse_v = np.asarray(mse)[mask]
        resid = np.abs(recon - mse_v)
        bound = MURPHY_TOL * np.maximum(1.0, mse_v)
        if bool(np.any(resid > bound)):
            raise AuditError("MURPHY_IDENTITY", "Murphy MSE decomposition identity violated")
        max_murphy_resid = float(resid.max())

    metrics = {
        "r": r, "rmse": rmse, "bias": bias, "mae": mae, "sd_ratio": sd_ratio,
        "obs_sd": obs_sd, "pred_sd": pred_sd, "murphy_bias": murphy_bias,
        "murphy_scale": murphy_scale, "murphy_unexplained": murphy_unexplained,
    }
    return metrics, max_murphy_resid


def loyo_band_rmse_direct(
    preds: Mapping[Any, Any], truth: Any, band_specs: Sequence[Tuple[str, slice]],
) -> Dict[Any, Dict[str, Any]]:
    """Independent LOYO band RMSE via explicit leave-one-year-out boolean masking."""
    np = _np()
    t_arr = np.asarray(truth, dtype=np.float64)
    if t_arr.ndim != 3 or int(t_arr.shape[2]) < 2:
        raise AuditError("SHAPE_ERROR", "LOYO requires 3D truth array with >=2 years")
    n_years = int(t_arr.shape[2])
    year_idx = np.arange(n_years)
    p_arrays = {k: np.asarray(arr, dtype=np.float64) for k, arr in preds.items()}
    for arr in p_arrays.values():
        if arr.shape != t_arr.shape:
            raise AuditError("SHAPE_ERROR", "prediction shape mismatch in LOYO")

    out: Dict[Any, Dict[str, Any]] = {
        k: {bn: np.empty(n_years, dtype=np.float64) for bn, _ in band_specs}
        for k in preds
    }
    for y in range(n_years):
        keep = year_idx != y
        t_sub = t_arr[:, :, keep]
        for k, p_arr in p_arrays.items():
            diff = p_arr[:, :, keep] - t_sub
            cell_rmse = np.sqrt((diff * diff).mean(axis=2))
            for bn, sl in band_specs:
                out[k][bn][y] = float(cell_rmse[sl, :].mean())
    return out


def circular_block_indices(n_years: int, block: int, draws: int, seed: int) -> Any:
    """Synchronized circular block bootstrap year indices [draws, n_years]."""
    np = _np()
    if not all(_is_int(x) for x in (n_years, block, draws, seed)):
        raise AuditError("BOOTSTRAP_CONFIG", "bootstrap parameters must be integers")
    if not (1 <= block <= n_years and draws >= 1 and 0 <= seed < 2 ** 32):
        raise AuditError("BOOTSTRAP_CONFIG", "bootstrap parameters out of range")
    rng = np.random.RandomState([seed, block])
    n_blk = (n_years + block - 1) // block
    starts = rng.randint(0, n_years, size=(draws, n_blk))
    offsets = np.arange(block, dtype=np.intp)
    blocks = (starts[:, :, None] + offsets[None, None, :]) % n_years
    return blocks.reshape(draws, n_blk * block)[:, :n_years].astype(np.intp)


def bootstrap_band_stats_direct(
    preds: Mapping[Any, Any],
    truth: Any,
    idx: Any,
    band_specs: Sequence[Tuple[str, slice]],
    chunk: int = DEFAULT_CHUNK,
    need_r: bool = True,
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Dict[str, Any]]]:
    """Independent chunked direct-slicing two-pass bootstrap for band RMSE and r."""
    np = _np()
    if not (_is_int(chunk) and chunk >= 1):
        raise AuditError("BOOTSTRAP_CONFIG", "chunk size must be positive integer")
    t_arr = np.asarray(truth, dtype=np.float64)
    if t_arr.ndim != 3:
        raise AuditError("SHAPE_ERROR", "truth array must be 3D for bootstrap")
    n_leads, n_seasons, n_years = int(t_arr.shape[0]), int(t_arr.shape[1]), int(t_arr.shape[2])
    if idx.ndim != 2 or int(idx.shape[1]) != n_years:
        raise AuditError("BOOTSTRAP_CONFIG", "bootstrap index shape mismatch")
    draws = int(idx.shape[0])

    t2 = t_arr.reshape(n_leads * n_seasons, n_years)
    flat_bands = [(bn, slice(sl.start * n_seasons, sl.stop * n_seasons)) for bn, sl in band_specs]
    p2_map: Dict[Any, Any] = {}
    for k, arr in preds.items():
        pa = np.asarray(arr, dtype=np.float64)
        if pa.shape != t_arr.shape:
            raise AuditError("SHAPE_ERROR", "prediction shape mismatch in bootstrap")
        p2_map[k] = pa.reshape(n_leads * n_seasons, n_years)

    out_rmse = {k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in flat_bands} for k in preds}
    out_r = {k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in flat_bands} for k in preds} if need_r else {}

    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        sel = idx[start:stop]
        t_sel = t2[:, sel]
        t_mean = t_sel.mean(axis=-1, keepdims=True)
        td = t_sel - t_mean
        sd_t = np.sqrt((td * td).mean(axis=-1))
        t_thr = np.maximum(TINY, 1e-12 * np.abs(t_mean[..., 0]))
        if bool(np.any(sd_t <= t_thr)):
            raise AuditError("ZERO_VAR_BOOT_TRUTH", "zero-variance truth in bootstrap resample")

        for k, p2 in p2_map.items():
            p_sel = p2[:, sel]
            err = p_sel - t_sel
            cell_rmse = np.sqrt((err * err).mean(axis=-1))
            for bn, sl in flat_bands:
                out_rmse[k][bn][start:stop] = cell_rmse[sl, :].mean(axis=0)
            if need_r:
                p_mean = p_sel.mean(axis=-1, keepdims=True)
                pd = p_sel - p_mean
                sd_p = np.sqrt((pd * pd).mean(axis=-1))
                p_thr = np.maximum(TINY, 1e-12 * np.abs(p_mean[..., 0]))
                cov = (pd * td).mean(axis=-1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cell_r = np.where(sd_p > p_thr, cov / (sd_p * sd_t), np.nan)
                for bn, sl in flat_bands:
                    out_r[k][bn][start:stop] = cell_r[sl, :].mean(axis=0)

    return out_r, out_rmse


# ---------------------------------------------- CSV loading & validation ---
def discover_score_csvs(scores_dir: Path) -> Dict[str, List[Path]]:
    """Locate single or split CSV files for all 8 expected tables; reject gaps/mixing/extras."""
    sdir = Path(scores_dir)
    if not sdir.is_dir():
        raise AuditError("MISSING_SCORES_DIR", "scores directory does not exist")

    entries = list(sdir.iterdir())
    if any(not p.is_file() for p in entries):
        raise AuditError("SCORES_DIR_LAYOUT", "unexpected non-file entry in scores directory")
    names = {p.name for p in entries}
    if "audit.json" not in names:
        raise AuditError("MISSING_AUDIT_META", "audit metadata missing from scores directory")

    resolved: Dict[str, List[Path]] = {}
    used_names: Set[str] = {"audit.json"}

    for stem in TABLE_HEADERS:
        single_name = f"{stem}.csv"
        part_re = re.compile(rf"^{re.escape(stem)}_part([1-9][0-9]*)\.csv$")
        has_single = single_name in names
        parts: List[Tuple[int, Path]] = []
        for p in entries:
            m = part_re.match(p.name)
            if m:
                parts.append((int(m.group(1)), p))

        if has_single and parts:
            raise AuditError("CSV_SPLIT_CONFLICT", f"table {stem}: mixed single and split CSV files")
        if not has_single and not parts:
            raise AuditError("MISSING_CSV", f"table {stem}: CSV missing")

        if has_single:
            resolved[stem] = [sdir / single_name]
            used_names.add(single_name)
        else:
            parts.sort(key=lambda item: item[0])
            part_nums = [num for num, _ in parts]
            if part_nums != list(range(1, len(part_nums) + 1)):
                raise AuditError("CSV_PART_GAP", f"table {stem}: split part numbers have gaps")
            resolved[stem] = [p for _, p in parts]
            used_names.update(p.name for _, p in parts)

    if names != used_names:
        raise AuditError("EXTRA_SCORE_FILES", "unexpected extra files in scores directory")
    return resolved


def load_csv_table(
    paths: Sequence[Path], expected_header: Sequence[str], stem: str,
) -> Tuple[List[List[str]], Dict[str, Dict[str, Any]]]:
    """Load one logical table (single file or ordered parts) and collect per-file metadata."""
    exp_hdr = list(expected_header)
    all_rows: List[List[str]] = []
    file_meta: Dict[str, Dict[str, Any]] = {}

    for path in paths:
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AuditError("CSV_READ_ERROR", f"table {stem}: unreadable CSV") from exc
        if _PATHLIKE.search(text):
            raise AuditError("CSV_LEAK", f"table {stem}: path-like string detected in CSV")
        reader = csv.reader(text.splitlines())
        rows = list(reader)
        if not rows or rows[0] != exp_hdr:
            raise AuditError("CSV_HEADER", f"table {stem}: header mismatch")
        data_rows = rows[1:]
        for r in data_rows:
            if len(r) != len(exp_hdr):
                raise AuditError("CSV_WIDTH", f"table {stem}: row column count mismatch")
        all_rows.extend(data_rows)
        file_meta[path.name] = {
            "rows": len(data_rows),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return all_rows, file_meta


def _verify_table_rows(
    stem: str,
    header: Sequence[str],
    csv_rows: Sequence[Sequence[str]],
    expected_by_key: Mapping[Tuple[str, ...], Mapping[str, Any]],
    key_cols: Sequence[str],
    str_cols: Sequence[str],
    int_cols: Sequence[str],
    float_tols: Mapping[str, float],
    nan_cols: Sequence[str],
) -> float:
    """Compare every row and cell of a CSV table against independently expected values."""
    col_idx = {c: i for i, c in enumerate(header)}
    key_indices = [col_idx[c] for c in key_cols]
    nan_set = set(nan_cols)
    seen_keys: Set[Tuple[str, ...]] = set()
    max_diff = 0.0

    for row in csv_rows:
        key = tuple(row[i] for i in key_indices)
        if key in seen_keys:
            raise AuditError("CSV_DUPLICATE_KEY", f"table {stem}: duplicate row key")
        exp = expected_by_key.get(key)
        if exp is None:
            raise AuditError("CSV_EXTRA_KEY", f"table {stem}: unexpected row key")
        seen_keys.add(key)

        for col in str_cols:
            if row[col_idx[col]] != str(exp[col]):
                raise AuditError("CSV_STR_MISMATCH", f"table {stem}: string mismatch in {col}")

        for col in int_cols:
            raw = row[col_idx[col]]
            if not _INT_RE.match(raw) or int(raw) != int(exp[col]):
                raise AuditError("CSV_INT_MISMATCH", f"table {stem}: integer mismatch in {col}")

        for col, tol in float_tols.items():
            raw = row[col_idx[col]]
            exp_v = float(exp[col])
            if math.isnan(exp_v):
                if col not in nan_set or raw != "":
                    raise AuditError("CSV_NAN_MISMATCH", f"table {stem}: expected blank for NaN in {col}")
                continue
            if raw == "":
                raise AuditError("CSV_UNEXPECTED_BLANK", f"table {stem}: unexpected blank in {col}")
            if raw != raw.strip():
                raise AuditError("CSV_FORMAT", f"table {stem}: untrimmed numeric cell in {col}")
            try:
                got_v = float(raw)
            except ValueError as exc:
                raise AuditError("CSV_FLOAT_PARSE", f"table {stem}: unparseable float in {col}") from exc
            if not math.isfinite(got_v):
                raise AuditError("CSV_NONFINITE", f"table {stem}: non-finite float literal in {col}")
            diff = abs(got_v - exp_v)
            if diff > tol:
                raise AuditError("CSV_VALUE_MISMATCH", f"table {stem}: tolerance exceeded in {col}")
            if diff > max_diff:
                max_diff = diff

    if len(seen_keys) != len(expected_by_key) or len(csv_rows) != len(expected_by_key):
        raise AuditError("CSV_ROW_COUNT", f"table {stem}: missing expected rows")
    return max_diff


# ----------------------------------------- expected table construction ---
def _metric_dict(m: Mapping[str, Any], idx: Any, mean: bool = True) -> Dict[str, float]:
    return {c: float(m[c][idx].mean() if mean else m[c][idx]) for c in METRIC_COLS}


def _build_expected_summaries(
    ds: str,
    n_yr: int,
    methods: Sequence[Tuple[str, str]],
    stages: Sequence[str],
    met: Mapping[Tuple[str, str], Dict[str, Any]],
    smet: Mapping[Tuple[str, str], Dict[str, Any]],
) -> Tuple[
    Dict[Tuple[str, ...], Dict[str, Any]],
    Dict[Tuple[str, ...], Dict[str, Any]],
    Dict[Tuple[str, ...], Dict[str, Any]],
    Dict[Tuple[str, ...], Dict[str, Any]],
    Dict[Tuple[str, ...], Dict[str, Any]],
]:
    cells: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for li, ld in enumerate(LEADS):
        for mi, m_num in enumerate(MONTHS):
            seas = SEASONS_3[mi]
            for meth, st in methods:
                row: Dict[str, Any] = {
                    "dataset": ds, "lead": ld, "month": m_num, "season": seas,
                    "method": meth, "stage": st, "n_years": n_yr,
                }
                row.update(_metric_dict(met[(meth, st)], (li, mi), mean=False))
                cells[(ds, str(ld), str(m_num), seas, meth, st)] = row

    leads: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for li, ld in enumerate(LEADS):
        for meth, st in methods:
            row = {
                "dataset": ds, "lead": ld, "season": "ALL",
                "method": meth, "stage": st, "cells": N_SEASONS, "n_years": n_yr,
            }
            row.update(_metric_dict(met[(meth, st)], (li, slice(None)), mean=True))
            leads[(ds, str(ld), "ALL", meth, st)] = row

    bands: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for bn, sl in BANDS:
        n_b_leads = sl.stop - sl.start
        for seas in SEASON_LABELS:
            s_idx = slice(None) if seas == "ALL" else SEASONS_3.index(seas)
            n_cells = n_b_leads * (N_SEASONS if seas == "ALL" else 1)
            for meth, st in methods:
                row = {
                    "dataset": ds, "band": bn, "season": seas,
                    "method": meth, "stage": st, "cells": n_cells, "n_years": n_yr,
                }
                row.update(_metric_dict(met[(meth, st)], (sl, s_idx), mean=True))
                bands[(ds, bn, seas, meth, st)] = row

    m_bands: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for v in VARIANTS:
        for st in stages:
            for si, sd in enumerate(SEEDS):
                for bn, sl in BANDS:
                    n_cells = (sl.stop - sl.start) * N_SEASONS
                    row = {
                        "dataset": ds, "band": bn, "season": "ALL", "variant": v,
                        "stage": st, "seed": sd, "cells": n_cells, "n_years": n_yr,
                    }
                    row.update(_metric_dict(smet[(v, st)], (si, sl, slice(None)), mean=True))
                    m_bands[(ds, bn, "ALL", v, st, str(sd))] = row

    m_leads: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for v in VARIANTS:
        for st in stages:
            for si, sd in enumerate(SEEDS):
                for li, ld in enumerate(LEADS):
                    row = {
                        "dataset": ds, "lead": ld, "season": "ALL", "variant": v,
                        "stage": st, "seed": sd, "cells": N_SEASONS, "n_years": n_yr,
                    }
                    row.update(_metric_dict(smet[(v, st)], (si, li, slice(None)), mean=True))
                    m_leads[(ds, str(ld), "ALL", v, st, str(sd))] = row

    return cells, leads, bands, m_bands, m_leads


def _build_expected_primary_and_paired(
    g_data: Mapping[str, Any],
    s_data: Mapping[str, Any],
    g_met: Mapping[Tuple[str, str], Dict[str, Any]],
    s_met: Mapping[Tuple[str, str], Dict[str, Any]],
    g_smet: Mapping[Tuple[str, str], Dict[str, Any]],
    s_smet: Mapping[Tuple[str, str], Dict[str, Any]],
    draws: int,
    seed: int,
    chunk: int,
) -> Tuple[Dict[Tuple[str, ...], Dict[str, Any]], Dict[Tuple[str, ...], Dict[str, Any]]]:
    np = _np()
    nan_f = float("nan")
    main_sl = dict(BANDS)[MAIN_BAND]
    main_spec = [(MAIN_BAND, main_sl)]
    main_cells = (main_sl.stop - main_sl.start) * N_SEASONS

    g_keys = sorted({(a, ast) for a, ast, _, _ in GODAS_PAIRED} | {(b, bst) for _, _, b, bst in GODAS_PAIRED})
    s_keys = sorted({(a, ast) for a, ast, _, _ in SODA_PAIRED} | {(b, bst) for _, _, b, bst in SODA_PAIRED})

    g_loyo = loyo_band_rmse_direct({k: g_data["ens"][k] for k in g_keys}, g_data["truth"], BANDS)
    s_loyo = loyo_band_rmse_direct({k: s_data["ens"][k] for k in s_keys}, s_data["truth"], BANDS)

    g_idx3 = circular_block_indices(N_GODAS_YEARS, PAIRED_BLOCK, draws, seed)
    s_idx3 = circular_block_indices(N_SODA_YEARS, PAIRED_BLOCK, draws, seed)
    g_br3, g_bm3 = bootstrap_band_stats_direct(
        {k: g_data["ens"][k] for k in g_keys}, g_data["truth"], g_idx3, BANDS, chunk=chunk, need_r=True,
    )
    s_br3, s_bm3 = bootstrap_band_stats_direct(
        {k: s_data["ens"][k] for k in s_keys}, s_data["truth"], s_idx3, BANDS, chunk=chunk, need_r=True,
    )

    def _make_primary_row(
        ds: str, first_year: int, n_yr: int, pair: Tuple[str, str, str, str], blk: int,
        delta0: float, boot_d: Any, loyo_d: Any, sim_hw: float,
        smet_map: Mapping[Tuple[str, str], Dict[str, Any]],
        emet_map: Mapping[Tuple[str, str], Dict[str, Any]],
    ) -> Dict[str, Any]:
        a, ast, b, bst = pair
        ci_lo, ci_hi = (float(x) for x in np.percentile(boot_d, [2.5, 97.5]))
        imin, imax = int(np.argmin(loyo_d)), int(np.argmax(loyo_d))
        ra = [float(smet_map[(a, ast)]["rmse"][si, main_sl, :].mean()) for si in range(len(SEEDS))]
        if (b, bst) in smet_map:
            rb = [float(smet_map[(b, bst)]["rmse"][si, main_sl, :].mean()) for si in range(len(SEEDS))]
        else:
            rb = [float(emet_map[(b, bst)]["rmse"][main_sl, :].mean())] * len(SEEDS)
        sim_lo = nan_f if math.isnan(sim_hw) else delta0 - sim_hw
        sim_hi = nan_f if math.isnan(sim_hw) else delta0 + sim_hw
        return {
            "dataset": ds, "band": MAIN_BAND, "season": "ALL", "metric": "rmse",
            "a": a, "a_stage": ast, "b": b, "b_stage": bst,
            "block_years": blk, "draws": draws, "n_years": n_yr, "cells": main_cells,
            "delta": delta0, "ci_low": ci_lo, "ci_high": ci_hi,
            "sim_half_width": sim_hw, "sim_low": sim_lo, "sim_high": sim_hi,
            "loyo_min": float(loyo_d[imin]), "loyo_min_year": first_year + imin,
            "loyo_max": float(loyo_d[imax]), "loyo_max_year": first_year + imax,
            "seed42_delta": ra[0] - rb[0], "seed43_delta": ra[1] - rb[1], "seed44_delta": ra[2] - rb[2],
        }

    g_pk = sorted({(a, ast) for a, ast, _, _ in PRIMARY_GODAS_PAIRS} | {(b, bst) for _, _, b, bst in PRIMARY_GODAS_PAIRS})
    s_pk = [(PRIMARY_SODA_PAIR[0], PRIMARY_SODA_PAIR[1]), (PRIMARY_SODA_PAIR[2], PRIMARY_SODA_PAIR[3])]
    primary: Dict[Tuple[str, ...], Dict[str, Any]] = {}

    for blk in PRIMARY_BLOCKS:
        if blk == PAIRED_BLOCK:
            bm_g = {k: g_bm3[k][MAIN_BAND] for k in g_pk}
            bm_s = {k: s_bm3[k][MAIN_BAND] for k in s_pk}
        else:
            g_idx_b = circular_block_indices(N_GODAS_YEARS, blk, draws, seed)
            s_idx_b = circular_block_indices(N_SODA_YEARS, blk, draws, seed)
            _, bm_g_all = bootstrap_band_stats_direct(
                {k: g_data["ens"][k] for k in g_pk}, g_data["truth"], g_idx_b, main_spec, chunk=chunk, need_r=False,
            )
            _, bm_s_all = bootstrap_band_stats_direct(
                {k: s_data["ens"][k] for k in s_pk}, s_data["truth"], s_idx_b, main_spec, chunk=chunk, need_r=False,
            )
            bm_g = {k: bm_g_all[k][MAIN_BAND] for k in g_pk}
            bm_s = {k: bm_s_all[k][MAIN_BAND] for k in s_pk}

        pt3 = np.array([
            float(g_met[(a, ast)]["rmse"][main_sl, :].mean() - g_met[(b, bst)]["rmse"][main_sl, :].mean())
            for a, ast, b, bst in PRIMARY_GODAS_PAIRS
        ], dtype=np.float64)
        bt3 = np.column_stack([bm_g[(a, ast)] - bm_g[(b, bst)] for a, ast, b, bst in PRIMARY_GODAS_PAIRS])
        sim_hw = float(np.percentile(np.max(np.abs(bt3 - pt3[None, :]), axis=1), 95.0))

        for j, pair in enumerate(PRIMARY_GODAS_PAIRS):
            a, ast, b, bst = pair
            loyo_d = g_loyo[(a, ast)][MAIN_BAND] - g_loyo[(b, bst)][MAIN_BAND]
            row = _make_primary_row(
                "godas", GODAS_FIRST_YEAR, N_GODAS_YEARS, pair, blk,
                float(pt3[j]), bt3[:, j], loyo_d, sim_hw, g_smet, g_met,
            )
            primary[("godas", MAIN_BAND, "ALL", "rmse", a, ast, b, bst, str(blk))] = row

        a, ast, b, bst = PRIMARY_SODA_PAIR
        s_delta = float(s_met[(a, ast)]["rmse"][main_sl, :].mean() - s_met[(b, bst)]["rmse"][main_sl, :].mean())
        s_boot = bm_s[(a, ast)] - bm_s[(b, bst)]
        s_loyo_d = s_loyo[(a, ast)][MAIN_BAND] - s_loyo[(b, bst)][MAIN_BAND]
        row = _make_primary_row(
            "soda", SODA_FIRST_YEAR, N_SODA_YEARS, PRIMARY_SODA_PAIR, blk,
            s_delta, s_boot, s_loyo_d, nan_f, s_smet, s_met,
        )
        primary[("soda", MAIN_BAND, "ALL", "rmse", a, ast, b, bst, str(blk))] = row

    paired: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for ds, n_yr, pairs, met, br, bm, loyo in (
        ("godas", N_GODAS_YEARS, GODAS_PAIRED, g_met, g_br3, g_bm3, g_loyo),
        ("soda", N_SODA_YEARS, SODA_PAIRED, s_met, s_br3, s_bm3, s_loyo),
    ):
        for bn, sl in BANDS:
            n_cells = (sl.stop - sl.start) * N_SEASONS
            for a, ast, b, bst in pairs:
                ka, kb = (a, ast), (b, bst)
                dr = float(met[ka]["r"][sl, :].mean() - met[kb]["r"][sl, :].mean())
                b_dr = br[ka][bn] - br[kb][bn]
                if math.isnan(dr) or bool(np.isnan(b_dr).any()):
                    r_lo, r_hi = nan_f, nan_f
                else:
                    r_lo, r_hi = (float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                dm = float(met[ka]["rmse"][sl, :].mean() - met[kb]["rmse"][sl, :].mean())
                m_lo, m_hi = (float(x) for x in np.percentile(bm[ka][bn] - bm[kb][bn], [2.5, 97.5]))
                ld = loyo[ka][bn] - loyo[kb][bn]
                paired[(ds, bn, "ALL", a, ast, b, bst)] = {
                    "dataset": ds, "band": bn, "season": "ALL",
                    "a": a, "a_stage": ast, "b": b, "b_stage": bst,
                    "block_years": PAIRED_BLOCK, "draws": draws, "n_years": n_yr, "cells": n_cells,
                    "delta_r": dr, "r_low": r_lo, "r_high": r_hi,
                    "delta_rmse": dm, "rmse_low": m_lo, "rmse_high": m_hi,
                    "loyo_rmse_min": float(ld.min()), "loyo_rmse_max": float(ld.max()),
                }

    return primary, paired


# ---------------------------------------------- audit.json verification ---
def validate_audit_json(
    audit_path: Path,
    csv_file_meta: Mapping[str, Mapping[str, Any]],
    input_meta: Mapping[str, Any],
    undef_ens: Mapping[str, Mapping[str, int]],
    undef_seed: Mapping[str, Mapping[str, int]],
    draws: int,
    seed: int,
) -> None:
    """Validate audit metadata integrity, cleanliness, hashes, and counts."""
    info = _load_json_strict(audit_path, label="audit metadata")
    if not isinstance(info, dict):
        raise AuditError("AUDIT_SCHEMA", "audit metadata must be a JSON object")
    check_json_clean(info, max_list=AUDIT_MAX_LIST)

    def req(cond: bool, code: str, msg: str) -> None:
        if not cond:
            raise AuditError(code, msg)

    def _exact_int_list(obj: Any, expected: Sequence[int]) -> bool:
        return (
            isinstance(obj, list)
            and len(obj) == len(expected)
            and all(_is_int(x) and x == y for x, y in zip(obj, expected))
        )

    def _exact_int_dict(obj: Any, expected: Mapping[str, int]) -> bool:
        return (
            isinstance(obj, dict)
            and set(obj.keys()) == set(expected.keys())
            and all(_is_int(obj[k]) and obj[k] == v for k, v in expected.items())
        )

    def _exact_nested_int_dict(obj: Any, expected: Mapping[str, Mapping[str, int]]) -> bool:
        return (
            isinstance(obj, dict)
            and set(obj.keys()) == set(expected.keys())
            and all(_exact_int_dict(obj[k], v) for k, v in expected.items())
        )

    req(info.get("schema_version") == SCHEMA_VERSION, "AUDIT_SCHEMA", "audit schema_version mismatch")
    req(
        _is_int(info.get("n_variants")) and info["n_variants"] == len(VARIANTS)
        and _is_int(info.get("n_seeds")) and info["n_seeds"] == len(SEEDS)
        and _is_int(info.get("n_runs")) and info["n_runs"] == len(VARIANTS) * len(SEEDS),
        "AUDIT_SCHEMA", "audit run counts mismatch",
    )
    req(
        info.get("variants") == list(VARIANTS) and _exact_int_list(info.get("seeds"), SEEDS),
        "AUDIT_SCHEMA", "audit variants or seeds mismatch",
    )
    req(
        _is_int(info.get("n_godas_years")) and info["n_godas_years"] == N_GODAS_YEARS
        and _exact_int_list(info.get("godas_year_range"), [GODAS_FIRST_YEAR, GODAS_FIRST_YEAR + N_GODAS_YEARS - 1])
        and _is_int(info.get("n_soda_years")) and info["n_soda_years"] == N_SODA_YEARS
        and _exact_int_list(info.get("soda_year_range"), [SODA_FIRST_YEAR, SODA_FIRST_YEAR + N_SODA_YEARS - 1]),
        "AUDIT_SCHEMA", "audit year ranges mismatch",
    )
    req(
        _exact_int_dict(info.get("parameters_by_variant"), input_meta["parameters_by_variant"]),
        "AUDIT_SCHEMA", "audit parameters_by_variant mismatch",
    )
    req(info.get("code_sha256") == input_meta["code_sha256"], "AUDIT_SCHEMA", "audit code_sha256 mismatch")
    req(info.get("input_fingerprint") == input_meta["input_fingerprint"], "AUDIT_SCHEMA", "audit input_fingerprint mismatch")
    req(info.get("grid_sha256") == input_meta["grid_sha256"], "AUDIT_SCHEMA", "audit grid_sha256 mismatch")

    for dev_key in ("max_soda_truth_dev", "max_godas_truth_dev", "max_godas_vs_grid_dev"):
        req(
            dev_key in info
            and _is_num(info[dev_key])
            and 0.0 <= float(info[dev_key]) <= TRUTH_TOL
            and _close(info[dev_key], float(input_meta[dev_key]), tol=1e-12),
            "AUDIT_SCHEMA", "audit truth deviation invalid",
        )

    boot = info.get("bootstrap")
    req(
        isinstance(boot, dict)
        and _is_int(boot.get("seed")) and boot["seed"] == seed
        and _is_int(boot.get("draws")) and boot["draws"] == draws
        and _exact_int_list(boot.get("primary_blocks"), PRIMARY_BLOCKS)
        and _is_int(boot.get("paired_block")) and boot["paired_block"] == PAIRED_BLOCK,
        "AUDIT_BOOTSTRAP", "audit bootstrap metadata mismatch",
    )

    req(_exact_nested_int_dict(info.get("undefined_r_cells"), undef_ens), "AUDIT_UNDEF_R", "audit undefined_r_cells mismatch")
    req(_exact_nested_int_dict(info.get("undefined_r_seed_cells"), undef_seed), "AUDIT_UNDEF_R", "audit undefined_r_seed_cells mismatch")

    csv_meta = info.get("csv_files")
    req(isinstance(csv_meta, dict) and set(csv_meta.keys()) == set(csv_file_meta.keys()), "AUDIT_CSV_META", "audit csv_files inventory mismatch")
    for fname, exp in csv_file_meta.items():
        got = csv_meta[fname]
        req(
            isinstance(got, dict)
            and set(got.keys()) == {"rows", "bytes", "sha256"}
            and _is_int(got["rows"]) and got["rows"] == exp["rows"]
            and _is_int(got["bytes"]) and got["bytes"] == exp["bytes"]
            and _is_hex64(got["sha256"]) and got["sha256"] == exp["sha256"],
            "AUDIT_CSV_META", "audit csv_files digest or size mismatch",
        )


# ---------------------------------------------- main audit orchestrator ---
def audit_scores(
    runs_root: Path = Path("runs/horizon-v1"),
    grid_path: Path = Path("runs/lead-scores-v1/grid.npz"),
    scores_dir: Path = Path("runs/horizon-scores-v1"),
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
    chunk: int = DEFAULT_CHUNK,
    tol: float = DEFAULT_TOL,
    boot_tol: float = DEFAULT_BOOT_TOL,
) -> Dict[str, Any]:
    """Run full independent end-to-end verification and return a sanitized summary dict."""
    np = _np()
    if not (_is_int(draws) and draws >= 1 and _is_int(seed) and 0 <= seed < 2 ** 32 and _is_int(chunk) and chunk >= 1):
        raise AuditError("INVALID_ARGS", "draws, seed, or chunk out of range")
    if not (_is_num(tol) and float(tol) >= 0.0 and _is_num(boot_tol) and float(boot_tol) >= 0.0):
        raise AuditError("INVALID_ARGS", "tolerances must be non-negative finite numbers")
    tol_f, boot_tol_f = float(tol), float(boot_tol)

    # 1. Load raw runs & grid baselines directly (never reading scores as predictions).
    g_data, s_data, input_meta = load_raw_inputs(runs_root, grid_path)

    # 2. Independently compute all ensemble and per-seed cell metrics + Murphy identity checks.
    max_murphy = 0.0
    g_met: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for k in GODAS_METHODS:
        g_met[k], resid = compute_cell_metrics(g_data["ens"][k], g_data["truth"])
        max_murphy = max(max_murphy, resid)
    s_met: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for k in SODA_METHODS:
        s_met[k], resid = compute_cell_metrics(s_data["ens"][k], s_data["truth"])
        max_murphy = max(max_murphy, resid)
    g_smet: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for k, arr in g_data["seeds"].items():
        g_smet[k], resid = compute_cell_metrics(arr, np.broadcast_to(g_data["truth"][None, ...], arr.shape))
        max_murphy = max(max_murphy, resid)
    s_smet: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for k, arr in s_data["seeds"].items():
        s_smet[k], resid = compute_cell_metrics(arr, np.broadcast_to(s_data["truth"][None, ...], arr.shape))
        max_murphy = max(max_murphy, resid)

    # 3. Independently build expected values for all 8 tables.
    g_c, g_l, g_b, g_mb, g_ml = _build_expected_summaries("godas", N_GODAS_YEARS, GODAS_METHODS, ("pre", "post"), g_met, g_smet)
    s_c, s_l, s_b, s_mb, s_ml = _build_expected_summaries("soda", N_SODA_YEARS, SODA_METHODS, ("pre", "dev"), s_met, s_smet)
    exp_leads = {**g_l, **s_l}
    exp_bands = {**g_b, **s_b}
    exp_mb = {**g_mb, **s_mb}
    exp_ml = {**g_ml, **s_ml}
    exp_primary, exp_paired = _build_expected_primary_and_paired(
        g_data, s_data, g_met, s_met, g_smet, s_smet, draws=draws, seed=seed, chunk=chunk,
    )

    # 4. Discover, load, and verify all 8 CSV tables (single or multi-part).
    csv_paths = discover_score_csvs(scores_dir)
    all_csv_meta: Dict[str, Dict[str, Any]] = {}
    loaded_rows: Dict[str, List[List[str]]] = {}
    for stem, hdr in TABLE_HEADERS.items():
        rows, fmeta = load_csv_table(csv_paths[stem], hdr, stem)
        loaded_rows[stem] = rows
        all_csv_meta.update(fmeta)

    metric_tols = {c: tol_f for c in METRIC_COLS}
    primary_tols = {
        "delta": tol_f, "loyo_min": tol_f, "loyo_max": tol_f,
        "seed42_delta": tol_f, "seed43_delta": tol_f, "seed44_delta": tol_f,
        "ci_low": boot_tol_f, "ci_high": boot_tol_f,
        "sim_half_width": boot_tol_f, "sim_low": boot_tol_f, "sim_high": boot_tol_f,
    }
    paired_tols = {
        "delta_r": tol_f, "delta_rmse": tol_f, "loyo_rmse_min": tol_f, "loyo_rmse_max": tol_f,
        "r_low": boot_tol_f, "r_high": boot_tol_f, "rmse_low": boot_tol_f, "rmse_high": boot_tol_f,
    }

    max_abs_diff: Dict[str, float] = {}
    max_abs_diff["godas_cells"] = _verify_table_rows(
        "godas_cells", CELLS_HEADER, loaded_rows["godas_cells"], g_c,
        ("dataset", "lead", "month", "season", "method", "stage"),
        ("dataset", "season", "method", "stage"), ("lead", "month", "n_years"),
        metric_tols, NAN_METRIC_COLS,
    )
    max_abs_diff["soda_cells"] = _verify_table_rows(
        "soda_cells", CELLS_HEADER, loaded_rows["soda_cells"], s_c,
        ("dataset", "lead", "month", "season", "method", "stage"),
        ("dataset", "season", "method", "stage"), ("lead", "month", "n_years"),
        metric_tols, NAN_METRIC_COLS,
    )
    max_abs_diff["leads"] = _verify_table_rows(
        "leads", LEADS_HEADER, loaded_rows["leads"], exp_leads,
        ("dataset", "lead", "season", "method", "stage"),
        ("dataset", "season", "method", "stage"), ("lead", "cells", "n_years"),
        metric_tols, NAN_METRIC_COLS,
    )
    max_abs_diff["bands"] = _verify_table_rows(
        "bands", BANDS_HEADER, loaded_rows["bands"], exp_bands,
        ("dataset", "band", "season", "method", "stage"),
        ("dataset", "band", "season", "method", "stage"), ("cells", "n_years"),
        metric_tols, NAN_METRIC_COLS,
    )
    max_abs_diff["member_bands"] = _verify_table_rows(
        "member_bands", MEMBER_BANDS_HEADER, loaded_rows["member_bands"], exp_mb,
        ("dataset", "band", "season", "variant", "stage", "seed"),
        ("dataset", "band", "season", "variant", "stage"), ("seed", "cells", "n_years"),
        metric_tols, NAN_METRIC_COLS,
    )
    max_abs_diff["member_leads"] = _verify_table_rows(
        "member_leads", MEMBER_LEADS_HEADER, loaded_rows["member_leads"], exp_ml,
        ("dataset", "lead", "season", "variant", "stage", "seed"),
        ("dataset", "season", "variant", "stage"), ("lead", "seed", "cells", "n_years"),
        metric_tols, NAN_METRIC_COLS,
    )
    max_abs_diff["primary"] = _verify_table_rows(
        "primary", PRIMARY_HEADER, loaded_rows["primary"], exp_primary,
        ("dataset", "band", "season", "metric", "a", "a_stage", "b", "b_stage", "block_years"),
        ("dataset", "band", "season", "metric", "a", "a_stage", "b", "b_stage"),
        ("block_years", "draws", "n_years", "cells", "loyo_min_year", "loyo_max_year"),
        primary_tols, ("sim_half_width", "sim_low", "sim_high"),
    )
    max_abs_diff["paired"] = _verify_table_rows(
        "paired", PAIRED_HEADER, loaded_rows["paired"], exp_paired,
        ("dataset", "band", "season", "a", "a_stage", "b", "b_stage"),
        ("dataset", "band", "season", "a", "a_stage", "b", "b_stage"),
        ("block_years", "draws", "n_years", "cells"),
        paired_tols, ("delta_r", "r_low", "r_high"),
    )

    # 5. Validate audit.json metadata, file hashes, cleanliness, and undefined-r counts.
    undef_ens = {
        "godas": {f"{m}:{st}": int(np.isnan(g_met[(m, st)]["r"]).sum()) for m, st in GODAS_METHODS},
        "soda": {f"{m}:{st}": int(np.isnan(s_met[(m, st)]["r"]).sum()) for m, st in SODA_METHODS},
    }
    undef_seed = {
        "godas": {f"{v}:{st}": int(np.isnan(g_smet[(v, st)]["r"]).sum()) for v in VARIANTS for st in ("pre", "post")},
        "soda": {f"{v}:{st}": int(np.isnan(s_smet[(v, st)]["r"]).sum()) for v in VARIANTS for st in ("pre", "dev")},
    }
    validate_audit_json(
        Path(scores_dir) / "audit.json", all_csv_meta, input_meta, undef_ens, undef_seed, draws=draws, seed=seed,
    )

    row_counts = {stem: len(loaded_rows[stem]) for stem in TABLE_HEADERS}
    summary: Dict[str, Any] = {
        "status": "PASS",
        "runs_verified": input_meta["n_runs"],
        "tables_verified": len(TABLE_HEADERS),
        "total_rows_verified": sum(row_counts.values()),
        "table_rows_verified": row_counts,
        "max_abs_diff": max_abs_diff,
        "max_murphy_identity_residual": max_murphy,
        "truth_max_dev": {
            "soda": input_meta["max_soda_truth_dev"],
            "godas": input_meta["max_godas_truth_dev"],
            "godas_vs_grid": input_meta["max_godas_vs_grid_dev"],
        },
        "bootstrap": {
            "seed": seed,
            "draws": draws,
            "primary_blocks": list(PRIMARY_BLOCKS),
            "paired_block": PAIRED_BLOCK,
        },
        "tolerances": {"tol": tol_f, "boot_tol": boot_tol_f},
    }
    check_json_clean(summary, max_list=AUDIT_MAX_LIST)
    return summary


# ------------------------------------------------------------------ CLI ---
def build_arg_parser() -> argparse.ArgumentParser:
    p = _SanitizedArgumentParser(
        prog="audit_horizon_stats",
        description="Independent statistical audit for multi-horizon Nino3.4 score tables.",
    )
    p.add_argument("--runs-root", type=Path, default=Path("runs/horizon-v1"))
    p.add_argument("--grid", type=Path, default=Path("runs/lead-scores-v1/grid.npz"))
    p.add_argument("--scores", type=Path, default=Path("runs/horizon-scores-v1"))
    p.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    p.add_argument("--tol", type=float, default=DEFAULT_TOL)
    p.add_argument("--boot-tol", type=float, default=DEFAULT_BOOT_TOL)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = build_arg_parser().parse_args(argv)
        summary = audit_scores(
            runs_root=args.runs_root,
            grid_path=args.grid,
            scores_dir=args.scores,
            draws=args.draws,
            seed=args.seed,
            chunk=args.chunk,
            tol=args.tol,
            boot_tol=args.boot_tol,
        )
    except _CLIArgError:
        payload = {"status": "FAIL", "code": "CLI_ERROR", "reason": "invalid command-line arguments"}
        sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
        return 2
    except AuditError as exc:
        payload = {
            "status": "FAIL",
            "code": _sanitize_text(exc.code, "AUDIT_ERROR"),
            "reason": _sanitize_text(exc.reason, "verification failed"),
        }
        sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
        return 1
    except Exception as exc:
        payload = {"status": "FAIL", "code": "UNEXPECTED_ERROR", "reason": _sanitize_text(type(exc).__name__, "error")}
        sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
        return 1

    out_text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    if _PATHLIKE.search(out_text) or _FILENAME_RE.search(out_text):
        payload = {"status": "FAIL", "code": "SANITIZE_ERROR", "reason": "summary failed cleanliness check"}
        sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(out_text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
