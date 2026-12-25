"""Independent read-only replay and statistical audit for matched-steps runs.

Verifies the 9-variant x 3-seed matched-steps fine-tuning control (``matched_v1``,
``runs/matched-v1``) against raw SODA/GODAS NetCDF (never CMIP5), upstream
``runs/horizon-v1`` and ``runs/anchored-v1`` integrity (without replaying
upstream PyTorch weights), ``grid.npz`` baselines, 27 x 4 = 108 weight replays,
cross-run parity checks, and independent 112-row paired block-bootstrap and
summary CSV verification in ``runs/matched-scores-v1``.

Purely read-only (never writes any files). Top-level imports are Python 3.9
stdlib only; CPU single-threaded; never imports any training or scoring script.
"""
import argparse
from collections.abc import Mapping
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "matched_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = (
    "blind", "shared", "local", "state", "both", "shrink", "ro", "linear", "xro",
)
NO_PHYS_VARIANTS: Tuple[str, ...] = ("blind", "shared", "local", "state", "both")
DISTILL_VARIANTS = frozenset(("ro", "xro", "linear", "shrink"))
TEACHER_CONTROLS: Tuple[str, ...] = ("both", "shrink", "ro", "linear")
STAGES: Tuple[str, ...] = ("pre", "early", "final")
ANCHORED_MODES: Tuple[str, ...] = ("full", "labels", "readout", "adapter")
SEEDS: Tuple[int, ...] = (42, 43, 44)
IGNORED_TOP_DIRS = frozenset(("smoke", "logs"))

VARIANT_FLAGS: Dict[str, Tuple[bool, bool, bool]] = {
    "blind": (False, False, False),
    "shared": (False, False, True),
    "local": (True, False, True),
    "state": (False, True, True),
    "both": (True, True, True),
    "shrink": (True, True, True),
    "ro": (True, True, True),
    "linear": (True, True, True),
    "xro": (True, True, True),
}

WEIGHT_FILES: Tuple[str, ...] = ("dev_early.pt", "dev_final.pt", "post_early.pt", "post_final.pt")
OUTPUT_FILES: Tuple[str, ...] = ("dev.npz", "godas.npz")
MATCHED_NPZ_KEYS: Tuple[str, ...] = ("truth", "early", "final")

ANCHORED_EXTRA_METHODS: Tuple[str, ...] = (
    "anc_full_early", "anc_full_final",
    "anc_readout_early", "anc_readout_final",
    "anc_adapter_early", "anc_adapter_final",
    "anc_full_mid", "anc_out_mid",
)
MULTI_SEED_METHODS: Tuple[str, ...] = (
    tuple(f"{v}_{st}" for v in VARIANTS for st in STAGES) + ANCHORED_EXTRA_METHODS
)
SODA_METHODS: Tuple[str, ...] = MULTI_SEED_METHODS
GODAS_METHODS: Tuple[str, ...] = MULTI_SEED_METHODS + ("old", "ham")

N_LEADS, N_SEASONS = 22, 12
SODA_FIRST_YEAR, GODAS_FIRST_YEAR = 1950, 1984
LEADS: Tuple[int, ...] = tuple(range(2, 24))
SEASONS_3: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
SEASON_LABELS: Tuple[str, ...] = SEASONS_3 + ("ALL",)
BANDS: Tuple[Tuple[str, slice], ...] = (
    ("2-6", slice(0, 5)),
    ("7-12", slice(5, 11)),
    ("13-18", slice(11, 17)),
    ("19-23", slice(17, 22)),
    ("13-23", slice(11, 22)),
    ("2-23", slice(0, 22)),
)
FOCAL_BAND = "13-23"
FOCAL_SLICE = slice(11, 22)
METRIC_COLS: Tuple[str, ...] = ("r", "rmse", "mae", "bias", "sd_ratio")

EXPECTED_SCORE_FILES = frozenset(("bands.csv", "leads.csv", "member_bands.csv", "paired.csv", "audit.json"))
PAIRED_REQUIRED_COLS: Tuple[str, ...] = (
    "dataset", "family", "a", "b", "cells", "n_years", "draws", "block_years",
    "delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high",
    "delta_r", "r_low", "r_high",
)
BANDS_REQUIRED_COLS: Tuple[str, ...] = (
    "dataset", "band", "season", "method", "cells", "n_years", *METRIC_COLS,
)
LEADS_REQUIRED_COLS: Tuple[str, ...] = (
    "dataset", "lead", "method", "cells", "n_years", *METRIC_COLS,
)
MEMBER_BANDS_REQUIRED_COLS: Tuple[str, ...] = (
    "dataset", "band", "method", "seed", "cells", "n_years", *METRIC_COLS,
)

DEFAULT_ATOL = 2e-5
TRUTH_GRID_TOL = 1e-6
DELTA_TOL = 1e-9
CI_TOL = 1e-7
TINY = 1e-12
DEFAULT_DRAWS = 10000
DEFAULT_BOOT_SEED = 20261225
BOOT_BLOCK = 3
BOOT_CHUNK = 500

FORMAL_SPEC: Dict[str, Any] = {
    "ft_epochs": 10,
    "ft_batch_size": 20,
    "dev_issues": 909,
    "post_issues": 1221,
    "dev_val_issues": 297,
    "dev_val_valid_targets": 6072,
    "godas_issues": 429,
    "godas_valid_targets": 8976,
    "splits": {
        "soda_dev_train": [0, 74],
        "soda_dev_val": [77, 100],
        "soda_post_train": [0, 100],
        "godas_eval": [2, 36],
    },
    "updates": {
        "dev_early": 40,
        "dev_final": 460,
        "post_early": 50,
        "post_final": 620,
    },
    "sources": {
        "SODA": {
            "input": "SODA.input.36mon.1871_1970.nc",
            "label": "SODA.label.12mon.1873_1972.nc",
            "rows": 100,
        },
        "GODAS": {
            "input": "GODAS.input.36mon.1980_2015.nc",
            "label": "GODAS.label.12mn_3mv.1982_2017.nc",
            "rows": 36,
        },
    },
}

_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _close(v: Any, target: float) -> bool:
    return _is_num(v) and abs(float(v) - target) <= 1e-12


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _is_clean_name(v: Any) -> bool:
    return isinstance(v, str) and len(v) > 0 and v not in (".", "..") and not _PATHLIKE.search(v)


def _file_sha256(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _compute_fingerprint(items: Sequence[Tuple[str, str, str, str, str]]) -> str:
    h = sha256()
    for item in sorted(items):
        h.update(("\0".join(item) + "\n").encode("utf-8"))
    return h.hexdigest()


def _compute_parity_block(a_by_seed: Mapping[int, Any], b_by_seed: Mapping[int, Any]) -> Dict[str, Dict[str, float]]:
    import numpy as np

    a_stack = np.stack([np.asarray(a_by_seed[s], dtype=np.float64) for s in SEEDS], axis=0)
    b_stack = np.stack([np.asarray(b_by_seed[s], dtype=np.float64) for s in SEEDS], axis=0)
    out: Dict[str, Dict[str, float]] = {}
    pairs: List[Tuple[str, Any, Any]] = [(f"S{s}", a_stack[i], b_stack[i]) for i, s in enumerate(SEEDS)]
    pairs.append(("ensemble", a_stack.mean(axis=0), b_stack.mean(axis=0)))
    for lbl, ax, bx in pairs:
        d = ax - bx
        out[lbl] = {
            "max_abs_diff": float(np.abs(d).max()),
            "mean_abs_diff": float(np.abs(d).mean()),
            "rmse_diff": float(np.sqrt((d * d).mean())),
        }
    return out


def _load_json_strict(path: Path) -> Any:
    def _reject(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} in {Path(path).name}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)


def _ensure_repo() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _rh() -> Any:
    _ensure_repo()
    from validation import replay_horizon
    return replay_horizon


def _ra() -> Any:
    _ensure_repo()
    from validation import replay_anchored
    return replay_anchored


def build_pair_groups() -> Tuple[Tuple[str, str, Tuple[Tuple[str, str], ...]], ...]:
    """Return the exact 5 (dataset, family, pairs) groups totaling 112 paired rows."""
    bench = tuple((m, "old") for m in MULTI_SEED_METHODS) + tuple((m, "ham") for m in MULTI_SEED_METHODS)
    teacher = tuple((f"xro_{st}", f"{other}_{st}") for other in TEACHER_CONTROLS for st in STAGES)
    updates = tuple((f"{v}_early", f"{v}_final") for v in VARIANTS)
    return (
        ("godas", "benchmark", bench),
        ("soda", "teacher", teacher),
        ("godas", "teacher", teacher),
        ("soda", "updates", updates),
        ("godas", "updates", updates),
    )


PAIRED_GROUPS: Tuple[Tuple[str, str, Tuple[Tuple[str, str], ...]], ...] = build_pair_groups()
ALL_PAIRS: Tuple[Tuple[str, str, str, str], ...] = tuple(
    (ds, fam, a, b) for ds, fam, pairs in PAIRED_GROUPS for a, b in pairs
)


# ------------------------------------------------------ directory & manifests ---
def check_dir_listing(root: Path, expected_names: Sequence[str], label: str) -> None:
    """Verify exact top-level group dirs (ignoring smoke/logs) and S42/S43/S44 subdirs."""
    root_p = Path(root)
    if not root_p.is_dir():
        raise FileNotFoundError(f"Missing {label} directory: {root_p}")
    want = set(expected_names)
    have = {p.name for p in root_p.iterdir() if not (p.name in IGNORED_TOP_DIRS and p.is_dir())}
    _req(have == want, f"{label}: subdir mismatch (missing={sorted(want - have)}, extra={sorted(have - want)})")
    want_s = {f"S{s}" for s in SEEDS}
    for name in expected_names:
        sub = root_p / name
        _req(sub.is_dir(), f"{label}/{name}: expected directory")
        have_s = {p.name for p in sub.iterdir()}
        _req(
            have_s == want_s and all((sub / sd).is_dir() for sd in want_s),
            f"{label}/{name}: seed dir mismatch (missing={sorted(want_s - have_s)}, extra={sorted(have_s - want_s)})",
        )


def _check_zero_lambda(obj: Any, ft_ep: int, ctx: str) -> None:
    def _all_zero(seq: Any) -> bool:
        return isinstance(seq, list) and len(seq) == ft_ep and all(_close(x, 0.0) for x in seq)

    if isinstance(obj, dict):
        _req(set(obj) == {"dev", "post"} and _all_zero(obj["dev"]) and _all_zero(obj["post"]), f"{ctx}: non-zero or bad lambda_schedule")
    else:
        _req(_all_zero(obj), f"{ctx}: non-zero or bad lambda_schedule")


def check_matched_manifest(
    run_dir: Path,
    variant: str,
    seed: int,
    expected_pre_sha: str,
    expected_src_run_sha: str,
    *,
    expected_params: Optional[int] = None,
    spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Strictly verify a matched-v1 task directory and run.json (pure stdlib)."""
    _req(variant in VARIANT_FLAGS and _is_int(seed) and seed in SEEDS, f"Bad variant/seed: {variant!r}/{seed!r}")
    cfg, rdir = (FORMAL_SPEC if spec is None else spec), Path(run_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Missing matched-v1 run directory: {rdir}")
    _req(not (rdir / "failed.json").exists(), f"{rdir}: failed.json present")
    req_files = ("run.json",) + WEIGHT_FILES + OUTPUT_FILES
    for fn in req_files:
        p = rdir / fn
        _req(p.is_file() and p.stat().st_size > 0, f"{rdir}: missing or empty {fn}")

    info = _load_json_strict(rdir / "run.json")
    _req(isinstance(info, dict), f"{rdir}: run.json must be a JSON object")
    _req(
        info.get("schema_version") == SCHEMA_VERSION
        and info.get("status") == "completed"
        and info.get("smoke", False) is False
        and info.get("synthetic", False) is False
        and info.get("error") is None
        and info.get("variant") == variant
        and _is_int(info.get("seed")) and info["seed"] == seed,
        f"{rdir}: identity/status mismatch",
    )
    if "mode" in info:
        _req(info["mode"] == "labels", f"{rdir}: mode must be 'labels', got {info['mode']!r}")

    flags = VARIANT_FLAGS[variant]
    exp_flags = {"local": flags[0], "state": flags[1], "season": flags[2]}
    if "model_flags" in info:
        mf = info["model_flags"]
        _req(
            isinstance(mf, dict)
            and set(mf) == set(exp_flags)
            and all(isinstance(mf[k], bool) and mf[k] is exp_flags[k] for k in exp_flags),
            f"{rdir}: model_flags mismatch",
        )

    if "parameters" in info:
        params = info["parameters"]
        if _is_int(params):
            _req(params > 0 and (expected_params is None or params == expected_params), f"{rdir}: parameters mismatch")
        elif isinstance(params, dict):
            tot, tr = params.get("total"), params.get("trainable")
            _req(
                _is_int(tot) and _is_int(tr) and tot > 0 and tr == tot
                and ("frozen" not in params or (_is_int(params["frozen"]) and params["frozen"] == 0))
                and (expected_params is None or tot == expected_params),
                f"{rdir}: parameters dict mismatch",
            )
        else:
            raise ValueError(f"{rdir}: invalid parameters type")

    hp = info["hyperparams"] if "hyperparams" in info else info.get("config")
    _req(isinstance(hp, dict), f"{rdir}: missing hyperparams/config dict")
    ft_ep, ft_bs = int(cfg["ft_epochs"]), int(cfg["ft_batch_size"])
    got_ep = hp["ft_epochs"] if "ft_epochs" in hp else hp.get("epochs")
    got_lr = hp["ft_lr"] if "ft_lr" in hp else hp.get("lr")
    got_bs = hp["ft_batch_size"] if "ft_batch_size" in hp else hp.get("batch_size")
    got_os = hp["order_seed"] if "order_seed" in hp else info.get("order_seed")
    got_th = hp["threads"] if "threads" in hp else info.get("threads")
    got_det = hp["deterministic"] if "deterministic" in hp else info.get("deterministic")
    _req(
        _is_int(got_ep) and got_ep == ft_ep
        and _close(got_lr, 0.0005)
        and _close(hp.get("weight_decay"), 0.0001)
        and _close(hp.get("grad_clip"), 1.0)
        and _is_int(got_bs) and got_bs == ft_bs
        and _is_int(got_os) and got_os == seed + 1
        and _is_int(got_th) and got_th == 1
        and got_det is True,
        f"{rdir}: hyperparams mismatch",
    )

    _req("lambda_schedule" in hp or "lambda_schedule" in info, f"{rdir}: missing lambda_schedule")
    if "lambda_schedule" in hp:
        _check_zero_lambda(hp["lambda_schedule"], ft_ep, str(rdir))
    if "lambda_schedule" in info:
        _check_zero_lambda(info["lambda_schedule"], ft_ep, str(rdir))

    splits = hp["splits"] if "splits" in hp else info.get("splits")
    exp_sp = cfg["splits"]
    _req(
        isinstance(splits, dict)
        and set(splits) == {"soda_dev_train", "soda_dev_val", "soda_post_train", "godas_eval"}
        and all(
            isinstance(splits[k], list) and len(splits[k]) == 2
            and all(_is_int(x) for x in splits[k]) and splits[k] == list(exp_sp[k])
            for k in exp_sp
        )
        and splits["soda_dev_train"][1] + 3 <= splits["soda_dev_val"][0],
        f"{rdir}: splits or 3-year causal gap violation",
    )

    samples = info["samples"] if "samples" in info else hp.get("samples")
    if samples is not None:
        _req(isinstance(samples, dict), f"{rdir}: samples must be a dict")
        for k, v in samples.items():
            if isinstance(k, str) and k.endswith("_phys_months"):
                _req(v is None, f"{rdir}: samples.{k} must be None (no physics loss)")
        if "dev_issues" in samples:
            _req(_is_int(samples["dev_issues"]) and samples["dev_issues"] == int(cfg["dev_issues"]), f"{rdir}: samples.dev_issues mismatch")
        if "post_issues" in samples:
            _req(_is_int(samples["post_issues"]) and samples["post_issues"] == int(cfg["post_issues"]), f"{rdir}: samples.post_issues mismatch")

    upd = {k: int(v) for k, v in cfg["updates"].items()}
    dev_bpe, post_bpe = -(-int(cfg["dev_issues"]) // ft_bs), -(-int(cfg["post_issues"]) // ft_bs)
    if "early_steps" in hp:
        es = hp["early_steps"]
        _req(
            isinstance(es, dict) and set(es) == {"dev", "post"}
            and _is_int(es["dev"]) and es["dev"] == upd["dev_early"]
            and _is_int(es["post"]) and es["post"] == upd["post_early"],
            f"{rdir}: early_steps mismatch",
        )

    steps = info.get("steps")
    _req(isinstance(steps, dict) and set(steps) == {"dev", "post"}, f"{rdir}: missing or invalid steps")
    step_details = info.get("step_details")
    if step_details is not None:
        _req(isinstance(step_details, dict) and set(step_details) == {"dev", "post"}, f"{rdir}: bad step_details")
    for st, bpe, e_exp, f_exp in (
        ("dev", dev_bpe, upd["dev_early"], upd["dev_final"]),
        ("post", post_bpe, upd["post_early"], upd["post_final"]),
    ):
        _req(0 < e_exp < bpe and f_exp == ft_ep * bpe, f"{rdir}: invalid step/epoch invariant for {st}")
        sv = steps[st]
        if isinstance(sv, list):
            _req(len(sv) == 2 and _is_int(sv[0]) and _is_int(sv[1]) and (sv[0], sv[1]) == (e_exp, f_exp), f"{rdir}: steps.{st} mismatch")
        elif isinstance(sv, dict):
            _req(
                all(_is_int(sv.get(k)) for k in ("early_step", "early_epoch", "steps_per_epoch", "total_steps"))
                and (sv["early_step"], sv["early_epoch"], sv["steps_per_epoch"], sv["total_steps"]) == (e_exp, 1, bpe, f_exp),
                f"{rdir}: steps.{st} dict mismatch",
            )
        else:
            raise ValueError(f"{rdir}: steps.{st} must be list or dict")
        if step_details is not None:
            sd_st = step_details[st]
            _req(
                isinstance(sd_st, dict)
                and all(_is_int(sd_st.get(k)) for k in ("early_step", "early_epoch", "steps_per_epoch", "total_steps"))
                and (sd_st["early_step"], sd_st["early_epoch"], sd_st["steps_per_epoch"], sd_st["total_steps"]) == (e_exp, 1, bpe, f_exp),
                f"{rdir}: step_details.{st} mismatch",
            )

    if "output_keys" in info:
        ok_m = info["output_keys"]
        _req(
            isinstance(ok_m, dict)
            and set(ok_m) == set(OUTPUT_FILES)
            and all(
                isinstance(ok_m[fn], list) and len(ok_m[fn]) == len(MATCHED_NPZ_KEYS)
                and set(ok_m[fn]) == set(MATCHED_NPZ_KEYS)
                for fn in OUTPUT_FILES
            ),
            f"{rdir}: output_keys mismatch",
        )

    src = info.get("source")
    _req(
        isinstance(src, dict)
        and _is_hex64(src.get("run.json")) and src["run.json"] == expected_src_run_sha
        and _is_hex64(src.get("pre.pt")) and src["pre.pt"] == expected_pre_sha,
        f"{rdir}: source SHA256 mismatch",
    )

    actual_w = {fn: _file_sha256(rdir / fn) for fn in WEIGHT_FILES}
    actual_o = {fn: _file_sha256(rdir / fn) for fn in OUTPUT_FILES}
    shas = info.get("sha256")
    _req(isinstance(shas, dict), f"{rdir}: missing sha256 dict")
    if "source" in shas:
        ss = shas["source"]
        if isinstance(ss, dict):
            _req(
                _is_hex64(ss.get("pre.pt")) and ss["pre.pt"] == expected_pre_sha
                and ("run.json" not in ss or (_is_hex64(ss["run.json"]) and ss["run.json"] == expected_src_run_sha)),
                f"{rdir}: sha256.source mismatch",
            )
        elif isinstance(ss, str):
            _req(_is_hex64(ss) and ss == expected_pre_sha, f"{rdir}: sha256.source mismatch")
        else:
            raise ValueError(f"{rdir}: invalid sha256.source")

    csha = shas.get("code")
    _req(
        shas.get("weights") == actual_w
        and shas.get("outputs") == actual_o
        and isinstance(csha, dict) and len(csha) > 0
        and all(_is_clean_name(k) and _is_hex64(v) for k, v in csha.items()),
        f"{rdir}: sha256 weights/outputs/code mismatch",
    )

    _req(info.get("weights_saved_before_eval") is True, f"{rdir}: top-level weights_saved_before_eval must be True")
    proof = info["save_before_eval_proof"] if "save_before_eval_proof" in info else info.get("freeze_proof")
    _req(
        isinstance(proof, dict)
        and proof.get("weights_saved_before_eval") is True
        and proof.get("godas_opened") is True
        and proof.get("weights_unchanged_after_eval") is True,
        f"{rdir}: save_before_eval_proof flags invalid",
    )
    t_s = proof.get("weights_saved_at_monotonic")
    t_d = proof.get("dev_eval_started_at_monotonic")
    t_g = proof.get("godas_opened_at_monotonic")
    _req(
        _is_num(t_s) and _is_num(t_d) and _is_num(t_g)
        and float(t_s) <= float(t_d) <= float(t_g)
        and proof.get("pre_eval_weight_sha256") == actual_w
        and proof.get("post_eval_weight_sha256") == actual_w,
        f"{rdir}: save_before_eval_proof timestamps or hashes invalid",
    )

    curves = next((info[k] for k in ("epoch_losses", "train_curves", "losses") if k in info), None)
    _req(isinstance(curves, dict) and set(curves) == {"dev", "post"}, f"{rdir}: missing training curves")
    for st in ("dev", "post"):
        rows = curves[st]
        _req(isinstance(rows, list) and len(rows) == ft_ep, f"{rdir}: training curves.{st} length mismatch")
        for idx, row in enumerate(rows, start=1):
            _req(
                isinstance(row, dict)
                and _is_num(row.get("loss")) and float(row["loss"]) >= 0.0
                and _is_num(row.get("obs_mse")) and float(row["obs_mse"]) >= 0.0
                and abs(float(row["loss"]) - float(row["obs_mse"])) <= 1e-12
                and ("lambda" not in row or _close(row["lambda"], 0.0))
                and ("distill_mse" not in row or row["distill_mse"] is None)
                and ("epoch" not in row or (_is_int(row["epoch"]) and row["epoch"] == idx)),
                f"{rdir}: invalid zero-physics curve at {st}[{idx}]",
            )
    return info


# ---------------------------------------------- upstream source loaders ---
def _load_float32_npz(npz_path: Path, expected_keys: Sequence[str], exp_truth: Any, *, forbid_post: bool = False) -> Dict[str, Any]:
    import numpy as np

    with np.load(str(npz_path), allow_pickle=False) as z:
        if forbid_post:
            _req(not any(k.startswith("post") for k in z.files), f"{npz_path}: forbidden post* key in dev.npz")
        _req(set(z.files) == set(expected_keys), f"{npz_path}: key mismatch (have={sorted(z.files)}, want={sorted(expected_keys)})")
        arrays = {k: np.array(z[k], copy=True) for k in expected_keys}
    for k, arr in arrays.items():
        _req(arr.dtype == np.float32 and arr.shape == exp_truth.shape and bool(np.isfinite(arr).all()), f"{npz_path}[{k!r}]: bad dtype/shape/finiteness")
    _req(bool(np.array_equal(arrays["truth"], exp_truth)), f"{npz_path}: truth mismatch vs raw NetCDF")
    return arrays


def check_horizon_sources(
    horizon_root: Path, soda_truth: Any, godas_truth: Any,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Verify horizon-v1 manifests, hashes, proofs, and NPZs (never loads .pt with torch)."""
    check_dir_listing(horizon_root, VARIANTS, "horizon-v1")
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    params_by_var: Dict[str, int] = {}
    code_shas: List[Dict[str, str]] = []
    for variant in VARIANTS:
        flags = VARIANT_FLAGS[variant]
        exp_flags = {"local": flags[0], "state": flags[1], "season": flags[2]}
        exp_distill = variant if variant in DISTILL_VARIANTS else None
        for seed in SEEDS:
            rdir = Path(horizon_root) / variant / f"S{seed}"
            _req(not (rdir / "failed.json").exists(), f"{rdir}: failed.json present")
            for fn in ("run.json", "pre.pt", "dev.npz", "godas.npz"):
                p = rdir / fn
                _req(p.is_file() and p.stat().st_size > 0, f"{rdir}: missing or empty {fn}")
            info = _load_json_strict(rdir / "run.json")
            _req(isinstance(info, dict), f"{rdir}: run.json must be a dict")
            mf = info.get("model_flags")
            shas = info.get("sha256")
            proof = info.get("save_before_eval_proof")
            pre_sha = _file_sha256(rdir / "pre.pt")
            dev_sha = _file_sha256(rdir / "dev.npz")
            god_sha = _file_sha256(rdir / "godas.npz")
            run_sha = _file_sha256(rdir / "run.json")
            wsha = shas.get("weights") if isinstance(shas, dict) else None
            osha = shas.get("outputs") if isinstance(shas, dict) else None
            csha = shas.get("code") if isinstance(shas, dict) else None
            _req(
                info.get("schema_version") == "horizon_v1"
                and info.get("status") == "completed"
                and info.get("smoke") is False
                and info.get("variant") == variant
                and _is_int(info.get("seed")) and info["seed"] == seed
                and info.get("distill_mode") == exp_distill
                and isinstance(mf, dict) and set(mf) == set(exp_flags)
                and all(isinstance(mf[k], bool) and mf[k] is exp_flags[k] for k in exp_flags)
                and isinstance(wsha, dict) and wsha.get("pre.pt") == pre_sha
                and isinstance(osha, dict) and osha.get("dev.npz") == dev_sha and osha.get("godas.npz") == god_sha
                and isinstance(csha, dict) and len(csha) > 0
                and all(_is_clean_name(k) and _is_hex64(v) for k, v in csha.items())
                and isinstance(proof, dict)
                and proof.get("weights_saved_before_eval") is True
                and proof.get("godas_opened") is True
                and proof.get("weights_unchanged_after_eval") is True
                and isinstance(proof.get("pre_eval_weight_sha256"), dict)
                and proof["pre_eval_weight_sha256"].get("pre.pt") == pre_sha
                and isinstance(proof.get("post_eval_weight_sha256"), dict)
                and proof["post_eval_weight_sha256"].get("pre.pt") == pre_sha,
                f"{rdir}: horizon-v1 run.json/sha256/proof check failed",
            )
            code_shas.append(dict(csha))
            if "parameters" in info:
                p_cnt = info["parameters"]
                _req(_is_int(p_cnt) and p_cnt > 0, f"{rdir}: bad parameters")
                _req(params_by_var.setdefault(variant, p_cnt) == p_cnt, f"{rdir}: inconsistent horizon parameters")
            dev_arr = _load_float32_npz(rdir / "dev.npz", ("truth", "pre", "dev"), soda_truth, forbid_post=True)
            god_arr = _load_float32_npz(rdir / "godas.npz", ("truth", "pre", "post"), godas_truth)
            out[(variant, seed)] = {
                "pre_sha256": pre_sha,
                "run_json_sha256": run_sha,
                "dev_sha256": dev_sha,
                "godas_sha256": god_sha,
                "code_sha256": dict(csha),
                "dev": dev_arr,
                "godas": god_arr,
            }
    _req(all(c == code_shas[0] for c in code_shas), "horizon-v1: sha256.code differs across tasks")
    return out


def check_anchored_sources(
    anchored_root: Path,
    horizon_data: Mapping[Tuple[str, int], Mapping[str, Any]],
    soda_truth: Any,
    godas_truth: Any,
    *,
    spec: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify anchored-v1 manifests and NPZs (never loads .pt with torch)."""
    ra = _ra()
    check_dir_listing(anchored_root, ANCHORED_MODES, "anchored-v1")
    dev_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    godas_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    hashes_map: Dict[Tuple[str, int], Dict[str, str]] = {}
    code_shas: List[Dict[str, str]] = []
    for mode in ANCHORED_MODES:
        dev_keys = ra.expected_npz_keys(mode, "dev")
        god_keys = ra.expected_npz_keys(mode, "godas")
        for seed in SEEDS:
            rdir = Path(anchored_root) / mode / f"S{seed}"
            xro_src = horizon_data[("xro", seed)]
            info = ra.check_anchored_manifest(
                rdir, mode, seed, xro_src["pre_sha256"], xro_src["run_json_sha256"], spec=spec,
            )
            code_shas.append(dict(info["sha256"]["code"]))
            hashes_map[(mode, seed)] = {
                "run_json_sha256": _file_sha256(rdir / "run.json"),
                "dev_sha256": str(info["sha256"]["outputs"]["dev.npz"]),
                "godas_sha256": str(info["sha256"]["outputs"]["godas.npz"]),
            }
            dev_map[(mode, seed)] = _load_float32_npz(rdir / "dev.npz", dev_keys, soda_truth, forbid_post=True)
            godas_map[(mode, seed)] = _load_float32_npz(rdir / "godas.npz", god_keys, godas_truth)
    _req(all(c == code_shas[0] for c in code_shas), "anchored-v1: sha256.code differs across tasks")
    return {"dev": dev_map, "godas": godas_map, "hashes": hashes_map, "code_sha256": code_shas[0]}


def load_grid_baselines(grid_path: Path, godas_truth: Any) -> Dict[str, Any]:
    """Verify grid.npz baselines (drop lead 1) and truth alignment vs raw GODAS NetCDF."""
    import numpy as np

    gp = Path(grid_path)
    if not gp.is_file():
        raise FileNotFoundError(f"Missing grid.npz: {gp}")
    _req(gp.stat().st_size > 0, f"Empty grid.npz: {gp}")
    n_years = int(godas_truth.shape[-1])
    with np.load(str(gp), allow_pickle=False) as gz:
        _req({"truth", "post", "ham"}.issubset(gz.files), f"{gp}: missing truth/post/ham keys")
        raw = {}
        for k in ("truth", "post", "ham"):
            arr = gz[k]
            _req(bool(np.issubdtype(arr.dtype, np.floating)) and arr.shape == (23, N_SEASONS, n_years), f"{gp}[{k}]: bad dtype/shape")
            f64 = np.asarray(arr[1:], dtype=np.float64)
            _req(bool(np.isfinite(f64).all()), f"{gp}[{k}]: non-finite values")
            raw[k] = f64.copy()
    diff = float(np.max(np.abs(raw["truth"] - godas_truth.astype(np.float64))))
    _req(math.isfinite(diff) and diff <= TRUTH_GRID_TOL, f"{gp}: truth[1:] mismatch vs raw GODAS NetCDF ({diff:.3e} > {TRUTH_GRID_TOL:.1e})")
    return {"old": raw["post"], "ham": raw["ham"], "grid_truth_diff": diff, "grid_sha256": _file_sha256(gp)}


# -------------------------------------------- matched weight replay ---
def _tensor_finite(t: Any) -> bool:
    import torch

    if t.is_complex():
        return bool(torch.isfinite(t.real).all()) and bool(torch.isfinite(t.imag).all())
    return bool(torch.isfinite(t).all())


def _load_and_check_weight(wpath: Path, variant: str, expected_params: int, model_cls: Optional[Any]) -> Any:
    rh = _rh()
    model, n_params = rh.load_model_strict(wpath, variant, model_cls)
    _req(n_params == expected_params, f"{wpath}: parameter count {n_params} != {expected_params}")
    for name, tensor in model.state_dict().items():
        _req(_tensor_finite(tensor), f"{wpath}: non-finite tensor {name!r}")
    return model


def _verify_matched_npz(
    npz_path: Path, split: str, exp_truth: Any, replayed: Mapping[str, Any], atol: float,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    import numpy as np

    arrays = _load_float32_npz(npz_path, MATCHED_NPZ_KEYS, exp_truth, forbid_post=(split == "dev"))
    errs = {
        k: float(np.max(np.abs(arrays[k].astype(np.float64) - rep.astype(np.float64))))
        for k, rep in replayed.items()
    }
    for k, err in errs.items():
        _req(math.isfinite(err) and err <= atol, f"{npz_path}[{k!r}]: max_abs_err={err:.3e} > atol={atol:.3e}")
    return errs, arrays


# ------------------------------------------ independent metrics & boot ---
def compute_cell_metrics(pred: Any, truth: Any) -> Dict[str, Any]:
    """Per-cell metrics along the last axis (float64, ddof=0)."""
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    err = p - t
    rmse = np.sqrt(np.mean(err * err, axis=-1))
    mae = np.mean(np.abs(err), axis=-1)
    bias = np.mean(err, axis=-1)
    pd = p - np.mean(p, axis=-1, keepdims=True)
    td = t - np.mean(t, axis=-1, keepdims=True)
    pred_sd = np.sqrt(np.mean(pd * pd, axis=-1))
    obs_sd = np.sqrt(np.mean(td * td, axis=-1))
    _req(not bool(np.any(obs_sd <= TINY)), "Zero-variance truth in compute_cell_metrics")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pred_sd > TINY, np.mean(pd * td, axis=-1) / (pred_sd * obs_sd), np.nan)
    return {"r": r, "rmse": rmse, "mae": mae, "bias": bias, "sd_ratio": pred_sd / obs_sd}


def assemble_methods(
    horizon_data: Mapping[Tuple[str, int], Mapping[str, Any]],
    anchored_data: Mapping[str, Any],
    matched_data: Mapping[Tuple[str, int], Mapping[str, Any]],
    grid_data: Mapping[str, Any],
    soda_truth: Any,
    godas_truth: Any,
) -> Dict[str, Any]:
    """Assemble the exact 35 SODA and 37 GODAS methods (per-seed + 3-seed float64 ensembles)."""
    import numpy as np

    soda_seeds: Dict[str, Dict[int, Any]] = {}
    godas_seeds: Dict[str, Dict[int, Any]] = {}

    for v in VARIANTS:
        soda_seeds[f"{v}_pre"] = {s: horizon_data[(v, s)]["dev"]["pre"].astype(np.float64) for s in SEEDS}
        soda_seeds[f"{v}_early"] = {s: matched_data[(v, s)]["dev"]["early"].astype(np.float64) for s in SEEDS}
        soda_seeds[f"{v}_final"] = {s: matched_data[(v, s)]["dev"]["final"].astype(np.float64) for s in SEEDS}

        godas_seeds[f"{v}_pre"] = {s: horizon_data[(v, s)]["godas"]["pre"].astype(np.float64) for s in SEEDS}
        godas_seeds[f"{v}_early"] = {s: matched_data[(v, s)]["godas"]["early"].astype(np.float64) for s in SEEDS}
        godas_seeds[f"{v}_final"] = {s: matched_data[(v, s)]["godas"]["final"].astype(np.float64) for s in SEEDS}

    anc_dev = anchored_data["dev"]
    anc_god = anchored_data["godas"]
    for name, mode, dk, gk in (
        ("anc_full_early", "full", "dev_early", "post_early"),
        ("anc_full_final", "full", "dev_final", "post_final"),
        ("anc_readout_early", "readout", "dev_early", "post_early"),
        ("anc_readout_final", "readout", "dev_final", "post_final"),
        ("anc_adapter_early", "adapter", "dev_early", "post_early"),
        ("anc_adapter_final", "adapter", "dev_final", "post_final"),
        ("anc_full_mid", "full", "dev_mid", "post_mid"),
    ):
        soda_seeds[name] = {s: anc_dev[(mode, s)][dk].astype(np.float64) for s in SEEDS}
        godas_seeds[name] = {s: anc_god[(mode, s)][gk].astype(np.float64) for s in SEEDS}

    soda_seeds["anc_out_mid"] = {
        s: 0.5 * soda_seeds["xro_pre"][s] + 0.5 * soda_seeds["anc_full_final"][s] for s in SEEDS
    }
    godas_seeds["anc_out_mid"] = {
        s: 0.5 * godas_seeds["xro_pre"][s] + 0.5 * godas_seeds["anc_full_final"][s] for s in SEEDS
    }

    soda_ens = {m: np.mean([soda_seeds[m][s] for s in SEEDS], axis=0, dtype=np.float64) for m in SODA_METHODS}
    godas_ens = {m: np.mean([godas_seeds[m][s] for s in SEEDS], axis=0, dtype=np.float64) for m in MULTI_SEED_METHODS}
    godas_ens["old"] = np.asarray(grid_data["old"], dtype=np.float64).copy()
    godas_ens["ham"] = np.asarray(grid_data["ham"], dtype=np.float64).copy()

    return {
        "soda": {
            "truth": np.asarray(soda_truth, dtype=np.float64),
            "ens": soda_ens,
            "seeds": soda_seeds,
            "methods": SODA_METHODS,
            "n_years": int(soda_truth.shape[-1]),
        },
        "godas": {
            "truth": np.asarray(godas_truth, dtype=np.float64),
            "ens": godas_ens,
            "seeds": godas_seeds,
            "methods": GODAS_METHODS,
            "n_years": int(godas_truth.shape[-1]),
        },
    }


def _direct_boot_dataset(
    ens_map: Mapping[str, Any],
    truth: Any,
    methods: Sequence[str],
    draws: int,
    boot_seed: int,
    chunk: int,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Any], Dict[str, Any], int]:
    """Direct chunked-slicing 3-year circular block bootstrap on focal leads 13..23 (132 cells)."""
    import numpy as np

    t = np.asarray(truth[FOCAL_SLICE], dtype=np.float64).reshape(-1, truth.shape[-1])
    n_cells, n_years = int(t.shape[0]), int(t.shape[1])
    _req(n_cells == 132 and n_years >= BOOT_BLOCK and bool(np.isfinite(t).all()), f"Bad focal truth ({n_cells}, {n_years})")
    obs_sd_0 = np.std(t, axis=-1)
    _req(not bool(np.any(obs_sd_0 <= TINY)), "Zero-variance focal truth")

    p_map: Dict[str, Any] = {}
    sq_map: Dict[str, Any] = {}
    pt_rmse: Dict[str, float] = {}
    pt_r: Dict[str, float] = {}
    td0 = t - np.mean(t, axis=-1, keepdims=True)
    for m in methods:
        _req(m in ens_map, f"Missing method {m!r} in ensemble map")
        p = np.asarray(ens_map[m][FOCAL_SLICE], dtype=np.float64).reshape(n_cells, n_years)
        _req(bool(np.isfinite(p).all()), f"Non-finite ensemble prediction for {m!r}")
        sq = (p - t) ** 2
        pd0 = p - np.mean(p, axis=-1, keepdims=True)
        sd_p0 = np.sqrt(np.mean(pd0 * pd0, axis=-1))
        with np.errstate(invalid="ignore", divide="ignore"):
            r0 = np.where(sd_p0 > TINY, np.mean(pd0 * td0, axis=-1) / (sd_p0 * obs_sd_0), np.nan)
        p_map[m] = p
        sq_map[m] = sq
        pt_rmse[m] = float(np.sqrt(np.mean(sq, axis=-1)).mean())
        pt_r[m] = float(r0.mean())

    rng = np.random.RandomState([boot_seed, BOOT_BLOCK])
    n_blk = -(-n_years // BOOT_BLOCK)
    starts = rng.randint(0, n_years, size=(draws, n_blk))
    idx = (
        (starts[:, :, None] + np.arange(BOOT_BLOCK)[None, None, :]) % n_years
    ).reshape(draws, n_blk * BOOT_BLOCK)[:, :n_years].astype(np.intp)

    boot_rmse = {m: np.empty(draws, dtype=np.float64) for m in methods}
    boot_r = {m: np.empty(draws, dtype=np.float64) for m in methods}
    t_thr = TINY * TINY

    for a in range(0, draws, chunk):
        b = min(a + chunk, draws)
        idx_c = idx[a:b]
        t_s = t[:, idx_c]
        td = t_s - np.mean(t_s, axis=-1, keepdims=True)
        var_t = np.mean(td * td, axis=-1)
        _req(not bool(np.any(var_t <= t_thr)), "Zero-variance truth in bootstrap resample")
        sd_t = np.sqrt(var_t)
        del t_s

        for m in methods:
            boot_rmse[m][a:b] = np.sqrt(np.mean(sq_map[m][:, idx_c], axis=-1)).mean(axis=0)
            p_s = p_map[m][:, idx_c]
            pd = p_s - np.mean(p_s, axis=-1, keepdims=True)
            var_p = np.mean(pd * pd, axis=-1)
            cov_pt = np.mean(pd * td, axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rc = np.where(var_p > t_thr, cov_pt / (np.sqrt(var_p) * sd_t), np.nan)
            boot_r[m][a:b] = rc.mean(axis=0)

    return pt_rmse, pt_r, boot_rmse, boot_r, n_years


def compute_paired_stats(
    soda_ens: Mapping[str, Any],
    soda_truth: Any,
    godas_ens: Mapping[str, Any],
    godas_truth: Any,
    *,
    draws: int = DEFAULT_DRAWS,
    boot_seed: int = DEFAULT_BOOT_SEED,
    chunk: int = BOOT_CHUNK,
) -> Dict[str, Any]:
    """Independently compute all 112 paired focal-band (13-23m) stats and 5 family simultaneous CIs."""
    import numpy as np

    _req(
        _is_int(draws) and draws >= 1
        and _is_int(boot_seed) and 0 <= boot_seed < 2 ** 32
        and _is_int(chunk) and chunk >= 1,
        f"Invalid bootstrap params: draws={draws!r}, boot_seed={boot_seed!r}, chunk={chunk!r}",
    )
    s_pr, s_pcor, s_br, s_bcor, n_soda = _direct_boot_dataset(soda_ens, soda_truth, SODA_METHODS, draws, boot_seed, chunk)
    g_pr, g_pcor, g_br, g_bcor, n_godas = _direct_boot_dataset(godas_ens, godas_truth, GODAS_METHODS, draws, boot_seed, chunk)

    ds_pack = {
        "soda": (s_pr, s_pcor, s_br, s_bcor, n_soda),
        "godas": (g_pr, g_pcor, g_br, g_bcor, n_godas),
    }
    nan_f = float("nan")
    sim_hws: Dict[Tuple[str, str], float] = {}
    rows: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for ds, fam, pairs in PAIRED_GROUPS:
        pr, pcor, br, bcor, n_yr = ds_pack[ds]
        point_vec = np.array([pr[a] - pr[b] for a, b in pairs], dtype=np.float64)
        boot_mat = np.column_stack([br[a] - br[b] for a, b in pairs])
        sim_hw = float(np.percentile(np.max(np.abs(boot_mat - point_vec[None, :]), axis=1), 95.0))
        sim_hws[(ds, fam)] = sim_hw
        fam_size = len(pairs)
        for j, (a, b) in enumerate(pairs):
            d_rmse = float(point_vec[j])
            r_lo_m, r_hi_m = (float(x) for x in np.percentile(boot_mat[:, j], [2.5, 97.5]))
            d_r = float(pcor[a] - pcor[b])
            b_dr = bcor[a] - bcor[b]
            if math.isnan(d_r) or bool(np.isnan(b_dr).any()):
                r_lo, r_hi = nan_f, nan_f
            else:
                r_lo, r_hi = (float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
            rows[(ds, fam, a, b)] = {
                "dataset": ds,
                "family": fam,
                "a": a,
                "b": b,
                "cells": 132,
                "n_years": n_yr,
                "draws": draws,
                "block_years": BOOT_BLOCK,
                "sim_family_size": fam_size,
                "sim_half_width": sim_hw,
                "delta_rmse": d_rmse,
                "rmse_low": r_lo_m,
                "rmse_high": r_hi_m,
                "sim_low": d_rmse - sim_hw,
                "sim_high": d_rmse + sim_hw,
                "delta_r": d_r,
                "r_low": r_lo,
                "r_high": r_hi,
            }

    return {
        "draws": draws,
        "block_years": BOOT_BLOCK,
        "boot_seed": boot_seed,
        "n_soda_years": n_soda,
        "n_godas_years": n_godas,
        "sim_half_widths": sim_hws,
        "rows": rows,
    }


# -------------------------------------------- scores directory verification ---
def _read_csv_checked(path: Path, required_cols: Sequence[str]) -> Tuple[Tuple[str, ...], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = tuple(reader.fieldnames or ())
        _req(len(fnames) == len(set(fnames)), f"{path.name}: duplicate column header")
        _req(set(required_cols).issubset(set(fnames)), f"{path.name}: missing required columns {sorted(set(required_cols) - set(fnames))}")
        rows: List[Dict[str, str]] = []
        for idx, row in enumerate(reader):
            _req(None not in row and all(isinstance(v, str) for v in row.values()), f"{path.name}: malformed row {idx}")
            rows.append(row)
    return fnames, rows


def _parse_int_cell(raw: str, ctx: str) -> int:
    _req(isinstance(raw, str) and raw != "" and raw.strip() == raw, f"{ctx}: blank or padded int")
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{ctx}: invalid int {raw!r}") from exc
    _req(str(val) == raw, f"{ctx}: non-canonical int {raw!r}")
    return val


def _check_float_cell(raw: str, expected: float, tol: float, allow_nan: bool, ctx: str) -> float:
    _req(isinstance(raw, str) and raw.strip() == raw, f"{ctx}: padded float")
    is_blank_or_nan = (raw == "" or raw.lower() == "nan")
    if math.isnan(expected):
        _req(allow_nan and is_blank_or_nan, f"{ctx}: expected blank/NaN, got {raw!r}")
        return 0.0
    _req(not is_blank_or_nan, f"{ctx}: unexpected blank/NaN (expected {expected!r})")
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{ctx}: invalid float {raw!r}") from exc
    _req(math.isfinite(val), f"{ctx}: non-finite float {raw!r}")
    diff = abs(val - expected)
    _req(diff <= tol, f"{ctx}: diff {diff:.3e} > tol {tol:.1e} (got={val!r}, exp={expected!r})")
    return diff


def _verify_parity_leaf(
    leaf: Any, tol: float, ctx: str, expected: Optional[Mapping[str, float]] = None,
) -> None:
    _req(isinstance(leaf, dict) and leaf.get("within_tol") is True, f"{ctx}: missing or invalid within_tol")
    for k in ("max_abs_diff", "mean_abs_diff", "rmse_diff"):
        _req(k in leaf and _is_num(leaf[k]) and float(leaf[k]) >= 0.0, f"{ctx}: invalid {k}")
    _req(float(leaf["max_abs_diff"]) <= tol, f"{ctx}: max_abs_diff exceeds tol")
    if expected is not None:
        for k in ("max_abs_diff", "mean_abs_diff", "rmse_diff"):
            diff = abs(float(leaf[k]) - float(expected[k]))
            _req(diff <= DELTA_TOL, f"{ctx}.{k}: diff {diff:.3e} > {DELTA_TOL:.1e}")


def verify_scores_dir(
    scores_dir: Path,
    datasets: Mapping[str, Any],
    paired_stats: Mapping[str, Any],
    *,
    draws: int = DEFAULT_DRAWS,
    boot_seed: int = DEFAULT_BOOT_SEED,
    atol: float = DEFAULT_ATOL,
    expected_audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Strictly verify all 5 contracted files in runs/matched-scores-v1."""
    _req(_is_num(atol) and float(atol) > 0.0, f"Invalid atol={atol!r}")
    atol_f = float(atol)
    sdir = Path(scores_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Missing scores directory: {sdir}")
    entries = list(sdir.iterdir())
    have_files = {p.name for p in entries}
    _req(have_files == EXPECTED_SCORE_FILES, f"{sdir}: file set mismatch (missing={sorted(EXPECTED_SCORE_FILES - have_files)}, extra={sorted(have_files - EXPECTED_SCORE_FILES)})")
    for fn in EXPECTED_SCORE_FILES:
        p = sdir / fn
        _req(p.is_file() and p.stat().st_size > 0, f"{sdir}: {fn} is not a non-empty file")

    exp_counts = {"bands.csv": 5616, "leads.csv": 1584, "member_bands.csv": 1260, "paired.csv": 112}
    n_soda = int(datasets["soda"]["n_years"])
    n_godas = int(datasets["godas"]["n_years"])

    # 1. audit.json (strict full matched_score_v1 contract)
    audit = _load_json_strict(sdir / "audit.json")
    _req(isinstance(audit, dict), "audit.json must be a JSON object")
    _req(audit.get("script_version") == "matched_score_v1", f"audit.json: missing or bad script_version {audit.get('script_version')!r}")
    _req(audit.get("schema_version") == SCHEMA_VERSION, f"audit.json: missing or bad schema_version {audit.get('schema_version')!r}")
    _req(_is_hex64(audit.get("script_sha256")), "audit.json: missing or invalid script_sha256")

    # 1a. csv_files (dict entries ONLY with sha256, rows, bytes)
    _req("csv_files" in audit and isinstance(audit["csv_files"], dict), "audit.json: missing or invalid csv_files")
    cfiles = audit["csv_files"]
    _req(set(cfiles) == set(exp_counts), f"audit.json: csv_files keys mismatch ({sorted(cfiles)})")
    for fn, exp_n in exp_counts.items():
        entry = cfiles[fn]
        fpath = sdir / fn
        actual_sha = _file_sha256(fpath)
        actual_bytes = int(fpath.stat().st_size)
        _req(isinstance(entry, dict), f"audit.json: csv_files[{fn!r}] must be a dict")
        _req("sha256" in entry and _is_hex64(entry["sha256"]) and entry["sha256"] == actual_sha, f"audit.json: sha256 missing or mismatch for {fn}")
        _req("rows" in entry and _is_int(entry["rows"]) and entry["rows"] == exp_n, f"audit.json: rows missing or mismatch for {fn}")
        _req("bytes" in entry and _is_int(entry["bytes"]) and entry["bytes"] == actual_bytes, f"audit.json: bytes missing or mismatch for {fn}")

    # 1b. bootstrap (all required fields + required families)
    _req("bootstrap" in audit and isinstance(audit["bootstrap"], dict), "audit.json: missing or invalid bootstrap")
    bt = audit["bootstrap"]
    _req("draws" in bt and _is_int(bt["draws"]) and bt["draws"] == draws, f"audit.json: bootstrap.draws missing or mismatch ({bt.get('draws')!r} != {draws})")
    _req("block_years" in bt and _is_int(bt["block_years"]) and bt["block_years"] == BOOT_BLOCK, "audit.json: bootstrap.block_years missing or mismatch")
    _req("seed" in bt and _is_int(bt["seed"]) and bt["seed"] == boot_seed, f"audit.json: bootstrap.seed missing or mismatch ({bt.get('seed')!r} != {boot_seed})")
    _req(bt.get("band") == FOCAL_BAND, f"audit.json: bootstrap.band must be {FOCAL_BAND!r}, got {bt.get('band')!r}")
    _req(bt.get("season") == "ALL", f"audit.json: bootstrap.season must be 'ALL', got {bt.get('season')!r}")
    _req(bt.get("synchronized_per_dataset") is True, "audit.json: bootstrap.synchronized_per_dataset must be True")
    _req("families" in bt and isinstance(bt["families"], dict), "audit.json: missing or invalid bootstrap.families")
    fams = bt["families"]
    exp_fams: Dict[str, Dict[str, int]] = {"soda": {}, "godas": {}}
    for ds_name, fam_name, pairs in PAIRED_GROUPS:
        exp_fams[ds_name][fam_name] = len(pairs)
    _req(set(fams) == {"soda", "godas"}, "audit.json: bootstrap.families dataset mismatch")
    for ds_name, fam_sizes in exp_fams.items():
        ds_fams = fams[ds_name]
        _req(isinstance(ds_fams, dict) and set(ds_fams) == set(fam_sizes), f"audit.json: bootstrap.families.{ds_name} mismatch")
        for fam_name, exp_sz in fam_sizes.items():
            fe = ds_fams[fam_name]
            _req(isinstance(fe, dict), f"audit.json: bootstrap.families.{ds_name}.{fam_name} must be a dict")
            _req("size" in fe and _is_int(fe["size"]) and fe["size"] == exp_sz, f"audit.json: bootstrap.families.{ds_name}.{fam_name}.size mismatch")
            _req("sim_half_width" in fe and _is_num(fe["sim_half_width"]), f"audit.json: bootstrap.families.{ds_name}.{fam_name}.sim_half_width invalid")
            hw_diff = abs(float(fe["sim_half_width"]) - float(paired_stats["sim_half_widths"][(ds_name, fam_name)]))
            _req(hw_diff <= CI_TOL, f"audit.json: bootstrap.families.{ds_name}.{fam_name}.sim_half_width diff {hw_diff:.3e} > {CI_TOL:.1e}")

    # 1c. Years & target-start-year ranges
    syr, gyr = audit.get("soda_year_range"), audit.get("godas_year_range")
    _req(
        _is_int(audit.get("n_soda_years")) and audit["n_soda_years"] == n_soda
        and isinstance(syr, list) and len(syr) == 2 and all(_is_int(x) for x in syr)
        and syr == [SODA_FIRST_YEAR, SODA_FIRST_YEAR + n_soda - 1]
        and _is_int(audit.get("n_godas_years")) and audit["n_godas_years"] == n_godas
        and isinstance(gyr, list) and len(gyr) == 2 and all(_is_int(x) for x in gyr)
        and gyr == [GODAS_FIRST_YEAR, GODAS_FIRST_YEAR + n_godas - 1],
        "audit.json: year counts or year ranges mismatch",
    )

    # 1d. Run counts, method counts & candidate lists
    exp_int_fields = (
        ("n_variants", len(VARIANTS)),
        ("n_seeds", len(SEEDS)),
        ("n_matched_runs", len(VARIANTS) * len(SEEDS)),
        ("n_horizon_runs", len(VARIANTS) * len(SEEDS)),
        ("n_anchored_runs", len(ANCHORED_MODES) * len(SEEDS)),
        ("n_soda_methods", len(SODA_METHODS)),
        ("n_godas_methods", len(GODAS_METHODS)),
    )
    for k, exp_v in exp_int_fields:
        _req(_is_int(audit.get(k)) and audit[k] == exp_v, f"audit.json: {k} mismatch ({audit.get(k)!r} != {exp_v})")
    a_vars, a_seeds, a_stages, a_anc = (audit.get(k) for k in ("variants", "seeds", "stages", "anchored_methods"))
    _req(
        isinstance(a_vars, list) and len(a_vars) == len(VARIANTS) and all(isinstance(x, str) for x in a_vars) and set(a_vars) == set(VARIANTS)
        and isinstance(a_seeds, list) and len(a_seeds) == len(SEEDS) and all(_is_int(x) for x in a_seeds) and a_seeds == list(SEEDS)
        and isinstance(a_stages, list) and a_stages == list(STAGES)
        and isinstance(a_anc, list) and len(a_anc) == len(ANCHORED_EXTRA_METHODS) and all(isinstance(x, str) for x in a_anc) and set(a_anc) == set(ANCHORED_EXTRA_METHODS),
        "audit.json: variants/seeds/stages/anchored_methods mismatch",
    )

    # 1e. Fingerprints & hashes
    _req(_is_hex64(audit.get("grid_sha256")), "audit.json: missing or invalid grid_sha256")
    ifps = audit.get("input_fingerprints")
    _req(
        isinstance(ifps, dict) and set(ifps) == {"matched", "horizon", "anchored"}
        and all(_is_hex64(ifps[k]) for k in ("matched", "horizon", "anchored")),
        "audit.json: missing or invalid input_fingerprints",
    )
    csha_all = audit.get("code_sha256")
    _req(
        isinstance(csha_all, dict) and set(csha_all) == {"matched", "horizon", "anchored"}
        and all(
            isinstance(csha_all[k], dict) and len(csha_all[k]) > 0
            and all(_is_clean_name(fn) and _is_hex64(dig) for fn, dig in csha_all[k].items())
            for k in ("matched", "horizon", "anchored")
        ),
        "audit.json: missing or invalid code_sha256",
    )
    if expected_audit is not None:
        if "grid_sha256" in expected_audit:
            _req(audit["grid_sha256"] == expected_audit["grid_sha256"], "audit.json: grid_sha256 mismatch vs disk")
        if "input_fingerprints" in expected_audit:
            _req(ifps == expected_audit["input_fingerprints"], "audit.json: input_fingerprints mismatch vs disk")
        if "code_sha256" in expected_audit:
            for k in ("matched", "horizon", "anchored"):
                if expected_audit["code_sha256"].get(k) is not None:
                    _req(csha_all[k] == expected_audit["code_sha256"][k], f"audit.json: code_sha256.{k} mismatch")

    # 1f. xro_vs_labels_parity (REQUIRED nested dict, never bool)
    xp = audit.get("xro_vs_labels_parity")
    _req(
        isinstance(xp, dict)
        and _is_num(xp.get("tol")) and 0.0 < float(xp["tol"]) <= atol_f
        and xp.get("all_within_tol") is True,
        "audit.json: missing or invalid xro_vs_labels_parity",
    )
    xp_tol = float(xp["tol"])
    exp_xp = expected_audit.get("xro_vs_labels_parity") if expected_audit is not None else None
    parity_labels = {"S42", "S43", "S44", "ensemble"}
    for ds_name in ("soda", "godas"):
        ds_xp = xp.get(ds_name)
        _req(isinstance(ds_xp, dict) and set(ds_xp) == {"early", "final"}, f"audit.json: xro_vs_labels_parity.{ds_name} invalid")
        for st in ("early", "final"):
            br_xp = ds_xp[st]
            _req(isinstance(br_xp, dict) and set(br_xp) == parity_labels, f"audit.json: xro_vs_labels_parity.{ds_name}.{st} invalid")
            for lbl in ("S42", "S43", "S44", "ensemble"):
                exp_leaf = exp_xp[ds_name][st][lbl] if isinstance(exp_xp, Mapping) else None
                _verify_parity_leaf(br_xp[lbl], xp_tol, f"audit.json: xro_vs_labels_parity.{ds_name}.{st}.{lbl}", exp_leaf)

    # 1g. anchored_full_parity (REQUIRED nested dict)
    afp = audit.get("anchored_full_parity")
    _req(
        isinstance(afp, dict)
        and _is_num(afp.get("tol")) and 0.0 < float(afp["tol"]) <= atol_f
        and afp.get("all_within_tol") is True,
        "audit.json: missing or invalid anchored_full_parity",
    )
    afp_tol = float(afp["tol"])
    exp_afp = expected_audit.get("anchored_full_parity") if expected_audit is not None else None
    for ds_name in ("soda", "godas"):
        br_afp = afp.get(ds_name)
        _req(isinstance(br_afp, dict) and set(br_afp) == parity_labels, f"audit.json: anchored_full_parity.{ds_name} invalid")
        for lbl in ("S42", "S43", "S44", "ensemble"):
            exp_leaf = exp_afp[ds_name][lbl] if isinstance(exp_afp, Mapping) else None
            _verify_parity_leaf(br_afp[lbl], afp_tol, f"audit.json: anchored_full_parity.{ds_name}.{lbl}", exp_leaf)

    # Independent ensemble & per-seed cell metrics
    ens_met: Dict[str, Dict[str, Dict[str, Any]]] = {}
    seed_met: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for ds in ("soda", "godas"):
        d = datasets[ds]
        ens_met[ds] = {m: compute_cell_metrics(d["ens"][m], d["truth"]) for m in d["methods"]}
        seed_met[ds] = {
            m: {s: compute_cell_metrics(d["seeds"][m][s], d["truth"]) for s in SEEDS}
            for m in MULTI_SEED_METHODS
        }

    max_metric_diff = 0.0
    max_delta_diff = 0.0
    max_ci_diff = 0.0

    # 2. paired.csv (112 rows)
    p_cols, p_rows = _read_csv_checked(sdir / "paired.csv", PAIRED_REQUIRED_COLS)
    _req(len(p_rows) == 112, f"paired.csv: expected 112 rows, got {len(p_rows)}")
    exp_paired = paired_stats["rows"]
    seen_p = set()
    for r in p_rows:
        key = (r["dataset"], r["family"], r["a"], r["b"])
        _req(key not in seen_p and key in exp_paired, f"paired.csv: duplicate or unexpected key {key!r}")
        seen_p.add(key)
        exp = exp_paired[key]
        ctx = f"paired.csv[{key}]"
        _req(_parse_int_cell(r["cells"], f"{ctx}.cells") == int(exp["cells"]), f"{ctx}: cells mismatch")
        _req(_parse_int_cell(r["n_years"], f"{ctx}.n_years") == int(exp["n_years"]), f"{ctx}: n_years mismatch")
        _req(_parse_int_cell(r["draws"], f"{ctx}.draws") == draws, f"{ctx}: draws mismatch")
        _req(_parse_int_cell(r["block_years"], f"{ctx}.block_years") == BOOT_BLOCK, f"{ctx}: block_years mismatch")
        if "band" in p_cols:
            _req(r["band"] == FOCAL_BAND, f"{ctx}: band mismatch")
        if "season" in p_cols:
            _req(r["season"] == "ALL", f"{ctx}: season mismatch")
        if "sim_family_size" in p_cols:
            _req(_parse_int_cell(r["sim_family_size"], f"{ctx}.sim_family_size") == int(exp["sim_family_size"]), f"{ctx}: sim_family_size mismatch")
        if "sim_half_width" in p_cols:
            max_ci_diff = max(max_ci_diff, _check_float_cell(r["sim_half_width"], float(exp["sim_half_width"]), CI_TOL, False, f"{ctx}.sim_half_width"))
        max_delta_diff = max(max_delta_diff, _check_float_cell(r["delta_rmse"], float(exp["delta_rmse"]), DELTA_TOL, False, f"{ctx}.delta_rmse"))
        for col in ("rmse_low", "rmse_high", "sim_low", "sim_high"):
            max_ci_diff = max(max_ci_diff, _check_float_cell(r[col], float(exp[col]), CI_TOL, False, f"{ctx}.{col}"))
        max_delta_diff = max(max_delta_diff, _check_float_cell(r["delta_r"], float(exp["delta_r"]), DELTA_TOL, True, f"{ctx}.delta_r"))
        for col in ("r_low", "r_high"):
            max_ci_diff = max(max_ci_diff, _check_float_cell(r[col], float(exp[col]), CI_TOL, True, f"{ctx}.{col}"))
    _req(seen_p == set(exp_paired.keys()), "paired.csv: key set incomplete")

    band_map = dict(BANDS)
    season_idx = {name: i for i, name in enumerate(SEASONS_3)}

    # 3. bands.csv (5,616 rows)
    _, b_rows = _read_csv_checked(sdir / "bands.csv", BANDS_REQUIRED_COLS)
    _req(len(b_rows) == 5616, f"bands.csv: expected 5616 rows, got {len(b_rows)}")
    exp_b_keys = {
        (ds, bn, season, m)
        for ds in ("soda", "godas")
        for bn, _ in BANDS
        for season in SEASON_LABELS
        for m in datasets[ds]["methods"]
    }
    seen_b = set()
    for r in b_rows:
        key = (r["dataset"], r["band"], r["season"], r["method"])
        _req(key not in seen_b and key in exp_b_keys, f"bands.csv: duplicate or unexpected key {key!r}")
        seen_b.add(key)
        ds, bn, season, m = key
        sl = band_map[bn]
        s_sl = slice(None) if season == "ALL" else season_idx[season]
        exp_cells = (sl.stop - sl.start) * (N_SEASONS if season == "ALL" else 1)
        ctx = f"bands.csv[{key}]"
        _req(_parse_int_cell(r["cells"], f"{ctx}.cells") == exp_cells, f"{ctx}: cells mismatch")
        _req(_parse_int_cell(r["n_years"], f"{ctx}.n_years") == int(datasets[ds]["n_years"]), f"{ctx}: n_years mismatch")
        met = ens_met[ds][m]
        for col in METRIC_COLS:
            exp_v = float(met[col][sl, s_sl].mean())
            max_metric_diff = max(max_metric_diff, _check_float_cell(r[col], exp_v, DELTA_TOL, col == "r", f"{ctx}.{col}"))
    _req(seen_b == exp_b_keys, "bands.csv: key set incomplete")

    # 4. leads.csv (1,584 rows)
    l_cols, l_rows = _read_csv_checked(sdir / "leads.csv", LEADS_REQUIRED_COLS)
    _req(len(l_rows) == 1584, f"leads.csv: expected 1584 rows, got {len(l_rows)}")
    exp_l_keys = {
        (ds, ld, m)
        for ds in ("soda", "godas")
        for ld in LEADS
        for m in datasets[ds]["methods"]
    }
    seen_l = set()
    for r in l_rows:
        ds, m = r["dataset"], r["method"]
        ld = _parse_int_cell(r["lead"], f"leads.csv[{ds},{m}].lead")
        key = (ds, ld, m)
        _req(key not in seen_l and key in exp_l_keys, f"leads.csv: duplicate or unexpected key {key!r}")
        seen_l.add(key)
        ctx = f"leads.csv[{key}]"
        if "season" in l_cols:
            _req(r["season"] == "ALL", f"{ctx}: season must be 'ALL'")
        _req(_parse_int_cell(r["cells"], f"{ctx}.cells") == N_SEASONS, f"{ctx}: cells mismatch")
        _req(_parse_int_cell(r["n_years"], f"{ctx}.n_years") == int(datasets[ds]["n_years"]), f"{ctx}: n_years mismatch")
        li = ld - 2
        met = ens_met[ds][m]
        for col in METRIC_COLS:
            exp_v = float(met[col][li, :].mean())
            max_metric_diff = max(max_metric_diff, _check_float_cell(r[col], exp_v, DELTA_TOL, col == "r", f"{ctx}.{col}"))
    _req(seen_l == exp_l_keys, "leads.csv: key set incomplete")

    # 5. member_bands.csv (1,260 rows)
    mb_cols, mb_rows = _read_csv_checked(sdir / "member_bands.csv", MEMBER_BANDS_REQUIRED_COLS)
    _req(len(mb_rows) == 1260, f"member_bands.csv: expected 1260 rows, got {len(mb_rows)}")
    exp_mb_keys = {
        (ds, bn, m, s)
        for ds in ("soda", "godas")
        for bn, _ in BANDS
        for m in MULTI_SEED_METHODS
        for s in SEEDS
    }
    seen_mb = set()
    for r in mb_rows:
        ds, bn, m = r["dataset"], r["band"], r["method"]
        sd = _parse_int_cell(r["seed"], f"member_bands.csv[{ds},{bn},{m}].seed")
        key = (ds, bn, m, sd)
        _req(key not in seen_mb and key in exp_mb_keys, f"member_bands.csv: duplicate or unexpected key {key!r}")
        seen_mb.add(key)
        sl = band_map[bn]
        exp_cells = (sl.stop - sl.start) * N_SEASONS
        ctx = f"member_bands.csv[{key}]"
        if "season" in mb_cols:
            _req(r["season"] == "ALL", f"{ctx}: season must be 'ALL'")
        _req(_parse_int_cell(r["cells"], f"{ctx}.cells") == exp_cells, f"{ctx}: cells mismatch")
        _req(_parse_int_cell(r["n_years"], f"{ctx}.n_years") == int(datasets[ds]["n_years"]), f"{ctx}: n_years mismatch")
        met = seed_met[ds][m][sd]
        for col in METRIC_COLS:
            exp_v = float(met[col][sl, :].mean())
            max_metric_diff = max(max_metric_diff, _check_float_cell(r[col], exp_v, DELTA_TOL, col == "r", f"{ctx}.{col}"))
    _req(seen_mb == exp_mb_keys, "member_bands.csv: key set incomplete")

    return {
        "status": "PASS",
        "files_verified": sorted(EXPECTED_SCORE_FILES),
        "rows_verified": dict(exp_counts),
        "max_metric_diff": max_metric_diff,
        "max_delta_diff": max_delta_diff,
        "max_ci_diff": max_ci_diff,
    }


# -------------------------------------------- main audit orchestrator ---
def audit_matched_steps(
    runs_root: Path,
    horizon_root: Path,
    anchored_root: Path,
    grid_path: Path,
    data_dir: Path,
    *,
    scores_dir: Optional[Path] = None,
    skip_scores: bool = False,
    atol: float = DEFAULT_ATOL,
    draws: int = DEFAULT_DRAWS,
    boot_seed: int = DEFAULT_BOOT_SEED,
    spec: Optional[Mapping[str, Any]] = None,
    model_cls: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run full read-only independent replay and statistical audit for matched-v1."""
    import numpy as np

    _req(_is_num(atol) and float(atol) >= 0.0, f"Invalid atol={atol!r}")
    atol_f = float(atol)
    cfg = FORMAL_SPEC if spec is None else spec
    rh = _rh()

    # 1. Raw NetCDF loading (SODA + GODAS only; never CMIP5) & exact issue plans
    soda_f, soda_y, soda_s = rh.load_source_nc(Path(data_dir), "SODA", cfg["sources"]["SODA"])
    godas_f, godas_y, godas_s = rh.load_source_nc(Path(data_dir), "GODAS", cfg["sources"]["GODAS"])
    dv0, dv1 = (int(x) for x in cfg["splits"]["soda_dev_val"])
    gd0, gd1 = (int(x) for x in cfg["splits"]["godas_eval"])
    dev_plan = rh.build_issue_plan(int(soda_f.shape[0]), dv0, dv1)
    godas_plan = rh.build_issue_plan(int(godas_f.shape[0]), gd0, gd1)
    _req(
        len(dev_plan["origins"]) == int(cfg["dev_val_issues"])
        and len(dev_plan["entries"]) == int(cfg["dev_val_valid_targets"])
        and len(godas_plan["origins"]) == int(cfg["godas_issues"])
        and len(godas_plan["entries"]) == int(cfg["godas_valid_targets"]),
        "Issue plan counts do not match specification",
    )
    soda_truth = np.ascontiguousarray(
        np.broadcast_to(soda_y[dv0:dv1].T[None, :, :], (N_LEADS, N_SEASONS, dv1 - dv0)), dtype=np.float32,
    )
    godas_truth = np.ascontiguousarray(
        np.broadcast_to(godas_y[gd0:gd1].T[None, :, :], (N_LEADS, N_SEASONS, gd1 - gd0)), dtype=np.float32,
    )

    # 2. Upstream source integrity (NO upstream PyTorch weight loading/replay)
    horizon_data = check_horizon_sources(Path(horizon_root), soda_truth, godas_truth)
    anchored_data = check_anchored_sources(Path(anchored_root), horizon_data, soda_truth, godas_truth, spec=cfg)
    grid_data = load_grid_baselines(Path(grid_path), godas_truth)

    # 3. Matched-v1 directory, manifests, and 27 x 4 = 108 weight replays
    check_dir_listing(Path(runs_root), VARIANTS, "matched-v1")
    rh._configure_cpu_torch()
    cls = rh._import_horizon_net() if model_cls is None else model_cls
    exp_params: Dict[str, int] = {}
    matched_data: Dict[Tuple[str, int], Dict[str, Any]] = {}
    matched_code_shas: List[Dict[str, str]] = []
    max_replay_err = 0.0
    weights_replayed = 0

    for variant in VARIANTS:
        if variant not in exp_params:
            exp_params[variant] = rh._count_params(cls(*VARIANT_FLAGS[variant]))
        exp_p = exp_params[variant]
        for seed in SEEDS:
            rdir = Path(runs_root) / variant / f"S{seed}"
            h_src = horizon_data[(variant, seed)]
            info = check_matched_manifest(
                rdir, variant, seed, h_src["pre_sha256"], h_src["run_json_sha256"],
                expected_params=exp_p, spec=cfg,
            )
            matched_code_shas.append(dict(info["sha256"]["code"]))

            m_dev_early = _load_and_check_weight(rdir / "dev_early.pt", variant, exp_p, cls)
            m_dev_final = _load_and_check_weight(rdir / "dev_final.pt", variant, exp_p, cls)
            dev_rep = {
                "early": rh.replay_model_on_plan(m_dev_early, soda_f, soda_s, dev_plan),
                "final": rh.replay_model_on_plan(m_dev_final, soda_f, soda_s, dev_plan),
            }
            del m_dev_early, m_dev_final
            dev_errs, dev_arr = _verify_matched_npz(rdir / "dev.npz", "dev", soda_truth, dev_rep, atol_f)

            m_post_early = _load_and_check_weight(rdir / "post_early.pt", variant, exp_p, cls)
            m_post_final = _load_and_check_weight(rdir / "post_final.pt", variant, exp_p, cls)
            god_rep = {
                "early": rh.replay_model_on_plan(m_post_early, godas_f, godas_s, godas_plan),
                "final": rh.replay_model_on_plan(m_post_final, godas_f, godas_s, godas_plan),
            }
            del m_post_early, m_post_final
            god_errs, god_arr = _verify_matched_npz(rdir / "godas.npz", "godas", godas_truth, god_rep, atol_f)

            weights_replayed += 4
            max_replay_err = max(max_replay_err, max(dev_errs.values()), max(god_errs.values()))
            matched_data[(variant, seed)] = {
                "run_json_sha256": _file_sha256(rdir / "run.json"),
                "dev_sha256": str(info["sha256"]["outputs"]["dev.npz"]),
                "godas_sha256": str(info["sha256"]["outputs"]["godas.npz"]),
                "dev": dev_arr,
                "godas": god_arr,
            }

    _req(all(c == matched_code_shas[0] for c in matched_code_shas), "matched-v1: sha256.code differs across tasks")

    # 4. Mandatory cross-run consistency checks (per-seed, <= atol)
    xro_vs_labels_max = 0.0
    for seed in SEEDS:
        m_d, m_g = matched_data[("xro", seed)]["dev"], matched_data[("xro", seed)]["godas"]
        a_d, a_g = anchored_data["dev"][("labels", seed)], anchored_data["godas"][("labels", seed)]
        for tag, arr_a, arr_b in (
            (f"xro/S{seed} soda early vs anchored/labels", m_d["early"], a_d["dev_early"]),
            (f"xro/S{seed} soda final vs anchored/labels", m_d["final"], a_d["dev_final"]),
            (f"xro/S{seed} godas early vs anchored/labels", m_g["early"], a_g["post_early"]),
            (f"xro/S{seed} godas final vs anchored/labels", m_g["final"], a_g["post_final"]),
        ):
            diff = float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64))))
            _req(math.isfinite(diff) and diff <= atol_f, f"Cross-run parity failed ({tag}): {diff:.3e} > {atol_f:.3e}")
            xro_vs_labels_max = max(xro_vs_labels_max, diff)

    nophys_vs_horizon_max = 0.0
    for variant in NO_PHYS_VARIANTS:
        for seed in SEEDS:
            m_d, m_g = matched_data[(variant, seed)]["dev"], matched_data[(variant, seed)]["godas"]
            h_d, h_g = horizon_data[(variant, seed)]["dev"], horizon_data[(variant, seed)]["godas"]
            for tag, arr_a, arr_b in (
                (f"{variant}/S{seed} soda final vs horizon dev", m_d["final"], h_d["dev"]),
                (f"{variant}/S{seed} godas final vs horizon post", m_g["final"], h_g["post"]),
            ):
                diff = float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64))))
                _req(math.isfinite(diff) and diff <= atol_f, f"Cross-run parity failed ({tag}): {diff:.3e} > {atol_f:.3e}")
                nophys_vs_horizon_max = max(nophys_vs_horizon_max, diff)

    # 5. Independent method assembly & 112-row paired bootstrap
    datasets = assemble_methods(horizon_data, anchored_data, matched_data, grid_data, soda_truth, godas_truth)
    paired_stats = compute_paired_stats(
        datasets["soda"]["ens"], soda_truth,
        datasets["godas"]["ens"], godas_truth,
        draws=draws, boot_seed=boot_seed,
    )

    scores_report: Dict[str, Any] = {"status": "SKIPPED"}
    if not skip_scores:
        _req(scores_dir is not None, "scores_dir is required unless --skip-scores is set")
        expected_audit = {
            "grid_sha256": grid_data["grid_sha256"],
            "input_fingerprints": {
                "matched": _compute_fingerprint([
                    (v, f"S{s}", m["run_json_sha256"], m["dev_sha256"], m["godas_sha256"])
                    for (v, s), m in matched_data.items()
                ]),
                "horizon": _compute_fingerprint([
                    (v, f"S{s}", h["run_json_sha256"], h["dev_sha256"], h["godas_sha256"])
                    for (v, s), h in horizon_data.items()
                ]),
                "anchored": _compute_fingerprint([
                    (mode, f"S{s}", ah["run_json_sha256"], ah["dev_sha256"], ah["godas_sha256"])
                    for (mode, s), ah in anchored_data["hashes"].items()
                ]),
            },
            "code_sha256": {
                "matched": matched_code_shas[0],
                "horizon": horizon_data[(VARIANTS[0], SEEDS[0])]["code_sha256"],
                "anchored": anchored_data["code_sha256"],
            },
            "xro_vs_labels_parity": {
                "soda": {
                    "early": _compute_parity_block(
                        {s: matched_data[("xro", s)]["dev"]["early"] for s in SEEDS},
                        {s: anchored_data["dev"][("labels", s)]["dev_early"] for s in SEEDS},
                    ),
                    "final": _compute_parity_block(
                        {s: matched_data[("xro", s)]["dev"]["final"] for s in SEEDS},
                        {s: anchored_data["dev"][("labels", s)]["dev_final"] for s in SEEDS},
                    ),
                },
                "godas": {
                    "early": _compute_parity_block(
                        {s: matched_data[("xro", s)]["godas"]["early"] for s in SEEDS},
                        {s: anchored_data["godas"][("labels", s)]["post_early"] for s in SEEDS},
                    ),
                    "final": _compute_parity_block(
                        {s: matched_data[("xro", s)]["godas"]["final"] for s in SEEDS},
                        {s: anchored_data["godas"][("labels", s)]["post_final"] for s in SEEDS},
                    ),
                },
            },
            "anchored_full_parity": {
                "soda": _compute_parity_block(
                    {s: anchored_data["dev"][("full", s)]["dev_final"] for s in SEEDS},
                    {s: horizon_data[("xro", s)]["dev"]["dev"] for s in SEEDS},
                ),
                "godas": _compute_parity_block(
                    {s: anchored_data["godas"][("full", s)]["post_final"] for s in SEEDS},
                    {s: horizon_data[("xro", s)]["godas"]["post"] for s in SEEDS},
                ),
            },
        }
        scores_report = verify_scores_dir(
            Path(scores_dir), datasets, paired_stats,
            draws=draws, boot_seed=boot_seed, atol=atol_f, expected_audit=expected_audit,
        )

    return {
        "schema_version": "matched_audit_v1",
        "status": "PASS",
        "atol": atol_f,
        "totals": {
            "horizon_sources_verified": len(horizon_data),
            "anchored_sources_verified": len(ANCHORED_MODES) * len(SEEDS),
            "matched_tasks_verified": len(matched_data),
            "weights_replayed": weights_replayed,
            "paired_rows_computed": len(paired_stats["rows"]),
        },
        "max_errors": {
            "replay": max_replay_err,
            "grid_truth_diff": grid_data["grid_truth_diff"],
            "xro_vs_anchored_labels": xro_vs_labels_max,
            "nophys_vs_horizon": nophys_vs_horizon_max,
        },
        "scores_check": scores_report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent read-only replay and statistical audit for matched-steps runs.")
    for flag, kw in (
        ("--runs-root", {"type": Path, "default": Path("runs/matched-v1")}),
        ("--horizon", {"type": Path, "default": Path("runs/horizon-v1")}),
        ("--anchored", {"type": Path, "default": Path("runs/anchored-v1")}),
        ("--grid", {"type": Path, "default": Path("runs/lead-scores-v1/grid.npz")}),
        ("--data", {"type": Path, "default": Path("data")}),
        ("--scores", {"type": Path, "default": Path("runs/matched-scores-v1")}),
        ("--atol", {"type": float, "default": DEFAULT_ATOL}),
        ("--draws", {"type": int, "default": DEFAULT_DRAWS}),
        ("--boot-seed", {"type": int, "default": DEFAULT_BOOT_SEED}),
        ("--skip-scores", {"action": "store_true", "default": False}),
    ):
        p.add_argument(flag, **kw)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        report = audit_matched_steps(
            args.runs_root, args.horizon, args.anchored, args.grid, args.data,
            scores_dir=args.scores, skip_scores=args.skip_scores,
            atol=args.atol, draws=args.draws, boot_seed=args.boot_seed,
        )
        tot = report["totals"]
        err = report["max_errors"]
        print(
            f"PASS: verified {tot['matched_tasks_verified']} matched tasks "
            f"({tot['weights_replayed']} weights, max_replay_err={err['replay']:.3e}, "
            f"xro_parity={err['xro_vs_anchored_labels']:.3e}, "
            f"nophys_parity={err['nophys_vs_horizon']:.3e}, "
            f"scores={report['scores_check']['status']})"
        )
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
