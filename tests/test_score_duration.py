"""Unit tests for scripts/score_duration.py (purely synthetic inputs, Python 3.9)."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import lead_controls as lc  # noqa: E402
from scripts import score_anchored as sa  # noqa: E402
from scripts import score_duration as sd  # noqa: E402
from scripts import size_control as sc  # noqa: E402
from scripts import train_grid as tg  # noqa: E402

_DUMMY_PT_BYTES = b"synthetic-weight-payload"
_DUMMY_PT_SHA = hashlib.sha256(_DUMMY_PT_BYTES).hexdigest()
_ORIG_CODE_KEYS = ("factorial.py", "train_djf.py", "train_grid.py", "climate_indices.py")


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError:
        raise unittest.SkipTest("numpy not available")
    return np


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _make_duration_run_json(
    lead: int,
    month: int,
    seed: int,
    tid: int,
    w_sha: Dict[str, str],
    o_sha: Dict[str, str],
    code_sha: Dict[str, str],
    plain_mse: List[float],
    drop_mse: List[float],
) -> Dict[str, Any]:
    pred_keys = sd.pred_keys_for_lead(lead)
    is_new = lead in sd.NEW_LEADS
    tmse: Dict[str, List[float]] = {
        "plain_pre": list(plain_mse),
        "drop_pre": list(drop_mse),
        "plain08_ft": [0.32 - 0.01 * i for i in range(10)],
        "drop08_ft": [0.30 - 0.01 * i for i in range(10)],
    }
    if is_new:
        tmse["drop24_ft"] = [0.27 - 0.01 * i for i in range(10)]
    return {
        "schema_version": sd.SCHEMA_VERSION,
        "status": "completed",
        "smoke": False,
        "synthetic": False,
        "error": None,
        "task_id": tid,
        "lead": lead,
        "month": month,
        "season": sd.SEASONS[month - 1],
        "seed": seed,
        "parameters": sd.EXPECTED_PARAMETERS,
        "months": 3,
        "n_eval": sd.N_YEARS,
        "n_train": dict(sd.EXPECTED_N_TRAIN),
        "pre_epochs": {"plain": 8, "drop": 24 if is_new else 8},
        "ft_epochs": 10,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "threads": 1,
        "train_mse": tmse,
        "weights_saved_before_eval": True,
        "weights": {k: f"{k}.pt" for k in pred_keys},
        "weight_sha256": dict(w_sha),
        "output_sha256": dict(o_sha),
        "code_sha256": dict(code_sha),
    }


def _make_original_run_json(
    lead: int, month: int, seed: int, tid: int, code_sha: Dict[str, str], pre_mse: List[float],
) -> Dict[str, Any]:
    spec = tg.window_spec(lead, month)
    return {
        "schema_version": "grid_v1",
        "status": "completed",
        "smoke": False,
        "synthetic": False,
        "error": None,
        "spatial": "fno",
        "temporal": "transformer",
        "lead": lead,
        "month": month,
        "seed": seed,
        "task_id": tid,
        "target_months": list(spec["target_months"]),
        "input_slice": list(spec["input_slice"]),
        "label_kind": "3mv",
        "train_label_source": "archive_3mv",
        "godas_label_file": "GODAS.label.12mn_3mv.1982_2017.nc",
        "cross_year": False,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "dropped_rows": {"CMIP5": 0, "SODA": 0, "rule": "none"},
        "train_mse": {"pre": list(pre_mse), "post": [0.31 - 0.01 * i for i in range(10)], "scratch": [0.45 - 0.01 * i for i in range(10)]},
        "parameters": sd.EXPECTED_PARAMETERS,
        "weights": {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"},
        "weights_saved_before_eval": True,
        "code_sha256": dict(code_sha),
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "pre_epochs": 24,
        "ft_epochs": 10,
        "n_eval": sd.N_YEARS,
        "months": 3,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
    }


def _make_controls_run_json(
    lead: int, month: int, seed: int, tid: int, code_sha: Dict[str, str], pre_mse: List[float],
) -> Dict[str, Any]:
    spec = tg.window_spec(lead, month)
    return {
        "schema_version": lc.SCHEMA_VERSION,
        "status": "completed",
        "variant": "drop_tf",
        "smoke": False,
        "synthetic": False,
        "error": None,
        "lead": lead,
        "month": month,
        "seed": seed,
        "task_id": tid,
        "parameters": sd.EXPECTED_PARAMETERS,
        "label_kind": "3mv",
        "train_label_source": "archive_3mv",
        "godas_label_file": tg.SOURCES["GODAS"]["label"],
        "input_files": {s: tg.SOURCES[s]["input"] for s in ("CMIP5", "SODA", "GODAS")},
        "label_files": {s: tg.SOURCES[s]["label"] for s in ("CMIP5", "SODA", "GODAS")},
        "weights": dict(lc.WEIGHT_FILENAMES),
        "weights_saved_before_eval": True,
        "predictions_file": "predictions.csv",
        "months": 3,
        "n_eval": sd.N_YEARS,
        "pre_epochs": 24,
        "ft_epochs": 10,
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "target_months": list(spec["target_months"]),
        "input_slice": list(spec["input_slice"]),
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "train_mse": {"pre": list(pre_mse), "post": [0.26 - 0.01 * i for i in range(10)]},
        "final_train_mse": {"pre": float(pre_mse[-1]), "post": float(0.26 - 0.01 * 9)},
        "pretrain_curves": {},
        "code_sha256": dict(code_sha),
    }


def _make_size_run_json(
    task: tg.GridTask, w_sha: Dict[str, str], o_sha: Dict[str, str], code_sha: Dict[str, str],
) -> Dict[str, Any]:
    return {
        "schema_version": sc.SCHEMA_VERSION,
        "status": "completed",
        "smoke": False,
        "variant": sc.VARIANT,
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "n_eval": sd.N_YEARS,
        "months": 3,
        "pre_epochs": sc.PRE_EPOCHS,
        "pre_ckpt_epoch": sc.PRE_CKPT_EPOCH,
        "ft_epochs": sc.FT_EPOCHS,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "weights_saved_before_eval": True,
        "weights": dict(sc.WEIGHT_FILENAMES),
        "weight_sha256": dict(w_sha),
        "output_sha256": dict(o_sha),
        "code_sha256": dict(code_sha),
    }


def _make_horizon_xro_run_json(seed: int, pre_pt_sha: str) -> Dict[str, Any]:
    return {
        "schema_version": "horizon_v1",
        "status": "completed",
        "smoke": False,
        "error": None,
        "variant": "xro",
        "seed": seed,
        "sha256": {"weights": {"pre.pt": pre_pt_sha}},
    }


def _make_anchored_labels_run_json(
    seed: int,
    w_sha: Dict[str, str],
    o_sha: Dict[str, str],
    code_sha: Dict[str, str],
    source_sha: Dict[str, str],
) -> Dict[str, Any]:
    zeros = [0.0] * sa.FT_EPOCHS
    return {
        "schema_version": sa.SCHEMA_VERSION,
        "status": "completed",
        "mode": "labels",
        "seed": seed,
        "source_xro": {
            "variant": "xro",
            "seed": seed,
            "run_json_sha256": source_sha["run.json"],
            "pre_pt_sha256": source_sha["pre.pt"],
        },
        "parameters": {"total": 12000, "trainable": 12000, "frozen": 0},
        "steps": {
            "dev": {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460},
            "post": {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620},
        },
        "samples": {"soda_dev_phys_months": None, "soda_post_phys_months": None},
        "hyperparams": {
            "ft_epochs": sa.FT_EPOCHS,
            "ft_lr": sa.FT_LR,
            "weight_decay": sa.WEIGHT_DECAY,
            "grad_clip": sa.GRAD_CLIP,
            "ft_batch_size": sa.FT_BATCH_SIZE,
            "early_steps": {"dev": 40, "post": 50},
            "order_seed": seed + 1,
            "adapter_init_seed": None,
            "lambda_schedule": {"dev": list(zeros), "post": list(zeros)},
            "splits": {k: list(v) for k, v in sa.EXP_SPLITS.items()},
            "threads": 1,
            "deterministic": True,
        },
        "sha256": {
            "code": dict(code_sha),
            "source": dict(source_sha),
            "weights": dict(w_sha),
            "outputs": dict(o_sha),
        },
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 10.0,
            "dev_eval_started_at_monotonic": 11.0,
            "godas_opened": True,
            "godas_opened_at_monotonic": 12.0,
            "pre_eval_weight_sha256": dict(w_sha),
            "post_eval_weight_sha256": dict(w_sha),
            "weights_unchanged_after_eval": True,
        },
    }


def _write_csv_fast(path: Path, header: Tuple[str, ...], cols: List[Any]) -> None:
    lines = [",".join(header)]
    for i, yr in enumerate(sd.YEARS):
        vals = [str(yr)] + [repr(float(c[i])) for c in cols]
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_synthetic_campaign(
    root: Path,
    cancel_drop08_ft_seeds: bool = False,
    constant_drop08_ft: bool = False,
    sparse_cell_drop08_ft: bool = False,
    grid_post_drift: float = 0.0,
    grid_pre_drift: float = 0.0,
    size_pre_drift: float = 0.0,
    size_ft_drift: float = 0.0,
    plain_mse_drift: float = 0.0,
    drop_mse_drift: float = 0.0,
) -> Dict[str, Any]:
    """Build a complete synthetic 396-task campaign across all 6 input sources."""
    np = _require_numpy()
    rng = np.random.RandomState(20261225)

    dur_root = root / "duration_v1"
    orig_root = root / "lead_v1"
    ctrl_root = root / "controls_v1"
    size_root = root / "size_v1"
    anc_root = root / "anchored_v1"
    grid_path = root / "grid.npz"

    for d in (dur_root, orig_root, ctrl_root / "drop_tf", size_root, anc_root / "labels"):
        d.mkdir(parents=True, exist_ok=True)
    # Allowed extras under duration-v1 and unrelated siblings under external roots.
    (dur_root / "smoke").mkdir()
    (dur_root / "logs").mkdir()
    (orig_root / "L07-M12-S42").mkdir()
    (ctrl_root / "drop_tf" / "L07-M12-S42").mkdir()
    (ctrl_root / "fno_tf").mkdir()
    (size_root / "L15-M04-S45").mkdir()
    (anc_root / "full" / "S42").mkdir(parents=True)

    # Generate 23-lead truth and distinct lead-specific ham/xro_early signals to catch off-by-one indexing.
    grid_truth_23 = rng.normal(0.0, 1.0, size=(23, 12, sd.N_YEARS)).astype(np.float64)
    truth_11 = grid_truth_23[12:23].copy()  # leads 13..23

    # Distinct per-lead ham bias so grid["ham"][12:23] vs [11:22] differs unmistakably.
    lead_offsets_23 = np.linspace(-0.8, 0.8, 23)[:, None, None]
    grid_ham_23 = grid_truth_23 + lead_offsets_23 + rng.normal(0.0, 0.42, size=(23, 12, sd.N_YEARS))

    # Build seed arrays for all 9 multi-seed (method, stage) pairs.
    # Choose clear noise hierarchy so contrast signs are well-defined:
    # drop08_ft (0.28) < plain08_ft (0.40) < drop24_ft (0.50) < plain24_ft (0.68).
    noise_sigma = {
        ("drop08", "pre"): 0.46,
        ("drop08", "ft"): 0.28,
        ("plain08", "pre"): 0.56,
        ("plain08", "ft"): 0.40,
        ("drop24", "pre"): 0.62,
        ("drop24", "ft"): 0.50,
        ("plain24", "pre"): 0.82,
        ("plain24", "ft"): 0.68,
    }
    seed_arrs: Dict[Tuple[str, str], Any] = {}
    for spec, sig in noise_sigma.items():
        seed_arrs[spec] = (
            truth_11[None, ...] + rng.normal(0.0, sig, size=(3, 11, 12, sd.N_YEARS))
        ).astype(np.float64)

    if cancel_drop08_ft_seeds:
        e1 = rng.normal(0.0, 0.65, size=(11, 12, sd.N_YEARS))
        e2 = rng.normal(0.0, 0.65, size=(11, 12, sd.N_YEARS))
        seed_arrs[("drop08", "ft")][0] = truth_11 + e1
        seed_arrs[("drop08", "ft")][1] = truth_11 + e2
        seed_arrs[("drop08", "ft")][2] = truth_11 - (e1 + e2)
    elif constant_drop08_ft:
        seed_arrs[("drop08", "ft")][:] = 0.25
    elif sparse_cell_drop08_ft:
        # Non-constant overall (finite point r) but only year 33 is non-zero -> ~33% of bootstrap draws have zero variance.
        vec = np.zeros(sd.N_YEARS, dtype=np.float64)
        vec[-1] = 1.0
        seed_arrs[("drop08", "ft")][:, 0, 0, :] = vec

    # grid.npz: pre and post match 3-seed mean of plain24 on [12:23] (+ optional injected drift).
    grid_pre_23 = grid_truth_23 + rng.normal(0.0, 0.80, size=(23, 12, sd.N_YEARS))
    grid_post_23 = grid_truth_23 + rng.normal(0.0, 0.65, size=(23, 12, sd.N_YEARS))
    grid_pre_23[12:23] = seed_arrs[("plain24", "pre")].mean(axis=0) + grid_pre_drift
    grid_post_23[12:23] = seed_arrs[("plain24", "ft")].mean(axis=0) + grid_post_drift
    np.savez(
        str(grid_path),
        truth=grid_truth_23,
        pre=grid_pre_23,
        post=grid_post_23,
        ham=grid_ham_23,
    )

    dur_code = {k: hashlib.sha256(f"dur-{k}".encode("utf-8")).hexdigest() for k in sd.REQUIRED_DURATION_CODE_FILES}
    orig_code = {k: hashlib.sha256(f"orig-{k}".encode("utf-8")).hexdigest() for k in _ORIG_CODE_KEYS}
    ctrl_code = {k: hashlib.sha256(f"ctrl-{k}".encode("utf-8")).hexdigest() for k in lc.CODE_FILES}
    size_code = {k: hashlib.sha256(f"size-{k}".encode("utf-8")).hexdigest() for k in sc.CODE_FILES}
    anc_code = {"train_anchored.py": hashlib.sha256(b"anc-train").hexdigest()}

    years_i32 = np.arange(sd.FIRST_YEAR, sd.FIRST_YEAR + sd.N_YEARS, dtype=np.int32)
    l_pos = {L: i for i, L in enumerate(sd.LEADS)}
    m_pos = {M: i for i, M in enumerate(sd.MONTHS)}
    s_pos = {S: i for i, S in enumerate(sd.SEEDS)}

    # Pre-generate base MSE curves per task.
    plain_mse_24_map: Dict[Tuple[int, int, int], List[float]] = {}
    drop_mse_24_map: Dict[Tuple[int, int, int], List[float]] = {}
    for L, M, S, _, _ in sd.expected_duration_tasks():
        base_p = [float(0.60 - 0.015 * e + 1e-4 * (L + M + S)) for e in range(24)]
        base_d = [float(0.58 - 0.014 * e + 1e-4 * (L + M + S)) for e in range(24)]
        plain_mse_24_map[(L, M, S)] = base_p
        drop_mse_24_map[(L, M, S)] = base_d

    # 1. Write duration-v1 (396 tasks)
    for L, M, S, tid, name in sd.expected_duration_tasks():
        li, mi, si = l_pos[L], m_pos[M], s_pos[S]
        rdir = dur_root / name
        rdir.mkdir()
        pkeys = sd.pred_keys_for_lead(L)
        w_sha: Dict[str, str] = {}
        for k in pkeys:
            (rdir / f"{k}.pt").write_bytes(_DUMMY_PT_BYTES)
            w_sha[k] = _DUMMY_PT_SHA

        npz_payload: Dict[str, Any] = {
            "years": years_i32,
            "truth": truth_11[li, mi],
            "plain08_pre": seed_arrs[("plain08", "pre")][si, li, mi],
            "plain08_ft": seed_arrs[("plain08", "ft")][si, li, mi],
            "drop08_pre": seed_arrs[("drop08", "pre")][si, li, mi],
            "drop08_ft": seed_arrs[("drop08", "ft")][si, li, mi],
        }
        if L in sd.NEW_LEADS:
            npz_payload["drop24_pre"] = seed_arrs[("drop24", "pre")][si, li, mi]
            npz_payload["drop24_ft"] = seed_arrs[("drop24", "ft")][si, li, mi]
        pred_p = rdir / "predictions.npz"
        np.savez(str(pred_p), **npz_payload)
        o_sha = {"predictions.npz": _sha256_file(pred_p)}

        p_mse8 = list(plain_mse_24_map[(L, M, S)][:8])
        if plain_mse_drift != 0.0 and (L, M, S) == (14, 5, 43):
            p_mse8[5] += plain_mse_drift  # epoch 6 (1-based)
        d_mse = list(drop_mse_24_map[(L, M, S)] if L in sd.NEW_LEADS else drop_mse_24_map[(L, M, S)][:8])
        if drop_mse_drift != 0.0 and (L, M, S) == (18, 7, 44):
            d_mse[3] += drop_mse_drift  # epoch 4 (1-based)

        rj = _make_duration_run_json(L, M, S, tid, w_sha, o_sha, dur_code, p_mse8, d_mse)
        (rdir / "run.json").write_text(json.dumps(rj, sort_keys=True) + "\n", encoding="utf-8")

    # 2. Write lead-v1 (396 tasks -> plain24)
    for L, M, S, tid, name in sd.expected_duration_tasks():
        li, mi, si = l_pos[L], m_pos[M], s_pos[S]
        rdir = orig_root / name
        rdir.mkdir()
        scratch = truth_11[li, mi] + 0.1
        _write_csv_fast(
            rdir / "predictions.csv",
            ("year", "truth", "pre", "post", "scratch"),
            [truth_11[li, mi], seed_arrs[("plain24", "pre")][si, li, mi], seed_arrs[("plain24", "ft")][si, li, mi], scratch],
        )
        rj = _make_original_run_json(L, M, S, tid, orig_code, plain_mse_24_map[(L, M, S)])
        (rdir / "run.json").write_text(json.dumps(rj, sort_keys=True) + "\n", encoding="utf-8")

    # 3. Write controls-v1/drop_tf (144 tasks in MATCH_LEADS -> drop24)
    for L in sd.MATCH_LEADS:
        for M in sd.MONTHS:
            for S in sd.SEEDS:
                tid = tg.encode_task(L, M, S)
                name = tg.run_dir_name(tg.decode_task(tid))
                li, mi, si = l_pos[L], m_pos[M], s_pos[S]
                rdir = ctrl_root / "drop_tf" / name
                rdir.mkdir()
                _write_csv_fast(
                    rdir / "predictions.csv",
                    ("year", "truth", "pre", "post"),
                    [truth_11[li, mi], seed_arrs[("drop24", "pre")][si, li, mi], seed_arrs[("drop24", "ft")][si, li, mi]],
                )
                rj = _make_controls_run_json(L, M, S, tid, ctrl_code, drop_mse_24_map[(L, M, S)])
                (rdir / "run.json").write_text(json.dumps(rj, sort_keys=True) + "\n", encoding="utf-8")

    # 4. Write size-v1 (12 tasks: SIZE_CELLS x SEEDS)
    for L, M in sd.SIZE_CELLS:
        for S in sd.SEEDS:
            task = sc.decode_task(sc.encode_task(L, M, S))
            name = tg.run_dir_name(task)
            li, mi, si = l_pos[L], m_pos[M], s_pos[S]
            rdir = size_root / name
            rdir.mkdir()
            w_sha = {}
            for st_name, fname in sc.WEIGHT_FILENAMES.items():
                (rdir / fname).write_bytes(_DUMMY_PT_BYTES)
                w_sha[st_name] = _DUMMY_PT_SHA
            s_pre08 = seed_arrs[("plain08", "pre")][si, li, mi].copy()
            s_ft08 = seed_arrs[("plain08", "ft")][si, li, mi].copy()
            if size_pre_drift != 0.0 and (L, M, S) == (15, 4, 42):
                s_pre08[0] += size_pre_drift
            if size_ft_drift != 0.0 and (L, M, S) == (21, 12, 44):
                s_ft08[5] += size_ft_drift
            pred_p = rdir / "predictions.npz"
            np.savez(
                str(pred_p),
                years=years_i32,
                truth=truth_11[li, mi],
                pre08=s_pre08,
                pre24=seed_arrs[("plain24", "pre")][si, li, mi],
                ft08=s_ft08,
                ft24=seed_arrs[("plain24", "ft")][si, li, mi],
            )
            o_sha = {"predictions.npz": _sha256_file(pred_p)}
            rj = _make_size_run_json(task, w_sha, o_sha, size_code)
            (rdir / "run.json").write_text(json.dumps(rj, sort_keys=True) + "\n", encoding="utf-8")

    # 5. Write upstream horizon-v1/xro/S42..S44 + anchored-v1/labels/S42..S44 -> xro_early (post_early[11:22])
    hor_root = anc_root.parent / "horizon-v1"
    (hor_root / "xro").mkdir(parents=True, exist_ok=True)
    godas_truth_22 = grid_truth_23[1:].astype(np.float32)  # L=2..23 -> L=13..23 is [11:22]
    lead_offsets_22 = np.linspace(-0.6, 0.6, 22)[:, None, None]
    xro_seeds_11 = np.empty((3, 11, 12, sd.N_YEARS), dtype=np.float64)
    for si, S in enumerate(sd.SEEDS):
        xdir = hor_root / "xro" / f"S{S}"
        xdir.mkdir()
        (xdir / "pre.pt").write_bytes(_DUMMY_PT_BYTES)
        hrj_p = xdir / "run.json"
        hrj_p.write_text(json.dumps(_make_horizon_xro_run_json(S, _DUMMY_PT_SHA), sort_keys=True) + "\n", encoding="utf-8")
        src_sha = {"run.json": _sha256_file(hrj_p), "pre.pt": _DUMMY_PT_SHA}

        rdir = anc_root / "labels" / f"S{S}"
        rdir.mkdir()
        w_sha = {}
        for wfn in sa.REQ_WEIGHTS:
            (rdir / wfn).write_bytes(_DUMMY_PT_BYTES)
            w_sha[wfn] = _DUMMY_PT_SHA
        dev_e = (godas_truth_22 + rng.normal(0.0, 0.45, size=(22, 12, sd.N_YEARS))).astype(np.float32)
        dev_f = (godas_truth_22 + rng.normal(0.0, 0.48, size=(22, 12, sd.N_YEARS))).astype(np.float32)
        post_e = (godas_truth_22 + lead_offsets_22 + rng.normal(0.0, 0.36, size=(22, 12, sd.N_YEARS))).astype(np.float32)
        post_f = (godas_truth_22 + rng.normal(0.0, 0.44, size=(22, 12, sd.N_YEARS))).astype(np.float32)
        xro_seeds_11[si] = post_e[11:22].astype(np.float64)
        god_p = rdir / "godas.npz"
        np.savez(
            str(god_p),
            truth=godas_truth_22,
            dev_early=dev_e,
            dev_final=dev_f,
            post_early=post_e,
            post_final=post_f,
        )
        o_sha = {"godas.npz": _sha256_file(god_p)}
        rj = _make_anchored_labels_run_json(S, w_sha, o_sha, anc_code, src_sha)
        (rdir / "run.json").write_text(json.dumps(rj, sort_keys=True) + "\n", encoding="utf-8")

    seed_arrs[("xro_early", "ref")] = xro_seeds_11
    return {
        "runs_root": dur_root,
        "original_root": orig_root,
        "controls_root": ctrl_root,
        "size_root": size_root,
        "grid_path": grid_path,
        "anchored_root": anc_root,
        "horizon_root": hor_root,
        "truth_11": truth_11,
        "ham_11": grid_ham_23[12:23].copy(),
        "seed_arrs": seed_arrs,
    }


class TestStdlibOnlySurface(unittest.TestCase):
    """Tests that run strictly with stdlib (no NumPy required)."""

    def test_cli_defaults_constants_scopes_and_contrasts(self) -> None:
        args = sd.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/duration-v1"))
        self.assertEqual(args.original, Path("runs/lead-v1"))
        self.assertEqual(args.controls, Path("runs/controls-v1"))
        self.assertEqual(args.size, Path("runs/size-v1"))
        self.assertEqual(args.grid, Path("runs/lead-scores-v1/grid.npz"))
        self.assertEqual(args.anchored, Path("runs/anchored-v1"))
        self.assertIsNone(args.horizon)
        self.assertEqual(args.out, Path("runs/duration-scores-v1"))
        self.assertEqual(args.draws, 10000)
        self.assertEqual(args.seed, 20261225)
        self.assertEqual(args.chunk, 500)
        self.assertFalse(args.allow_parity_drift)

        self.assertEqual(sd.LEADS, tuple(range(13, 24)))
        self.assertEqual(sd.MONTHS, tuple(range(1, 13)))
        self.assertEqual(sd.SEEDS, (42, 43, 44))
        self.assertEqual(sd.MATCH_LEADS, (15, 18, 21, 23))
        self.assertEqual(sd.NEW_LEADS, (13, 14, 16, 17, 19, 20, 22))
        self.assertEqual(sd.SIZE_CELLS, ((15, 4), (15, 12), (21, 4), (21, 12)))
        self.assertEqual(sd.N_TASKS, 396)
        tasks = sd.expected_duration_tasks()
        self.assertEqual(len(tasks), 396)
        self.assertEqual(tasks[0], (13, 1, 42, 432, "L13-M01-S42"))
        self.assertEqual(tasks[-1], (23, 12, 44, 827, "L23-M12-S44"))

        self.assertEqual(len(sd.METHOD_SPECS), 10)
        self.assertEqual(len(sd.SEED_METHOD_SPECS), 9)
        self.assertNotIn(("ham", "ref"), sd.SEED_METHOD_SPECS)

        scopes = sd.scope_defs()
        self.assertEqual(len(scopes), 17)
        smap = {name: set(idxs) for name, idxs in scopes}
        self.assertEqual(
            [name for name, _ in scopes],
            ["ALL", "OTHER128", "NEW84", "MATCH48", "L13-18", "L19-23"] + [f"L{L:02d}" for L in range(13, 24)],
        )
        self.assertEqual(len(smap["ALL"]), 132)
        self.assertEqual(len(smap["OTHER128"]), 128)
        self.assertEqual(len(smap["NEW84"]), 84)
        self.assertEqual(len(smap["MATCH48"]), 48)
        self.assertEqual(len(smap["L13-18"]), 72)
        self.assertEqual(len(smap["L19-23"]), 60)
        for L in sd.LEADS:
            self.assertEqual(len(smap[f"L{L:02d}"]), 12)

        # Verify OTHER128 excludes the exact 4 SIZE_CELLS.
        all_cells = [(L, M) for L in sd.LEADS for M in sd.MONTHS]
        excluded = {all_cells[i] for i in (smap["ALL"] - smap["OTHER128"])}
        self.assertEqual(excluded, set(sd.SIZE_CELLS))
        # Verify partitions of ALL.
        self.assertEqual(smap["NEW84"] & smap["MATCH48"], set())
        self.assertEqual(smap["NEW84"] | smap["MATCH48"], smap["ALL"])
        self.assertEqual(smap["L13-18"] & smap["L19-23"], set())
        self.assertEqual(smap["L13-18"] | smap["L19-23"], smap["ALL"])

        # Verify 16 contrasts and exact ordering.
        self.assertEqual(len(sd.PAIRED_CONTRASTS), 16)
        self.assertEqual(
            sd.PAIRED_CONTRASTS,
            (
                ("drop08", "plain08"),
                ("drop08", "drop24"),
                ("drop08", "plain24"),
                ("drop08", "xro_early"),
                ("drop08", "ham"),
                ("plain08", "drop24"),
                ("plain08", "plain24"),
                ("plain08", "xro_early"),
                ("plain08", "ham"),
                ("drop24", "plain24"),
                ("drop24", "xro_early"),
                ("drop24", "ham"),
                ("plain24", "xro_early"),
                ("plain24", "ham"),
                ("xro_early", "ham"),
                ("drop08-plain08", "drop24-plain24"),
            ),
        )

    def test_validate_duration_manifest_and_output_safety_stdlib(self) -> None:
        code_sha = {k: hashlib.sha256(k.encode("utf-8")).hexdigest() for k in sd.REQUIRED_DURATION_CODE_FILES}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Valid matched lead (L=15, M=4, S=42) and valid new lead (L=13, M=1, S=42).
            for lead, month, seed in ((15, 4, 42), (13, 1, 42)):
                tid = tg.encode_task(lead, month, seed)
                rdir = root / f"L{lead:02d}-M{month:02d}-S{seed}"
                rdir.mkdir()
                pkeys = sd.pred_keys_for_lead(lead)
                w_sha: Dict[str, str] = {}
                for k in pkeys:
                    (rdir / f"{k}.pt").write_bytes(_DUMMY_PT_BYTES)
                    w_sha[k] = _DUMMY_PT_SHA
                pred_p = rdir / "predictions.npz"
                pred_p.write_bytes(b"dummy-npz")
                o_sha = {"predictions.npz": _sha256_file(pred_p)}
                d_mse = [0.5 - 0.01 * i for i in range(24 if lead in sd.NEW_LEADS else 8)]
                info = _make_duration_run_json(lead, month, seed, tid, w_sha, o_sha, code_sha, [0.5] * 8, d_mse)
                self.assertEqual(sd.validate_duration_manifest(info, lead, month, seed, tid, rdir), code_sha)
                # Optional train_duration.py fields pass when valid.
                with_opts = dict(
                    info,
                    predictions_file="predictions.npz",
                    include_drop24=(lead in sd.NEW_LEADS),
                    variants={"plain": "fno_tf", "drop": "drop_tf"},
                )
                self.assertEqual(sd.validate_duration_manifest(with_opts, lead, month, seed, tid, rdir), code_sha)

            # Rejection mutations on matched lead (L=15, M=4, S=42).
            lead, month, seed = 15, 4, 42
            tid = tg.encode_task(lead, month, seed)
            rdir = root / "L15-M04-S42"
            pkeys = sd.pred_keys_for_lead(lead)
            w_sha = {k: _DUMMY_PT_SHA for k in pkeys}
            o_sha = {"predictions.npz": _sha256_file(rdir / "predictions.npz")}
            base = _make_duration_run_json(lead, month, seed, tid, w_sha, o_sha, code_sha, [0.5] * 8, [0.4] * 8)

            mutations: List[Tuple[str, Any]] = [
                ("bad_schema", lambda d: d.__setitem__("schema_version", "duration_v2")),
                ("bad_status", lambda d: d.__setitem__("status", "running")),
                ("smoke_true", lambda d: d.__setitem__("smoke", True)),
                ("synthetic_true", lambda d: d.__setitem__("synthetic", True)),
                ("error_str", lambda d: d.__setitem__("error", "oom")),
                ("bool_threads", lambda d: d.__setitem__("threads", True)),
                ("bool_lead", lambda d: d.__setitem__("lead", True)),
                ("bool_pre_lr", lambda d: d.__setitem__("pre_lr", True)),
                ("wrong_season", lambda d: d.__setitem__("season", "DJF")),
                ("wrong_params", lambda d: d.__setitem__("parameters", 75154)),
                ("wrong_ft_epochs", lambda d: d.__setitem__("ft_epochs", 9)),
                ("wrong_pre_lr", lambda d: d.__setitem__("pre_lr", 0.001)),
                ("wrong_grad_clip", lambda d: d.__setitem__("grad_clip", 2.0)),
                ("wrong_n_train", lambda d: d["n_train"].__setitem__("SODA", 99)),
                ("bool_n_train", lambda d: d["n_train"].__setitem__("SODA", True)),
                ("wrong_pre_epochs_drop24_on_match", lambda d: d["pre_epochs"].__setitem__("drop", 24)),
                ("bool_pre_epochs", lambda d: d["pre_epochs"].__setitem__("plain", True)),
                ("extra_train_mse_key", lambda d: d["train_mse"].__setitem__("drop24_ft", [0.3] * 10)),
                ("bad_train_mse_len", lambda d: d["train_mse"].__setitem__("plain_pre", [0.5] * 7)),
                ("neg_train_mse", lambda d: d["train_mse"]["plain_pre"].__setitem__(0, -0.01)),
                ("bool_train_mse", lambda d: d["train_mse"]["plain_pre"].__setitem__(0, True)),
                ("nan_train_mse", lambda d: d["train_mse"]["plain_pre"].__setitem__(0, float("nan"))),
                ("weights_saved_false", lambda d: d.__setitem__("weights_saved_before_eval", False)),
                ("wrong_weights_dict", lambda d: d["weights"].__setitem__("plain08_pre", "other.pt")),
                ("wrong_weight_sha", lambda d: d["weight_sha256"].__setitem__("plain08_pre", "0" * 64)),
                ("extra_weight_sha", lambda d: d["weight_sha256"].__setitem__("drop24_pre", _DUMMY_PT_SHA)),
                ("wrong_output_sha", lambda d: d["output_sha256"].__setitem__("predictions.npz", "0" * 64)),
                ("missing_output_npz", lambda d: d["output_sha256"].pop("predictions.npz")),
                ("missing_code_key", lambda d: d["code_sha256"].pop("scripts/train_duration.py")),
                ("bad_code_hex", lambda d: d["code_sha256"].__setitem__("scripts/train_duration.py", "xyz")),
                ("bad_predictions_file", lambda d: d.__setitem__("predictions_file", "predictions.csv")),
                ("wrong_include_drop24_bool", lambda d: d.__setitem__("include_drop24", True)),
                ("wrong_include_drop24_int", lambda d: d.__setitem__("include_drop24", 0)),
                ("wrong_variants", lambda d: d.__setitem__("variants", {"plain": "fno_tf", "drop": "cnn_tf"})),
            ]
            for label, mut in mutations:
                with self.subTest(mut=label):
                    cand = json.loads(json.dumps(base))
                    mut(cand)
                    with self.assertRaises(ValueError):
                        sd.validate_duration_manifest(cand, lead, month, seed, tid, rdir)

            # Invalid bootstrap parameter rejections (stdlib-only check before numpy load).
            for kw in ({"draws": 0}, {"draws": True}, {"seed": -1}, {"chunk": 0}):
                with self.subTest(bad_boot=kw):
                    with self.assertRaises(ValueError):
                        sd.run_scoring(out=root / "unused_out", repo_root=root, **kw)

            # validate_anchored_labels_run_json valid & rejections (stdlib-only).
            anc_dir = root / "anc_S42"
            anc_dir.mkdir()
            anc_w_sha: Dict[str, str] = {}
            for wfn in sa.REQ_WEIGHTS:
                (anc_dir / wfn).write_bytes(_DUMMY_PT_BYTES)
                anc_w_sha[wfn] = _DUMMY_PT_SHA
            (anc_dir / "godas.npz").write_bytes(b"dummy-godas")
            anc_o_sha = {"godas.npz": _sha256_file(anc_dir / "godas.npz")}
            anc_c_sha = {"train_anchored.py": hashlib.sha256(b"anc").hexdigest()}
            anc_src_sha = {
                "run.json": hashlib.sha256(b"hor-run-json").hexdigest(),
                "pre.pt": _DUMMY_PT_SHA,
            }
            anc_base = _make_anchored_labels_run_json(42, anc_w_sha, anc_o_sha, anc_c_sha, anc_src_sha)
            self.assertEqual(
                sd.validate_anchored_labels_run_json(anc_base, 42, anc_dir, anc_src_sha),
                anc_c_sha,
            )
            for label, mut in (
                ("nonzero_lambda", lambda d: d["hyperparams"]["lambda_schedule"]["dev"].__setitem__(0, 0.5)),
                ("out_of_order_timestamps", lambda d: d["save_before_eval_proof"].__setitem__("weights_saved_at_monotonic", 12.0)),
                ("missing_source_xro", lambda d: d.pop("source_xro")),
                ("bad_source_xro_pre", lambda d: d["source_xro"].__setitem__("pre_pt_sha256", "0" * 64)),
                ("bad_source_xro_run", lambda d: d["source_xro"].__setitem__("run_json_sha256", "0" * 64)),
                ("missing_sha_source", lambda d: d["sha256"].pop("source")),
                ("bad_sha_source_pre", lambda d: d["sha256"]["source"].__setitem__("pre.pt", "0" * 64)),
                ("bad_sha_source_run", lambda d: d["sha256"]["source"].__setitem__("run.json", "0" * 64)),
            ):
                with self.subTest(anc_mut=label):
                    cand = json.loads(json.dumps(anc_base))
                    mut(cand)
                    with self.assertRaises(ValueError):
                        sd.validate_anchored_labels_run_json(cand, 42, anc_dir, anc_src_sha)

            # Output safety stdlib checks.
            with self.assertRaises(ValueError):
                sa._ensure_safe_out(root / "results" / "out", root)
            (root / "existing_out").mkdir()
            with self.assertRaises(FileExistsError):
                sa._ensure_safe_out(root / "existing_out", root)
            (root / "fresh_out.partial").mkdir()
            with self.assertRaises(FileExistsError):
                sa._ensure_safe_out(root / "fresh_out", root)


class TestEndToEndBootstrapAndMetrics(unittest.TestCase):
    """Full 396-task end-to-end scoring, independent recomputation, and edge cases."""

    def test_end_to_end_cli_indexing_and_independent_recomputation(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root)
            out_dir = root / "duration_scores"
            draws, seed, chunk = 30, 20261225, 13

            sd.run_scoring(
                runs_root=camp["runs_root"],
                original_root=camp["original_root"],
                controls_root=camp["controls_root"],
                size_root=camp["size_root"],
                grid_path=camp["grid_path"],
                anchored_root=camp["anchored_root"],
                out=out_dir,
                draws=draws,
                seed=seed,
                chunk=chunk,
                repo_root=root,
            )

            expected_files = {"cells.csv", "summary.csv", "seeds.csv", "paired.csv", "audit.json"}
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)

            exp_rows = {"cells.csv": 1320, "summary.csv": 170, "seeds.csv": 459, "paired.csv": 272}
            exp_headers = {
                "cells.csv": sd.CELLS_HEADER,
                "summary.csv": sd.SUMMARY_HEADER,
                "seeds.csv": sd.SEEDS_HEADER,
                "paired.csv": sd.PAIRED_HEADER,
            }
            for fn, cnt in exp_rows.items():
                txt = (out_dir / fn).read_text(encoding="utf-8")
                self.assertIsNone(sa._PATHLIKE.search(txt), fn)
                rows = _read_csv_dicts(out_dir / fn)
                self.assertEqual(len(rows), cnt, fn)
                self.assertEqual(tuple(rows[0].keys()), exp_headers[fn], fn)
                # Verify no per-year columns exist.
                for col in rows[0].keys():
                    self.assertNotIn("1984", col)
                    self.assertNotEqual(col, "year")

            audit_txt = (out_dir / "audit.json").read_text(encoding="utf-8")
            self.assertIsNone(sa._PATHLIKE.search(audit_txt))
            audit = json.loads(audit_txt)
            sa.check_json_clean(audit, max_list=22)
            self.assertEqual(audit["script_version"], sd.SCRIPT_VERSION)
            self.assertEqual(audit["schema_version"], sd.SCHEMA_VERSION)
            self.assertEqual(audit["exploratory_note"], sd.EXPLORATORY_NOTE)
            self.assertEqual(audit["counts"]["n_duration_tasks"], 396)
            self.assertEqual(audit["counts"]["n_original_tasks"], 396)
            self.assertEqual(audit["counts"]["n_controls_tasks"], 144)
            self.assertEqual(audit["counts"]["n_size_tasks"], 12)
            self.assertEqual(audit["counts"]["n_anchored_runs"], 3)
            self.assertTrue(audit["parity"]["all_within_tol"])
            self.assertFalse(audit["parity"]["cross_cpu_drift_detected"])
            self.assertIn("scripts__train_duration.py", audit["code_sha256"]["duration"])
            self.assertIn("horizon_xro", audit["input_fingerprints"])
            for fn, cnt in exp_rows.items():
                self.assertEqual(audit["csv_files"][fn]["rows"], cnt)

            # Explicit --horizon / horizon_root= override to a separate non-sibling directory.
            alt_hor = root / "non_sibling_parent" / "custom_horizon"
            shutil.copytree(str(camp["horizon_root"]), str(alt_hor))
            bak_hor = root / "_bak_default_horizon"
            camp["horizon_root"].rename(bak_hor)
            try:
                with self.assertRaises(FileNotFoundError):
                    sd.load_all(
                        camp["runs_root"], camp["original_root"], camp["controls_root"],
                        camp["size_root"], camp["grid_path"], camp["anchored_root"],
                    )
                sd.load_all(
                    camp["runs_root"], camp["original_root"], camp["controls_root"],
                    camp["size_root"], camp["grid_path"], camp["anchored_root"],
                    horizon_root=alt_hor,
                )
                alt_cli_out = root / "cli_alt_horizon_scores"
                with redirect_stdout(io.StringIO()):
                    rc_alt = sd.main([
                        "--runs-root", str(camp["runs_root"]),
                        "--original", str(camp["original_root"]),
                        "--controls", str(camp["controls_root"]),
                        "--size", str(camp["size_root"]),
                        "--grid", str(camp["grid_path"]),
                        "--anchored", str(camp["anchored_root"]),
                        "--horizon", str(alt_hor),
                        "--out", str(alt_cli_out),
                        "--draws", "10",
                        "--chunk", "5",
                    ])
                self.assertEqual(rc_alt, 0)
                self.assertEqual({p.name for p in alt_cli_out.iterdir()}, expected_files)
            finally:
                bak_hor.rename(camp["horizon_root"])

            # CLI main(...) end-to-end check.
            cli_out = root / "cli_scores"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sd.main([
                    "--runs-root", str(camp["runs_root"]),
                    "--original", str(camp["original_root"]),
                    "--controls", str(camp["controls_root"]),
                    "--size", str(camp["size_root"]),
                    "--grid", str(camp["grid_path"]),
                    "--anchored", str(camp["anchored_root"]),
                    "--out", str(cli_out),
                    "--draws", "12",
                    "--seed", str(seed),
                    "--chunk", "5",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual({p.name for p in cli_out.iterdir()}, expected_files)
            self.assertIn("wrote 5 files to cli_scores", buf.getvalue())

            # Independent direct-indexing recomputation of cells, summary, seeds, and paired.
            truth_11 = camp["truth_11"]
            seed_arrs = camp["seed_arrs"]
            ens_arrs = {spec: arr.mean(axis=0) for spec, arr in seed_arrs.items()}
            ens_arrs[("ham", "ref")] = camp["ham_11"]

            # 1) Verify cells.csv (also confirms exact [12:23] ham and [11:22] xro_early indexing).
            cells_idx = {
                (int(r["lead"]), int(r["month"]), r["method"], r["stage"]): r
                for r in _read_csv_dicts(out_dir / "cells.csv")
            }
            for li, L in enumerate(sd.LEADS):
                for mi, M in enumerate(sd.MONTHS):
                    t_vec = truth_11[li, mi]
                    for method, stage in sd.METHOD_SPECS:
                        p_vec = ens_arrs[(method, stage)][li, mi]
                        ref_m = sa.compute_metrics(p_vec, t_vec)
                        row = cells_idx[(L, M, method, stage)]
                        self.assertEqual(row["season"], sd.SEASONS[mi])
                        self.assertEqual(int(row["n_years"]), 34)
                        self.assertAlmostEqual(float(row["r"]), float(ref_m["r"]), places=12)
                        self.assertAlmostEqual(float(row["rmse"]), float(ref_m["rmse"]), places=12)
                        self.assertAlmostEqual(float(row["bias"]), float(ref_m["bias"]), places=12)
                        self.assertAlmostEqual(float(row["sd_ratio"]), float(ref_m["sd_ratio"]), places=12)

            # 2) Verify summary.csv & seeds.csv across all 17 scopes.
            scopes = sd.scope_defs()
            sum_idx = {
                (r["scope"], r["method"], r["stage"]): r
                for r in _read_csv_dicts(out_dir / "summary.csv")
            }
            seed_idx = {
                (r["scope"], r["method"], r["stage"], int(r["seed"])): r
                for r in _read_csv_dicts(out_dir / "seeds.csv")
            }
            ens_cell_m = {spec: sa.compute_metrics(ens_arrs[spec], truth_11) for spec in sd.METHOD_SPECS}
            truth_b = np.broadcast_to(truth_11[None, ...], (3, 11, 12, 34))
            seed_cell_m = {spec: sa.compute_metrics(seed_arrs[spec], truth_b) for spec in sd.SEED_METHOD_SPECS}

            for sname, c_idx in scopes:
                idx_a = np.asarray(c_idx, dtype=np.intp)
                for method, stage in sd.METHOD_SPECS:
                    row = sum_idx[(sname, method, stage)]
                    self.assertEqual(int(row["cells"]), len(c_idx))
                    for col in ("r", "rmse", "bias", "sd_ratio"):
                        exp_v = float(ens_cell_m[(method, stage)][col].reshape(132)[idx_a].mean())
                        self.assertAlmostEqual(float(row[col]), exp_v, places=12)
                for method, stage in sd.SEED_METHOD_SPECS:
                    for si, S in enumerate(sd.SEEDS):
                        row = seed_idx[(sname, method, stage, S)]
                        self.assertEqual(int(row["cells"]), len(c_idx))
                        for col in ("r", "rmse"):
                            exp_v = float(seed_cell_m[(method, stage)][col][si].reshape(132)[idx_a].mean())
                            self.assertAlmostEqual(float(row[col]), exp_v, places=12)

            # 3) Independent direct-indexing bootstrap recomputation for ALL 17 scopes x 16 contrasts.
            from scripts import score_grid as sg

            boot_idx = sg.block_indices(sd.N_YEARS, sd.BLOCK_YEARS, draws, seed)
            truth_2d = truth_11.reshape(132, 34)
            direct_r: Dict[str, Any] = {}
            direct_rmse: Dict[str, Any] = {}
            for pm in sd.PAIRED_METHODS:
                p2 = ens_arrs[sd.PAIRED_METHOD_SPECS[pm]].reshape(132, 34)
                dr_arr = np.empty((draws, 132), dtype=np.float64)
                dm_arr = np.empty((draws, 132), dtype=np.float64)
                for d in range(draws):
                    sel = boot_idx[d]
                    md = sa.compute_metrics(p2[:, sel], truth_2d[:, sel])
                    dr_arr[d] = md["r"]
                    dm_arr[d] = md["rmse"]
                direct_r[pm] = dr_arr
                direct_rmse[pm] = dm_arr

            paired_idx = {
                (r["scope"], r["a"], r["b"]): r
                for r in _read_csv_dicts(out_dir / "paired.csv")
            }
            self.assertEqual(len(paired_idx), 272)

            for sname, c_idx in scopes:
                idx_a = np.asarray(c_idx, dtype=np.intp)
                pt_m_by = {
                    pm: float(ens_cell_m[sd.PAIRED_METHOD_SPECS[pm]]["rmse"].reshape(132)[idx_a].mean())
                    for pm in sd.PAIRED_METHODS
                }
                pt_r_by = {
                    pm: float(ens_cell_m[sd.PAIRED_METHOD_SPECS[pm]]["r"].reshape(132)[idx_a].mean())
                    for pm in sd.PAIRED_METHODS
                }
                bt_m_by = {pm: direct_rmse[pm][:, idx_a].mean(axis=1) for pm in sd.PAIRED_METHODS}
                bt_r_by = {pm: direct_r[pm][:, idx_a].mean(axis=1) for pm in sd.PAIRED_METHODS}

                pt_dm = np.empty(16, dtype=np.float64)
                pt_dr = np.empty(16, dtype=np.float64)
                bt_dm = np.empty((draws, 16), dtype=np.float64)
                bt_dr = np.empty((draws, 16), dtype=np.float64)
                for j, (ca, cb) in enumerate(sd.PAIRED_CONTRASTS):
                    if j < 15:
                        pt_dm[j] = pt_m_by[ca] - pt_m_by[cb]
                        pt_dr[j] = pt_r_by[ca] - pt_r_by[cb]
                        bt_dm[:, j] = bt_m_by[ca] - bt_m_by[cb]
                        bt_dr[:, j] = bt_r_by[ca] - bt_r_by[cb]
                    else:
                        pt_dm[j] = (pt_m_by["drop08"] - pt_m_by["plain08"]) - (pt_m_by["drop24"] - pt_m_by["plain24"])
                        pt_dr[j] = (pt_r_by["drop08"] - pt_r_by["plain08"]) - (pt_r_by["drop24"] - pt_r_by["plain24"])
                        bt_dm[:, j] = (bt_m_by["drop08"] - bt_m_by["plain08"]) - (bt_m_by["drop24"] - bt_m_by["plain24"])
                        bt_dr[:, j] = (bt_r_by["drop08"] - bt_r_by["plain08"]) - (bt_r_by["drop24"] - bt_r_by["plain24"])

                hw_ref = float(np.percentile(np.max(np.abs(bt_dm - pt_dm[None, :]), axis=1), 95.0))
                self.assertAlmostEqual(audit["bootstrap"]["sim_half_width_by_scope"][sname], hw_ref, places=12)

                for j, (ca, cb) in enumerate(sd.PAIRED_CONTRASTS):
                    row = paired_idx[(sname, ca, cb)]
                    self.assertEqual(int(row["cells"]), len(c_idx))
                    self.assertEqual(int(row["n_years"]), 34)
                    self.assertEqual(int(row["block_years"]), 3)
                    self.assertEqual(int(row["draws"]), draws)
                    self.assertAlmostEqual(float(row["delta_rmse"]), float(pt_dm[j]), places=12)
                    self.assertAlmostEqual(float(row["rmse_low"]), float(np.percentile(bt_dm[:, j], 2.5)), places=12)
                    self.assertAlmostEqual(float(row["rmse_high"]), float(np.percentile(bt_dm[:, j], 97.5)), places=12)
                    self.assertAlmostEqual(float(row["sim_low"]), float(pt_dm[j]) - hw_ref, places=12)
                    self.assertAlmostEqual(float(row["sim_high"]), float(pt_dm[j]) + hw_ref, places=12)
                    self.assertAlmostEqual(float(row["delta_r"]), float(pt_dr[j]), places=12)
                    self.assertAlmostEqual(float(row["r_low"]), float(np.percentile(bt_dr[:, j], 2.5)), places=12)
                    self.assertAlmostEqual(float(row["r_high"]), float(np.percentile(bt_dr[:, j], 97.5)), places=12)

            # Confirm contrast sign direction explicitly: drop08 (sigma=0.28) beats plain24 (sigma=0.68).
            all_d08_p24 = paired_idx[("ALL", "drop08", "plain24")]
            self.assertLess(float(all_d08_p24["delta_rmse"]), -0.15)
            self.assertGreater(float(all_d08_p24["delta_r"]), 0.05)

    def test_ensemble_averaging_before_metrics(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, cancel_drop08_ft_seeds=True)
            out_dir = root / "scores_cancel"
            sd.run_scoring(
                camp["runs_root"], camp["original_root"], camp["controls_root"],
                camp["size_root"], camp["grid_path"], camp["anchored_root"],
                out_dir, draws=15, chunk=8, repo_root=root,
            )
            sum_rows = [
                r for r in _read_csv_dicts(out_dir / "summary.csv")
                if r["scope"] == "ALL" and r["method"] == "drop08" and r["stage"] == "ft"
            ]
            self.assertEqual(len(sum_rows), 1)
            self.assertAlmostEqual(float(sum_rows[0]["rmse"]), 0.0, places=10)

            seed_rows = [
                r for r in _read_csv_dicts(out_dir / "seeds.csv")
                if r["scope"] == "ALL" and r["method"] == "drop08" and r["stage"] == "ft"
            ]
            self.assertEqual(len(seed_rows), 3)
            self.assertGreater(sum(float(r["rmse"]) for r in seed_rows) / 3.0, 0.45)

    def test_constant_forecast_and_partial_nan_bootstrap_draws(self) -> None:
        _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, constant_drop08_ft=True)
            out_dir = root / "scores_const"
            sd.run_scoring(
                camp["runs_root"], camp["original_root"], camp["controls_root"],
                camp["size_root"], camp["grid_path"], camp["anchored_root"],
                out_dir, draws=20, chunk=10, repo_root=root,
            )

            for fn in ("cells.csv", "summary.csv", "seeds.csv"):
                rows = [
                    r for r in _read_csv_dicts(out_dir / fn)
                    if r["method"] == "drop08" and r["stage"] == "ft"
                ]
                self.assertTrue(len(rows) > 0)
                for r in rows:
                    self.assertEqual(r["r"], "")
                    self.assertTrue(math.isfinite(float(r["rmse"])))
                    if "sd_ratio" in r:
                        self.assertAlmostEqual(float(r["sd_ratio"]), 0.0, places=12)

            paired = _read_csv_dicts(out_dir / "paired.csv")
            involves_d08 = [r for r in paired if "drop08" in r["a"] or "drop08" in r["b"]]
            self.assertEqual(len(involves_d08), 17 * 6)
            for r in involves_d08:
                self.assertEqual(r["delta_r"], "")
                self.assertEqual(r["r_low"], "")
                self.assertEqual(r["r_high"], "")
                for col in ("delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high"):
                    self.assertTrue(math.isfinite(float(r[col])), col)

            audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["undefined_r_cells"]["drop08_ft"], 132)
            self.assertEqual(audit["undefined_r_seed_cells"]["drop08_ft"], 396)

        # Partial-NaN bootstrap case: finite point delta_r, blank r_low/r_high when any draw is NaN.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root, sparse_cell_drop08_ft=True)
            out_dir = root / "scores_sparse"
            sd.run_scoring(
                camp["runs_root"], camp["original_root"], camp["controls_root"],
                camp["size_root"], camp["grid_path"], camp["anchored_root"],
                out_dir, draws=40, seed=20261225, chunk=15, repo_root=root,
            )
            paired_idx = {
                (r["scope"], r["a"], r["b"]): r
                for r in _read_csv_dicts(out_dir / "paired.csv")
            }
            for sname in ("L13", "ALL"):
                row = paired_idx[(sname, "drop08", "plain08")]
                self.assertNotEqual(row["delta_r"], "")
                self.assertTrue(math.isfinite(float(row["delta_r"])))
                self.assertEqual(row["r_low"], "")
                self.assertEqual(row["r_high"], "")
                # Interaction contrast also involves drop08 -> finite delta_r, blank r CIs.
                irow = paired_idx[(sname, "drop08-plain08", "drop24-plain24")]
                self.assertNotEqual(irow["delta_r"], "")
                self.assertTrue(math.isfinite(float(irow["delta_r"])))
                self.assertEqual(irow["r_low"], "")
                self.assertEqual(irow["r_high"], "")
            # A scope not containing L13-M01 (e.g., L14) has fully finite r CIs.
            row_l14 = paired_idx[("L14", "drop08", "plain08")]
            self.assertTrue(math.isfinite(float(row_l14["r_low"])))
            self.assertTrue(math.isfinite(float(row_l14["r_high"])))


class TestParityAndDrift(unittest.TestCase):
    """Verify hard plain24-vs-grid parity and quantified cross-CPU drift handling."""

    def test_plain24_vs_grid_always_hard_fails_even_with_allow_parity_drift(self) -> None:
        _require_numpy()
        for kw in ({"grid_post_drift": 3.0e-5}, {"grid_pre_drift": 3.0e-5}):
            with self.subTest(kw=kw), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                camp = _build_synthetic_campaign(root, **kw)
                with self.assertRaises(ValueError):
                    sd.run_scoring(
                        camp["runs_root"], camp["original_root"], camp["controls_root"],
                        camp["size_root"], camp["grid_path"], camp["anchored_root"],
                        root / "out_hard_fail", draws=10, chunk=5,
                        allow_parity_drift=True, repo_root=root,
                    )

    def test_cross_campaign_parity_within_tol_and_drift_flag(self) -> None:
        _require_numpy()
        # Within tolerance (<= 2e-5) passes by default.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(
                root, size_pre_drift=1.5e-5, size_ft_drift=1.2e-5,
                plain_mse_drift=1.4e-5, drop_mse_drift=1.6e-5,
            )
            out_dir = root / "out_within"
            sd.run_scoring(
                camp["runs_root"], camp["original_root"], camp["controls_root"],
                camp["size_root"], camp["grid_path"], camp["anchored_root"],
                out_dir, draws=10, chunk=5, allow_parity_drift=False, repo_root=root,
            )
            p = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))["parity"]
            self.assertTrue(p["all_within_tol"])
            self.assertFalse(p["cross_cpu_drift_detected"])
            self.assertTrue(p["plain08_vs_size_n3"]["within_tol"])
            self.assertTrue(p["plain08_pre_mse_vs_original"]["within_tol"])
            self.assertTrue(p["drop08_pre_mse_vs_controls"]["within_tol"])
            self.assertAlmostEqual(p["plain08_vs_size_n3"]["max_abs_diff_pre"], 1.5e-5, places=10)
            self.assertAlmostEqual(p["plain08_pre_mse_vs_original"]["max_abs_diff"], 1.4e-5, places=10)
            self.assertAlmostEqual(p["drop08_pre_mse_vs_controls"]["max_abs_diff"], 1.6e-5, places=10)

        # Exceeding tolerance (> 2e-5) on any of Checks 2, 3, 4 fails by default.
        for kw in (
            {"size_pre_drift": 5.0e-5},
            {"size_ft_drift": 5.0e-5},
            {"plain_mse_drift": 5.0e-5},
            {"drop_mse_drift": 5.0e-5},
        ):
            with self.subTest(fail_kw=kw), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                camp = _build_synthetic_campaign(root, **kw)
                with self.assertRaises(ValueError):
                    sd.load_all(
                        camp["runs_root"], camp["original_root"], camp["controls_root"],
                        camp["size_root"], camp["grid_path"], camp["anchored_root"],
                        allow_parity_drift=False,
                    )

        # Exceeding tolerance succeeds with --allow-parity-drift, printing warning & recording full stats.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(
                root, size_pre_drift=4.0e-5, size_ft_drift=7.0e-5,
                plain_mse_drift=6.0e-5, drop_mse_drift=8.0e-5,
            )
            out_dir = root / "out_drift_ok"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sd.main([
                    "--runs-root", str(camp["runs_root"]),
                    "--original", str(camp["original_root"]),
                    "--controls", str(camp["controls_root"]),
                    "--size", str(camp["size_root"]),
                    "--grid", str(camp["grid_path"]),
                    "--anchored", str(camp["anchored_root"]),
                    "--out", str(out_dir),
                    "--draws", "10",
                    "--chunk", "5",
                    "--allow-parity-drift",
                ])
            self.assertEqual(rc, 0)
            self.assertIn("WARNING:", buf.getvalue())

            audit_txt = (out_dir / "audit.json").read_text(encoding="utf-8")
            self.assertIsNone(sa._PATHLIKE.search(audit_txt))
            p = json.loads(audit_txt)["parity"]
            self.assertTrue(p["allow_parity_drift"])
            self.assertTrue(p["cross_cpu_drift_detected"])
            self.assertFalse(p["all_within_tol"])
            self.assertTrue(p["plain24_vs_grid"]["within_tol"])

            c2 = p["plain08_vs_size_n3"]
            self.assertFalse(c2["within_tol"])
            self.assertEqual(c2["n_tasks"], 12)
            self.assertEqual(c2["n_exceeding_tol_pre"], 1)
            self.assertEqual(c2["n_exceeding_tol_ft"], 1)
            self.assertEqual(c2["worst_task_pre"], "L15-M04-S42")
            self.assertEqual(c2["worst_task_ft"], "L21-M12-S44")
            self.assertAlmostEqual(c2["max_abs_diff_pre"], 4.0e-5, places=10)
            self.assertAlmostEqual(c2["max_abs_diff_ft"], 7.0e-5, places=10)
            self.assertTrue(math.isfinite(c2["ensemble_mean4_delta_rmse_ft"]))

            c3 = p["plain08_pre_mse_vs_original"]
            self.assertFalse(c3["within_tol"])
            self.assertEqual(c3["n_tasks"], 396)
            self.assertEqual(c3["n_points"], 3168)
            self.assertEqual(c3["n_exceeding_tol"], 1)
            self.assertEqual(c3["worst_task"], "L14-M05-S43")
            self.assertEqual(c3["worst_epoch"], 6)
            self.assertAlmostEqual(c3["max_abs_diff"], 6.0e-5, places=10)

            c4 = p["drop08_pre_mse_vs_controls"]
            self.assertFalse(c4["within_tol"])
            self.assertEqual(c4["n_tasks"], 144)
            self.assertEqual(c4["n_points"], 1152)
            self.assertEqual(c4["n_exceeding_tol"], 1)
            self.assertEqual(c4["worst_task"], "L18-M07-S44")
            self.assertEqual(c4["worst_epoch"], 4)
            self.assertAlmostEqual(c4["max_abs_diff"], 8.0e-5, places=10)


class TestCorruptionAndRejectionCases(unittest.TestCase):
    """Missing/corrupted inputs across all sources and atomic .partial cleanup."""

    def test_all_corruption_cases_and_partial_cleanup(self) -> None:
        np = _require_numpy()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            camp = _build_synthetic_campaign(root)
            dur_root = camp["runs_root"]
            orig_root = camp["original_root"]
            ctrl_root = camp["controls_root"]
            size_root = camp["size_root"]
            grid_path = camp["grid_path"]
            anc_root = camp["anchored_root"]

            def _call_load() -> None:
                sd.load_all(dur_root, orig_root, ctrl_root, size_root, grid_path, anc_root)

            def _resave_dur_npz(rdir: Path, mutator: Any) -> Tuple[bytes, bytes]:
                npz_p, rj_p = rdir / "predictions.npz", rdir / "run.json"
                orig_npz, orig_rj = npz_p.read_bytes(), rj_p.read_bytes()
                with np.load(str(npz_p), allow_pickle=False) as z:
                    arrs = {k: z[k].copy() for k in z.files}
                mutator(arrs)
                np.savez(str(npz_p), **arrs)
                info = json.loads(orig_rj.decode("utf-8"))
                info["output_sha256"]["predictions.npz"] = _sha256_file(npz_p)
                rj_p.write_text(json.dumps(info, sort_keys=True) + "\n", encoding="utf-8")
                return orig_npz, orig_rj

            # 1) Missing duration dir
            with self.subTest(case="missing_duration_dir"):
                victim = dur_root / "L13-M01-S42"
                backup = root / "_bak_dur_dir"
                victim.rename(backup)
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    backup.rename(victim)

            # 2) Extra duration dir
            with self.subTest(case="extra_duration_dir"):
                extra = dur_root / "L12-M01-S42"
                extra.mkdir()
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    extra.rmdir()

            # 3) File named smoke / logs in duration root
            for name in ("smoke", "logs"):
                with self.subTest(case=f"{name}_as_file"):
                    p = dur_root / name
                    p.rmdir()
                    p.write_text("not-a-dir", encoding="utf-8")
                    try:
                        with self.assertRaises(ValueError):
                            _call_load()
                    finally:
                        p.unlink()
                        p.mkdir()

            # 4) failed.json in every source root
            for label, target in (
                ("duration", dur_root / "L15-M04-S42"),
                ("original", orig_root / "L15-M04-S42"),
                ("controls", ctrl_root / "drop_tf" / "L15-M04-S42"),
                ("size", size_root / "L15-M04-S42"),
                ("anchored", anc_root / "labels" / "S42"),
            ):
                with self.subTest(case=f"failed_json_{label}"):
                    fp = target / "failed.json"
                    fp.write_text('{"status":"failed"}\n', encoding="utf-8")
                    try:
                        with self.assertRaises(ValueError):
                            _call_load()
                    finally:
                        fp.unlink()

            # 5) Tampered .pt and predictions.npz hashes in duration-v1
            with self.subTest(case="tampered_pt_hash"):
                wp = dur_root / "L15-M04-S42" / "plain08_pre.pt"
                bak = wp.read_bytes()
                wp.write_bytes(b"tampered")
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    wp.write_bytes(bak)

            with self.subTest(case="tampered_npz_hash"):
                npzp = dur_root / "L15-M04-S42" / "predictions.npz"
                bak = npzp.read_bytes()
                npzp.write_bytes(bak + b"0")
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    npzp.write_bytes(bak)

            # 6) Corrupt predictions.npz contents (valid sha256, invalid arrays/keys/dtypes/years/NaN/truth)
            npz_muts = [
                ("extra_key_on_match", dur_root / "L15-M04-S42", lambda a: a.__setitem__("drop24_pre", a["drop08_pre"].copy())),
                ("missing_key_on_new", dur_root / "L13-M01-S42", lambda a: a.pop("drop24_ft")),
                ("wrong_pred_dtype", dur_root / "L15-M04-S42", lambda a: a.__setitem__("plain08_ft", a["plain08_ft"].astype(np.float32))),
                ("wrong_years_dtype", dur_root / "L15-M04-S42", lambda a: a.__setitem__("years", a["years"].astype(np.int64))),
                ("wrong_years_vals", dur_root / "L15-M04-S42", lambda a: a.__setitem__("years", a["years"] + 1)),
                ("nan_in_pred", dur_root / "L15-M04-S42", lambda a: a["plain08_ft"].__setitem__(0, float("nan"))),
                ("truth_mismatch", dur_root / "L15-M04-S42", lambda a: a["truth"].__setitem__(0, a["truth"][0] + 1e-4)),
                ("truth_seed_diff", dur_root / "L15-M04-S43", lambda a: a["truth"].__setitem__(0, a["truth"][0] + 5e-7)),
            ]
            for label, rdir, mut in npz_muts:
                with self.subTest(case=label):
                    orig_npz, orig_rj = _resave_dur_npz(rdir, mut)
                    try:
                        with self.assertRaises(ValueError):
                            _call_load()
                    finally:
                        (rdir / "predictions.npz").write_bytes(orig_npz)
                        (rdir / "run.json").write_bytes(orig_rj)

            # 7) Zero-variance truth in grid.npz
            with self.subTest(case="zero_variance_truth"):
                bak_grid = grid_path.read_bytes()
                with np.load(str(grid_path), allow_pickle=False) as z:
                    g_arrs = {k: z[k].copy() for k in z.files}
                g_arrs["truth"][12, 0, :] = 0.5
                np.savez(str(grid_path), **g_arrs)
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    grid_path.write_bytes(bak_grid)

            # 7b) Cross-seed truth mismatch in anchored/labels (within TRUTH_TOL of grid, unequal across seeds)
            with self.subTest(case="anchored_truth_seed_diff"):
                anc_s43 = anc_root / "labels" / "S43"
                god_p, rj_p = anc_s43 / "godas.npz", anc_s43 / "run.json"
                bak_god, bak_rj = god_p.read_bytes(), rj_p.read_bytes()
                with np.load(str(god_p), allow_pickle=False) as z:
                    a_arrs = {k: z[k].copy() for k in z.files}
                a_arrs["truth"] = a_arrs["truth"].astype(np.float64)
                a_arrs["truth"][11, 0, 0] += 4e-7
                np.savez(str(god_p), **a_arrs)
                a_info = json.loads(bak_rj.decode("utf-8"))
                a_info["sha256"]["outputs"]["godas.npz"] = _sha256_file(god_p)
                rj_p.write_text(json.dumps(a_info, sort_keys=True) + "\n", encoding="utf-8")
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    god_p.write_bytes(bak_god)
                    rj_p.write_bytes(bak_rj)

            # 7c) Upstream horizon-v1/xro & anchored provenance / godas.npz tamper rejections
            hor_root = camp["horizon_root"]
            with self.subTest(case="missing_horizon_root"):
                bak_h = root / "_bak_hor_root"
                hor_root.rename(bak_h)
                try:
                    with self.assertRaises(FileNotFoundError):
                        _call_load()
                finally:
                    bak_h.rename(hor_root)

            with self.subTest(case="missing_horizon_xro_S42"):
                x42 = hor_root / "xro" / "S42"
                bak_x = root / "_bak_x42"
                x42.rename(bak_x)
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    bak_x.rename(x42)

            with self.subTest(case="failed_json_horizon_xro_S42"):
                fp = hor_root / "xro" / "S42" / "failed.json"
                fp.write_text('{"status":"failed"}\n', encoding="utf-8")
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    fp.unlink()

            with self.subTest(case="missing_horizon_xro_run_json"):
                hrj = hor_root / "xro" / "S42" / "run.json"
                bak = hrj.read_bytes()
                hrj.unlink()
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    hrj.write_bytes(bak)

            for label, mut in (
                ("hor_bad_schema", lambda d: d.__setitem__("schema_version", "horizon_v2")),
                ("hor_bad_variant", lambda d: d.__setitem__("variant", "both")),
                ("hor_bad_seed", lambda d: d.__setitem__("seed", 43)),
                ("hor_bad_status", lambda d: d.__setitem__("status", "running")),
                ("hor_smoke_true", lambda d: d.__setitem__("smoke", True)),
            ):
                with self.subTest(case=label):
                    hrj = hor_root / "xro" / "S42" / "run.json"
                    bak = hrj.read_bytes()
                    obj = json.loads(bak.decode("utf-8"))
                    mut(obj)
                    hrj.write_text(json.dumps(obj, sort_keys=True) + "\n", encoding="utf-8")
                    try:
                        with self.assertRaises(ValueError):
                            _call_load()
                    finally:
                        hrj.write_bytes(bak)

            with self.subTest(case="missing_horizon_pre_pt"):
                hpre = hor_root / "xro" / "S42" / "pre.pt"
                bak = hpre.read_bytes()
                hpre.unlink()
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    hpre.write_bytes(bak)

            with self.subTest(case="tampered_horizon_pre_pt"):
                hpre = hor_root / "xro" / "S42" / "pre.pt"
                bak = hpre.read_bytes()
                hpre.write_bytes(b"tampered-xro-pre")
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    hpre.write_bytes(bak)

            for label, mut in (
                ("anc_missing_source_xro", lambda d: d.pop("source_xro")),
                ("anc_mismatch_source_xro", lambda d: d["source_xro"].__setitem__("pre_pt_sha256", "0" * 64)),
                ("anc_missing_sha_source", lambda d: d["sha256"].pop("source")),
                ("anc_mismatch_sha_source", lambda d: d["sha256"]["source"].__setitem__("run.json", "0" * 64)),
                ("anc_source_xro_vs_sha_disagree", lambda d: d["sha256"]["source"].__setitem__("pre.pt", "a" * 64)),
            ):
                with self.subTest(case=label):
                    arj = anc_root / "labels" / "S42" / "run.json"
                    bak = arj.read_bytes()
                    obj = json.loads(bak.decode("utf-8"))
                    mut(obj)
                    arj.write_text(json.dumps(obj, sort_keys=True) + "\n", encoding="utf-8")
                    try:
                        with self.assertRaises(ValueError):
                            _call_load()
                    finally:
                        arj.write_bytes(bak)

            with self.subTest(case="tampered_anchored_godas_npz"):
                gp = anc_root / "labels" / "S42" / "godas.npz"
                bak = gp.read_bytes()
                gp.write_bytes(bak + b"0")
                try:
                    with self.assertRaises(ValueError):
                        _call_load()
                finally:
                    gp.write_bytes(bak)

            # 8) Inconsistent code_sha256 in every source
            for label, rj_p, key_path in (
                ("duration", dur_root / "L15-M04-S42" / "run.json", ("code_sha256", "scripts/train_duration.py")),
                ("original", orig_root / "L15-M04-S42" / "run.json", ("code_sha256", "train_grid.py")),
                ("controls", ctrl_root / "drop_tf" / "L15-M04-S42" / "run.json", ("code_sha256", "scripts/lead_controls.py")),
                ("size", size_root / "L15-M04-S42" / "run.json", ("code_sha256", "scripts/size_control.py")),
                ("anchored", anc_root / "labels" / "S42" / "run.json", ("sha256", "code", "train_anchored.py")),
            ):
                with self.subTest(case=f"inconsistent_code_sha_{label}"):
                    bak = rj_p.read_bytes()
                    obj = json.loads(bak.decode("utf-8"))
                    cur = obj
                    for k in key_path[:-1]:
                        cur = cur[k]
                    cur[key_path[-1]] = "f" * 64
                    rj_p.write_text(json.dumps(obj, sort_keys=True) + "\n", encoding="utf-8")
                    try:
                        with self.assertRaises(ValueError):
                            _call_load()
                    finally:
                        rj_p.write_bytes(bak)

            # 9) Atomic .partial cleanup on injected error during publish
            with self.subTest(case="partial_cleanup_on_publish_error"):
                fail_out = root / "fail_publish"
                orig_check = sa.check_json_clean

                def _boom(*args: Any, **kwargs: Any) -> None:
                    if args and isinstance(args[0], dict) and "csv_files" in args[0]:
                        raise RuntimeError("injected publish failure")
                    orig_check(*args, **kwargs)

                sa.check_json_clean = _boom  # type: ignore[assignment]
                try:
                    with self.assertRaises(RuntimeError):
                        sd.run_scoring(
                            dur_root, orig_root, ctrl_root, size_root, grid_path, anc_root,
                            fail_out, draws=10, chunk=5, repo_root=root,
                        )
                finally:
                    sa.check_json_clean = orig_check  # type: ignore[assignment]
                self.assertFalse(fail_out.exists())
                self.assertFalse(fail_out.with_name(fail_out.name + ".partial").exists())


if __name__ == "__main__":
    unittest.main()
