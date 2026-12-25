"""CMIP5 internal overfitting diagnostic via 21-member holdout and out-of-time validation.

Trains 144 CMIP5-only tasks (3 variants x 4 leads x 4 start months x 3 seeds) on
18 members (local rows 0..110; 1998 rows), strictly holding out 1-based members
(7, 14, 21) and out-of-time rows (114..140, after 3-row gap 111..113 guaranteeing
zero physical-month overlap). Never accesses SODA or GODAS.

Canonical task_id encoding (0..143; seed fastest, then month, lead, variant):
    task_id = (((v_idx * 4 + l_idx) * 4 + m_idx) * 3 + s_idx)
    VARIANTS=("fno_tf", "drop_tf", "ham30"), LEADS=(3, 7, 15, 22),
    START_MONTHS=(3, 6, 9, 12), SEEDS=(42, 43, 44).
"""

import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts import lead_controls as lc  # noqa: E402
from scripts import train_grid  # noqa: E402

djf = train_grid.djf
SCHEMA_VERSION = "member_holdout_v1"
VARIANTS: Tuple[str, ...] = ("fno_tf", "drop_tf", "ham30")
LEADS: Tuple[int, ...] = (3, 7, 15, 22)
START_MONTHS: Tuple[int, ...] = (3, 6, 9, 12)
SEEDS: Tuple[int, ...] = (42, 43, 44)
N_TASKS = len(VARIANTS) * len(LEADS) * len(START_MONTHS) * len(SEEDS)  # 144

CMIP5_N_MEMBERS, CMIP5_MEMBER_ROWS = 21, 141
HELD_OUT_MEMBERS: Tuple[int, ...] = (7, 14, 21)
TRAIN_MEMBERS: Tuple[int, ...] = tuple(m for m in range(1, CMIP5_N_MEMBERS + 1) if m not in HELD_OUT_MEMBERS)
TRAIN_LOCAL_ROWS: Tuple[int, ...] = tuple(range(0, 111))
GAP_LOCAL_ROWS: Tuple[int, ...] = (111, 112, 113)
TIME_VAL_LOCAL_ROWS: Tuple[int, ...] = tuple(range(114, 141))
TRAIN_MON_LOCAL_ROWS: Tuple[int, ...] = tuple(range(0, 20))
MEMBER_VAL_LOCAL_ROWS: Tuple[int, ...] = TRAIN_LOCAL_ROWS
MEMBER_LATE_LOCAL_ROWS: Tuple[int, ...] = TIME_VAL_LOCAL_ROWS
EVAL_GROUPS: Tuple[str, ...] = ("train_mon", "time_val", "member_val", "member_late")

EPOCHS, CHECKPOINT_EPOCHS, DELTA_EPOCHS = djf.DEFAULT_PRE_EPOCHS, (4, 8, 12, 16, 20, 24), (8, 24)
LR, BATCH_SIZE, EVAL_BATCH_SIZE = djf.DEFAULT_PRE_LR, djf.DEFAULT_PRE_BATCH_SIZE, djf.DEFAULT_PRE_BATCH_SIZE
WEIGHT_DECAY, GRAD_CLIP = djf.DEFAULT_WEIGHT_DECAY, djf.DEFAULT_GRAD_CLIP
WEIGHTS_FILENAME, CURVES_FILENAME, TRUTH_TOL = "model.pt", "curves.npz", 1e-6

LEAD_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("ALL", (3, 7, 15, 22)), ("L03", (3,)), ("L07", (7,)), ("L15", (15,)), ("L22", (22,)), ("LONG", (15, 22)),
)
CODE_FILES: Tuple[str, ...] = (
    "scripts/member_holdout.py", "scripts/lead_controls.py", "models/lead_controls.py",
    "models/factorial.py", "scripts/train_grid.py", "scripts/train_djf.py",
)
CURVES_CSV_HEADER: Tuple[str, ...] = (
    "variant", "lead_group", "eval_group", "epoch", "n_cells", "n_members", "n_years", "rmse", "r",
)
DELTAS_CSV_HEADER: Tuple[str, ...] = (
    "variant", "lead_group", "eval_group", "n_cells", "n_members", "n_years",
    "rmse_ep8", "rmse_ep24", "delta_rmse", "r_ep8", "r_ep24", "delta_r",
    "seed42_delta_rmse", "seed43_delta_rmse", "seed44_delta_rmse", "seed_rmse_dirs", "n_seeds_rmse_up",
    "seed42_delta_r", "seed43_delta_r", "seed44_delta_r", "seed_r_dirs", "n_seeds_r_down",
    "n_members_rmse_up", "n_members_r_down", "member_rmse_dirs", "member_r_dirs",
)
MEMBERS_CSV_HEADER: Tuple[str, ...] = (
    "variant", "lead_group", "eval_group", "member_id", "n_cells", "n_years",
    "rmse_ep8", "rmse_ep24", "delta_rmse", "rmse_dir", "r_ep8", "r_ep24", "delta_r", "r_dir",
)


class MemberHoldoutTask(NamedTuple):
    task_id: int
    variant: str
    lead: int
    month: int
    seed: int


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _eq_ints(got: Any, want: Sequence[int]) -> bool:
    return isinstance(got, list) and len(got) == len(want) and all(_is_int(a) and a == b for a, b in zip(got, want))


def encode_task(variant: str, lead: int, month: int, seed: int) -> int:
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    for name, val, allowed in (("lead", lead, LEADS), ("month", month, START_MONTHS), ("seed", seed, SEEDS)):
        if not _is_int(val) or val not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
    v_i, l_i, m_i, s_i = VARIANTS.index(variant), LEADS.index(lead), START_MONTHS.index(month), SEEDS.index(seed)
    return (((v_i * len(LEADS) + l_i) * len(START_MONTHS) + m_i) * len(SEEDS) + s_i)


def decode_task(task_id: int) -> MemberHoldoutTask:
    if not _is_int(task_id) or not (0 <= task_id < N_TASKS):
        raise ValueError(f"task_id must be in 0..{N_TASKS - 1}, got {task_id!r}")
    rem, s_i = divmod(task_id, len(SEEDS))
    rem, m_i = divmod(rem, len(START_MONTHS))
    v_i, l_i = divmod(rem, len(LEADS))
    return MemberHoldoutTask(task_id, VARIANTS[v_i], LEADS[l_i], START_MONTHS[m_i], SEEDS[s_i])


def run_dir_for(out_root: Any, task: MemberHoldoutTask) -> Path:
    encode_task(task.variant, task.lead, task.month, task.seed)
    return Path(out_root) / task.variant / f"L{task.lead:02d}-M{task.month:02d}-S{task.seed}"


def compute_code_sha256(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    return {rel: sha256((Path(repo_root) / rel).read_bytes()).hexdigest() for rel in CODE_FILES}


# --------------------------------------------------------------------------- splits & isolation
def build_splits() -> Dict[str, Any]:
    """Build CMIP5 member/time splits with 2D & flat member-major global rows and disjointness checks."""
    total_rows = CMIP5_N_MEMBERS * CMIP5_MEMBER_ROWS
    t_set, h_set = set(TRAIN_MEMBERS), set(HELD_OUT_MEMBERS)
    if t_set & h_set or (t_set | h_set) != set(range(1, CMIP5_N_MEMBERS + 1)):
        raise ValueError("TRAIN_MEMBERS and HELD_OUT_MEMBERS must partition 1..CMIP5_N_MEMBERS")

    def spec(mems: Sequence[int], locs: Sequence[int]) -> Dict[str, Any]:
        m_t, l_t = tuple(int(m) for m in mems), tuple(int(r) for r in locs)
        r2d = [[(m - 1) * CMIP5_MEMBER_ROWS + r for r in l_t] for m in m_t]
        flat = [r for row in r2d for r in row]
        return {"members": m_t, "local_rows": l_t, "rows_2d": r2d, "rows": flat,
                "n_members": len(m_t), "n_years": len(l_t), "n_rows": len(flat)}

    groups = {
        "train": spec(TRAIN_MEMBERS, TRAIN_LOCAL_ROWS), "train_mon": spec(TRAIN_MEMBERS, TRAIN_MON_LOCAL_ROWS),
        "time_val": spec(TRAIN_MEMBERS, TIME_VAL_LOCAL_ROWS), "member_val": spec(HELD_OUT_MEMBERS, MEMBER_VAL_LOCAL_ROWS),
        "member_late": spec(HELD_OUT_MEMBERS, MEMBER_LATE_LOCAL_ROWS),
    }
    for name, g in groups.items():
        rows = g["rows"]
        if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= total_rows:
            raise ValueError(f"Invalid global rows in split {name!r}")
    if not set(groups["train_mon"]["rows"]).issubset(set(groups["train"]["rows"])):
        raise ValueError("train_mon must be a subset of train")
    for a, b in (("train", "time_val"), ("train", "member_val"), ("train", "member_late"),
                 ("time_val", "member_val"), ("time_val", "member_late"), ("member_val", "member_late")):
        if set(groups[a]["rows"]) & set(groups[b]["rows"]):
            raise ValueError(f"Split overlap between {a} and {b}")
    return {"n_members": CMIP5_N_MEMBERS, "member_rows": CMIP5_MEMBER_ROWS, "total_rows": total_rows,
            "train_members": TRAIN_MEMBERS, "held_out_members": HELD_OUT_MEMBERS,
            "gap_local_rows": GAP_LOCAL_ROWS, **groups}


def verify_temporal_isolation(lead: int, month: int, train_local_rows: Sequence[int], val_local_rows: Sequence[int]) -> int:
    """Assert zero physical-month overlap and max(train) < min(val); return min_gap."""
    spec = train_grid.window_spec(lead, month)
    if spec["label_kind"] != "3mv" or not train_local_rows or not val_local_rows:
        raise ValueError("Require 3-month target (lead >= 2) and non-empty row spans")
    start, stop = spec["input_slice"]

    def months_of(rows: Sequence[int]) -> Set[int]:
        out: Set[int] = set()
        for r in rows:
            if not _is_int(r):
                raise ValueError(f"Local row must be int, got {r!r}")
            out.update(12 * (r - 2) + i for i in range(start, stop))
            out.update(12 * r + (month - 1) + j for j in range(3))
        return out

    tm, vm = months_of(train_local_rows), months_of(val_local_rows)
    if tm & vm or min(vm) <= max(tm):
        raise ValueError(f"Temporal isolation violated for L={lead}, M={month}")
    return int(min(vm) - max(tm))


# --------------------------------------------------------------------------- atomic I/O & metrics
def _reshape_2d(vals: Sequence[float], n_m: int, n_y: int) -> List[List[float]]:
    if len(vals) != n_m * n_y:
        raise ValueError(f"Expected {n_m * n_y} values, got {len(vals)}")
    return [[float(vals[m * n_y + y]) for y in range(n_y)] for m in range(n_m)]


def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    return None if any(v is None for v in vals) else sum(float(v) for v in vals) / float(len(vals))


def _member_equal_metrics(pred_2d: Sequence[Sequence[float]], truth_2d: Sequence[Sequence[float]]) -> Tuple[float, Optional[float]]:
    if not pred_2d or len(pred_2d) != len(truth_2d):
        raise ValueError(f"Member count mismatch: {len(pred_2d)} vs {len(truth_2d)}")
    ms = [lc._curve_metrics(p, t) for p, t in zip(pred_2d, truth_2d)]
    return sum(float(m["rmse"]) for m in ms) / float(len(ms)), _mean_opt([m["r"] for m in ms])


def _atomic_write_bytes(path: Path, writer_fn: Callable[[Any], None]) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    try:
        with tmp.open("wb") as fh:
            writer_fn(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_save_model(model: Any, path: Path) -> None:
    import torch
    model.eval()
    model.requires_grad_(False)
    _atomic_write_bytes(path, lambda fh: torch.save(model.state_dict(), fh))


def atomic_save_curves_npz(path: Path, payload: Mapping[str, Any]) -> None:
    import numpy as np
    epochs = np.asarray(payload["epochs"], dtype=np.int32)
    if epochs.ndim != 1:
        raise ValueError(f"epochs must be 1D, got {epochs.shape}")
    k, arrays = int(epochs.shape[0]), {"epochs": epochs}
    for g in EVAL_GROUPS:
        m, lr = np.asarray(payload[f"{g}_members"], dtype=np.int32), np.asarray(payload[f"{g}_local_rows"], dtype=np.int32)
        rows = np.asarray(payload[f"{g}_rows"], dtype=np.int32)
        truth, pred = np.asarray(payload[f"{g}_truth"], dtype=np.float32), np.asarray(payload[f"{g}_pred"], dtype=np.float32)
        s2 = (int(m.shape[0]), int(lr.shape[0]))
        if m.ndim != 1 or lr.ndim != 1 or rows.shape != s2 or truth.shape != s2 or pred.shape != (k,) + s2:
            raise ValueError(f"{g}: curves array shape mismatch")
        if not bool(np.isfinite(truth).all()) or not bool(np.isfinite(pred).all()):
            raise FloatingPointError(f"{g}: non-finite values in curves payload")
        arrays.update({f"{g}_members": m, f"{g}_local_rows": lr, f"{g}_rows": rows, f"{g}_truth": truth, f"{g}_pred": pred})
    _atomic_write_bytes(path, lambda fh: np.savez(fh, **arrays))


def load_curves_npz(path: Path) -> Dict[str, Any]:
    import numpy as np
    out: Dict[str, Any] = {}
    with np.load(str(path), allow_pickle=False) as npz:
        keys = ["epochs"] + [f"{g}_{s}" for g in EVAL_GROUPS for s in ("members", "local_rows", "rows", "truth", "pred")]
        for key in keys:
            if key not in npz:
                raise ValueError(f"{path}: missing {key!r}")
            arr = np.asarray(npz[key])
            if (key.endswith("_truth") or key.endswith("_pred")) and not bool(np.isfinite(arr).all()):
                raise FloatingPointError(f"{path}: non-finite values in {key!r}")
            out[key] = arr.tolist()
    return out


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    def fmt(v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            if not math.isfinite(v):
                raise FloatingPointError(f"Non-finite CSV value: {v!r}")
            return repr(v)
        return str(v)

    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(header))
        for row in rows:
            w.writerow([fmt(row[c]) for c in header])
        fh.flush()
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------- training
def run_task(
    task_id: int, out_root: Any, data_dir: Any, threads: int = 1,
    backend: Optional[Any] = None, repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Train one CMIP5-only member-holdout task. Never overwrites existing run_dir."""
    task = decode_task(task_id)
    if not _is_int(threads) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    splits = build_splits()
    min_gap = verify_temporal_isolation(task.lead, task.month, splits["train"]["local_rows"], splits["time_val"]["local_rows"])
    spec, cmip_lay = train_grid.window_spec(task.lead, task.month), train_grid.SOURCES["CMIP5"]
    grid_task = train_grid.GridTask(train_grid.encode_task(task.lead, task.month, task.seed), task.lead, task.month, task.seed)
    run_dir = run_dir_for(Path(out_root), task)
    run_dir.mkdir(parents=True, exist_ok=False)

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "status": "running", "task_id": task.task_id, "variant": task.variant,
        "lead": task.lead, "month": task.month, "seed": task.seed, "source": "CMIP5",
        "input_file": cmip_lay["input"], "label_file": cmip_lay["label"], "target_months": list(spec["target_months"]),
        "input_slice": list(spec["input_slice"]), "label_kind": spec["label_kind"],
        "split": {
            "n_members": splits["n_members"], "member_rows": splits["member_rows"],
            "train_members": list(splits["train_members"]), "held_out_members": list(splits["held_out_members"]),
            "train_local_rows": [splits["train"]["local_rows"][0], splits["train"]["local_rows"][-1]],
            "gap_local_rows": list(splits["gap_local_rows"]),
            "time_val_local_rows": [splits["time_val"]["local_rows"][0], splits["time_val"]["local_rows"][-1]],
            "train_mon_local_rows": [splits["train_mon"]["local_rows"][0], splits["train_mon"]["local_rows"][-1]],
            "member_val_local_rows": [splits["member_val"]["local_rows"][0], splits["member_val"]["local_rows"][-1]],
            "member_late_local_rows": [splits["member_late"]["local_rows"][0], splits["member_late"]["local_rows"][-1]],
            "min_physical_month_gap": min_gap,
        },
        "n_train": splits["train"]["n_rows"], "n_eval": {g: splits[g]["n_rows"] for g in EVAL_GROUPS},
        "parameters": None, "epochs": int(EPOCHS), "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
        "lr": float(LR), "batch_size": int(BATCH_SIZE), "eval_batch_size": int(EVAL_BATCH_SIZE),
        "weight_decay": float(WEIGHT_DECAY), "grad_clip": float(GRAD_CLIP),
        "train_mse": [], "final_train_mse": None, "curves_file": CURVES_FILENAME, "curves_summary": None,
        "weights_file": WEIGHTS_FILENAME, "threads": int(threads), "versions": None,
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None, "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
        "elapsed_seconds": {"train": 0.0, "total": 0.0}, "code_sha256": None,
    }
    t_total = time.perf_counter()
    try:
        record["code_sha256"] = compute_code_sha256(Path(repo_root))
        be = backend if backend is not None else lc.LeadControlsBackend(repo_root=Path(repo_root))
        record["versions"] = dict(be.get_versions())
        be.configure_runtime(int(threads), task.seed)
        model, n_params = be.build_model(task.variant, task.seed)
        record["parameters"] = int(n_params)

        cmip = be.load_training_source(Path(data_dir), "CMIP5", grid_task, False)
        if int(cmip[2]) != splits["total_rows"]:
            raise ValueError(f"CMIP5 row count {cmip[2]} != expected {splits['total_rows']}")
        train_ds = be.subset_dataset(cmip, splits["train"]["rows"])
        eval_ds = {g: be.subset_dataset(cmip, splits[g]["rows"]) for g in EVAL_GROUPS}
        eval_truth = {g: _reshape_2d(be.extract_truth(eval_ds[g]), splits[g]["n_members"], splits[g]["n_years"]) for g in EVAL_GROUPS}
        del cmip

        rec_ep: List[int] = []
        preds_g: Dict[str, List[List[List[float]]]] = {g: [] for g in EVAL_GROUPS}
        rmse_c: Dict[str, List[float]] = {g: [] for g in EVAL_GROUPS}
        r_c: Dict[str, List[Optional[float]]] = {g: [] for g in EVAL_GROUPS}

        def on_ckpt(ep_num: int, net: Any) -> None:
            rec_ep.append(int(ep_num))
            for g in EVAL_GROUPS:
                p2d = _reshape_2d(be.predict(net, eval_ds[g], EVAL_BATCH_SIZE), splits[g]["n_members"], splits[g]["n_years"])
                rmse, r_val = _member_equal_metrics(p2d, eval_truth[g])
                preds_g[g].append(p2d)
                rmse_c[g].append(rmse)
                r_c[g].append(r_val)

        t_train = time.perf_counter()
        losses = be.fit_stage(
            model=model, dataset=train_ds, stage_name="train", epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE,
            weight_decay=WEIGHT_DECAY, grad_clip=GRAD_CLIP, order_seed=task.seed,
            checkpoint_epochs=CHECKPOINT_EPOCHS, on_checkpoint=on_ckpt,
        )
        record["elapsed_seconds"]["train"] = float(max(0.0, time.perf_counter() - t_train))
        record["train_mse"] = djf._validate_stage_mse("train", losses, EPOCHS)
        record["final_train_mse"] = float(record["train_mse"][-1])
        if tuple(rec_ep) != CHECKPOINT_EPOCHS:
            raise RuntimeError(f"Recorded checkpoints {tuple(rec_ep)} != expected {CHECKPOINT_EPOCHS}")

        payload: Dict[str, Any] = {"epochs": rec_ep}
        for g in EVAL_GROUPS:
            payload.update({
                f"{g}_members": list(splits[g]["members"]), f"{g}_local_rows": list(splits[g]["local_rows"]),
                f"{g}_rows": splits[g]["rows_2d"], f"{g}_truth": eval_truth[g], f"{g}_pred": preds_g[g],
            })
        m_path, c_path = run_dir / WEIGHTS_FILENAME, run_dir / CURVES_FILENAME
        if hasattr(be, "save_model"):
            be.save_model(model, m_path)
        else:
            atomic_save_model(model, m_path)
        if hasattr(be, "save_curves"):
            be.save_curves(c_path, payload)
        else:
            atomic_save_curves_npz(c_path, payload)
        for p in (m_path, c_path):
            if not p.is_file() or p.stat().st_size <= 0:
                raise IOError(f"Saved artifact missing or empty: {p}")

        record["curves_summary"] = {"epochs": list(rec_ep), **{g: {"rmse": rmse_c[g], "r": r_c[g]} for g in EVAL_GROUPS}}
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        record["status"] = "completed"
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        djf._cleanup_tmp_files(run_dir)
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        base = {"schema_version": SCHEMA_VERSION, "status": "failed", "task_id": task.task_id,
                "variant": task.variant, "error": f"{type(exc).__name__}: {exc}"}
        for fail_payload in (dict(record, **base), base):
            try:
                djf.atomic_write_json(run_dir / "failed.json", fail_payload)
                break
            except Exception:
                continue
        raise


# --------------------------------------------------------------------------- validation & summary
def _sign(d: Optional[float]) -> str:
    return "?" if d is None else ("+" if d > 0.0 else ("-" if d < 0.0 else "0"))


def _check_2d(data: Any, n_m: int, n_y: int, label: str) -> List[List[float]]:
    if not isinstance(data, list) or len(data) != n_m:
        raise ValueError(f"{label}: expected {n_m} rows")
    out: List[List[float]] = []
    for row in data:
        if not isinstance(row, list) or len(row) != n_y or any(not _is_num(v) for v in row):
            raise ValueError(f"{label}: invalid row")
        vals = [float(v) for v in row]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"{label}: non-finite value")
        out.append(vals)
    return out


def _validate_run_json(
    rd: Path, task: MemberHoldoutTask, splits: Mapping[str, Any], expected_hash: Optional[Mapping[str, str]]
) -> Dict[str, str]:
    rj = rd / "run.json"
    if (rd / "failed.json").exists() or not rj.is_file():
        raise ValueError(f"{rd} has failed.json or lacks run.json")

    def _no_const(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant {tok!r} in {rj}")

    info = json.loads(rj.read_text(encoding="utf-8"), parse_constant=_no_const)
    if not isinstance(info, dict):
        raise ValueError(f"{rj} must be a JSON object")
    exact_str = {"schema_version": SCHEMA_VERSION, "status": "completed", "source": "CMIP5",
                 "variant": task.variant, "weights_file": WEIGHTS_FILENAME, "curves_file": CURVES_FILENAME}
    exact_int = {"task_id": task.task_id, "lead": task.lead, "month": task.month, "seed": task.seed,
                 "epochs": EPOCHS, "batch_size": BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
                 "n_train": splits["train"]["n_rows"]}
    exact_flt = {"lr": LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP}
    ne, tmse, fm = info.get("n_eval"), info.get("train_mse"), info.get("final_train_mse")
    if (any(info.get(k) != v for k, v in exact_str.items())
        or any(not _is_int(info.get(k)) or info[k] != v for k, v in exact_int.items())
        or any(not _is_num(info.get(k)) or float(info[k]) != float(v) for k, v in exact_flt.items())
        or not _is_int(info.get("parameters")) or info["parameters"] <= 0
        or not _eq_ints(info.get("checkpoint_epochs"), CHECKPOINT_EPOCHS)
        or not isinstance(ne, dict) or set(ne.keys()) != set(EVAL_GROUPS)
        or any(not _is_int(ne[g]) or ne[g] != splits[g]["n_rows"] for g in EVAL_GROUPS)
        or not isinstance(tmse, list) or len(tmse) != EPOCHS
        or not all(_is_num(v) and math.isfinite(float(v)) for v in tmse)
        or not _is_num(fm) or not math.isfinite(float(fm)) or abs(float(fm) - float(tmse[-1])) > 1e-12):
        raise ValueError(f"{rj} failed metadata validation")
    for fn in (WEIGHTS_FILENAME, CURVES_FILENAME):
        if not (rd / fn).is_file() or (rd / fn).stat().st_size <= 0:
            raise ValueError(f"{rd} missing or empty {fn}")
    dig = info.get("code_sha256")
    if not isinstance(dig, dict) or set(dig.keys()) != set(CODE_FILES) or not all(isinstance(v, str) and v for v in dig.values()):
        raise ValueError(f"{rj} invalid code_sha256")
    if expected_hash is not None and dig != dict(expected_hash):
        raise ValueError(f"{rj} code_sha256 mismatch")
    return dict(dig)


def aggregate_summary(
    cell_truth: Mapping[Tuple[int, int, str], Sequence[Sequence[float]]],
    cell_preds: Mapping[Tuple[str, int, int, int, str], Sequence[Sequence[Sequence[float]]]],
    splits: Optional[Mapping[str, Any]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Pure-Python float64 aggregation: seed-average predictions BEFORE per-member scoring."""
    sp, ep_idx = (splits if splits is not None else build_splits()), {ep: i for i, ep in enumerate(CHECKPOINT_EPOCHS)}
    ep8, ep24 = DELTA_EPOCHS
    ens_rmse: Dict[Tuple[str, int, int, str, int], List[float]] = {}
    ens_r: Dict[Tuple[str, int, int, str, int], List[Optional[float]]] = {}
    seed_m: Dict[Tuple[str, int, int, int, str, int], Tuple[float, Optional[float]]] = {}

    def d_opt(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return None if (a is None or b is None) else b - a

    for v in VARIANTS:
        for l in LEADS:
            for m in START_MONTHS:
                for g in EVAL_GROUPS:
                    t2d, n_m, n_y = cell_truth[(l, m, g)], sp[g]["n_members"], sp[g]["n_years"]
                    ps = [cell_preds[(v, l, m, s, g)] for s in SEEDS]
                    for ei, ep in enumerate(CHECKPOINT_EPOCHS):
                        ms = [lc._curve_metrics([sum(float(p[ei][mi][y]) for p in ps) / float(len(SEEDS))
                                                 for y in range(n_y)], t2d[mi]) for mi in range(n_m)]
                        ens_rmse[(v, l, m, g, ep)], ens_r[(v, l, m, g, ep)] = [float(x["rmse"]) for x in ms], [x["r"] for x in ms]
                    for si, s in enumerate(SEEDS):
                        for ep in DELTA_EPOCHS:
                            seed_m[(v, l, m, s, g, ep)] = _member_equal_metrics(ps[si][ep_idx[ep]], t2d)

    curves_rows, deltas_rows, members_rows = [], [], []
    for v in VARIANTS:
        for lg_name, lg_leads in LEAD_GROUPS:
            cells = [(l, m) for l in lg_leads for m in START_MONTHS]
            nc = float(len(cells))
            for g in EVAL_GROUPS:
                mems, n_m, n_y = sp[g]["members"], sp[g]["n_members"], sp[g]["n_years"]
                ep_sum: Dict[int, Tuple[float, Optional[float]]] = {}
                for ep in CHECKPOINT_EPOCHS:
                    mr = sum(sum(ens_rmse[(v, l, m, g, ep)]) / float(n_m) for l, m in cells) / nc
                    mc = _mean_opt([_mean_opt(ens_r[(v, l, m, g, ep)]) for l, m in cells])
                    ep_sum[ep] = (mr, mc)
                    curves_rows.append({"variant": v, "lead_group": lg_name, "eval_group": g, "epoch": ep,
                                        "n_cells": len(cells), "n_members": n_m, "n_years": n_y, "rmse": mr, "r": mc})
                m_dr, m_dc = [], []
                for mi, mid in enumerate(mems):
                    r8 = sum(ens_rmse[(v, l, m, g, ep8)][mi] for l, m in cells) / nc
                    r24 = sum(ens_rmse[(v, l, m, g, ep24)][mi] for l, m in cells) / nc
                    c8, c24 = _mean_opt([ens_r[(v, l, m, g, ep8)][mi] for l, m in cells]), _mean_opt([ens_r[(v, l, m, g, ep24)][mi] for l, m in cells])
                    dr, dc = r24 - r8, d_opt(c8, c24)
                    m_dr.append(dr)
                    m_dc.append(dc)
                    members_rows.append({"variant": v, "lead_group": lg_name, "eval_group": g, "member_id": mid,
                                         "n_cells": len(cells), "n_years": n_y, "rmse_ep8": r8, "rmse_ep24": r24,
                                         "delta_rmse": dr, "rmse_dir": _sign(dr), "r_ep8": c8, "r_ep24": c24,
                                         "delta_r": dc, "r_dir": _sign(dc)})
                s_dr = {s: sum(seed_m[(v, l, m, s, g, ep24)][0] for l, m in cells) / nc
                           - sum(seed_m[(v, l, m, s, g, ep8)][0] for l, m in cells) / nc for s in SEEDS}
                s_dc = {s: d_opt(_mean_opt([seed_m[(v, l, m, s, g, ep8)][1] for l, m in cells]),
                                 _mean_opt([seed_m[(v, l, m, s, g, ep24)][1] for l, m in cells])) for s in SEEDS}
                (er8, ec8), (er24, ec24) = ep_sum[ep8], ep_sum[ep24]
                deltas_rows.append({
                    "variant": v, "lead_group": lg_name, "eval_group": g, "n_cells": len(cells), "n_members": n_m, "n_years": n_y,
                    "rmse_ep8": er8, "rmse_ep24": er24, "delta_rmse": er24 - er8, "r_ep8": ec8, "r_ep24": ec24, "delta_r": d_opt(ec8, ec24),
                    "seed42_delta_rmse": s_dr[42], "seed43_delta_rmse": s_dr[43], "seed44_delta_rmse": s_dr[44],
                    "seed_rmse_dirs": "/".join(_sign(s_dr[s]) for s in SEEDS), "n_seeds_rmse_up": sum(1 for s in SEEDS if s_dr[s] > 0.0),
                    "seed42_delta_r": s_dc[42], "seed43_delta_r": s_dc[43], "seed44_delta_r": s_dc[44],
                    "seed_r_dirs": "/".join(_sign(s_dc[s]) for s in SEEDS), "n_seeds_r_down": sum(1 for s in SEEDS if s_dc[s] is not None and s_dc[s] < 0.0),
                    "n_members_rmse_up": sum(1 for d in m_dr if d > 0.0), "n_members_r_down": sum(1 for d in m_dc if d is not None and d < 0.0),
                    "member_rmse_dirs": "/".join(_sign(d) for d in m_dr), "member_r_dirs": "/".join(_sign(d) for d in m_dc),
                })
    return {"curves": curves_rows, "deltas": deltas_rows, "members": members_rows}


def summarize_runs(
    out_root: Any, out_dir: Any, *, repo_root: Path = REPO_ROOT,
    check_disk_hash: bool = True, curves_loader: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Validate all 144 runs strictly under out_root and atomically write aggregated CSVs."""
    root, dest = Path(out_root), Path(out_dir)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Output path already exists: {dest}")
    if not root.is_dir():
        raise FileNotFoundError(f"Run root does not exist: {root}")
    for entry in root.iterdir():
        if entry.name not in set(VARIANTS) | {"logs"} or not entry.is_dir():
            raise ValueError(f"Unexpected entry in {root}: {entry.name!r}")
    expected_names = {f"L{l:02d}-M{m:02d}-S{s}" for l in LEADS for m in START_MONTHS for s in SEEDS}
    for v in VARIANTS:
        vdir = root / v
        if not vdir.is_dir() or {p.name for p in vdir.iterdir()} != expected_names or any(not (vdir / n).is_dir() for n in expected_names):
            raise ValueError(f"Missing or unexpected run directories under {vdir}")

    splits = build_splits()
    exp_hash: Optional[Dict[str, str]] = compute_code_sha256(Path(repo_root)) if check_disk_hash else None
    loader = curves_loader if curves_loader is not None else load_curves_npz
    cell_truth: Dict[Tuple[int, int, str], List[List[float]]] = {}
    cell_preds: Dict[Tuple[str, int, int, int, str], List[List[List[float]]]] = {}

    for tid in range(N_TASKS):
        task = decode_task(tid)
        rd = run_dir_for(root, task)
        dig = _validate_run_json(rd, task, splits, exp_hash)
        exp_hash = dig if exp_hash is None else exp_hash
        curves = loader(rd / CURVES_FILENAME)
        if not isinstance(curves, Mapping) or not _eq_ints(curves.get("epochs"), CHECKPOINT_EPOCHS):
            raise ValueError(f"{rd}: curves epochs mismatch")
        for g in EVAL_GROUPS:
            n_m, n_y, rows_got = splits[g]["n_members"], splits[g]["n_years"], curves.get(f"{g}_rows")
            if (not _eq_ints(curves.get(f"{g}_members"), splits[g]["members"])
                or not _eq_ints(curves.get(f"{g}_local_rows"), splits[g]["local_rows"])
                or not isinstance(rows_got, list) or len(rows_got) != n_m
                or any(not _eq_ints(a, b) for a, b in zip(rows_got, splits[g]["rows_2d"]))):
                raise ValueError(f"{rd}: {g} split metadata mismatch in curves")
            t2d = _check_2d(curves.get(f"{g}_truth"), n_m, n_y, f"{rd}:{g}_truth")
            for mi, row in enumerate(t2d):
                mt = sum(row) / float(n_y)
                if math.sqrt(sum((x - mt) ** 2 for x in row) / float(n_y)) <= lc.TINY:
                    raise ValueError(f"{rd}: constant truth in {g} member index {mi}")
            raw_p = curves.get(f"{g}_pred")
            if not isinstance(raw_p, list) or len(raw_p) != len(CHECKPOINT_EPOCHS):
                raise ValueError(f"{rd}: {g}_pred checkpoint count mismatch")
            p3d = [_check_2d(raw_p[ei], n_m, n_y, f"{rd}:{g}_pred[{ei}]") for ei in range(len(CHECKPOINT_EPOCHS))]
            key = (task.lead, task.month, g)
            if key not in cell_truth:
                cell_truth[key] = t2d
            elif any(abs(t2d[mi][yi] - cell_truth[key][mi][yi]) > TRUTH_TOL for mi in range(n_m) for yi in range(n_y)):
                raise ValueError(f"{rd}: truth mismatch in {g} for L={task.lead}, M={task.month}")
            cell_preds[(task.variant, task.lead, task.month, task.seed, g)] = p3d

    summary = aggregate_summary(cell_truth, cell_preds, splits=splits)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest.parent / f".{dest.name}.partial.{os.getpid()}"
    tmp_dir.mkdir(exist_ok=False)
    try:
        for fn, hdr, key in (("curves.csv", CURVES_CSV_HEADER, "curves"),
                             ("deltas.csv", DELTAS_CSV_HEADER, "deltas"),
                             ("members.csv", MEMBERS_CSV_HEADER, "members")):
            _write_csv(tmp_dir / fn, hdr, summary[key])
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Output path already exists: {dest}")
        os.rename(str(tmp_dir), str(dest))
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return summary


# --------------------------------------------------------------------------- CLI
def _int_arg(text: str, lo: int, hi: Optional[int] = None) -> int:
    try:
        val = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
    if val < lo or (hi is not None and val > hi):
        raise argparse.ArgumentTypeError(f"must be in {lo}..{hi}" if hi is not None else f"must be >= {lo}")
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CMIP5-only 21-member holdout diagnostic (144 tasks) and summary.")
    p.add_argument("--task-id", type=lambda s: _int_arg(s, 0, N_TASKS - 1), default=None,
                   help="0..143: (((v*4+l)*4+m)*3+s), v=(fno_tf,drop_tf,ham30), l=(3,7,15,22), m=(3,6,9,12), s=(42,43,44); seed fastest")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out-root", type=Path, default=Path("runs/member-v1"))
    p.add_argument("--threads", type=lambda s: _int_arg(s, 1), default=1)
    p.add_argument("--summarize", action="store_true", help="validate 144 runs and write aggregated CSVs")
    p.add_argument("--out", type=Path, default=None, help="new output directory (required with --summarize)")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = build_arg_parser()
    args = p.parse_args(argv)
    if (args.task_id is not None) == bool(args.summarize):
        p.error("specify exactly one of --task-id (0..143) or --summarize")
    if bool(args.summarize) != (args.out is not None):
        p.error("--out is required with --summarize and forbidden without it")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.summarize:
        summarize_runs(args.out_root, args.out)
    else:
        run_task(args.task_id, args.out_root, args.data, threads=args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
