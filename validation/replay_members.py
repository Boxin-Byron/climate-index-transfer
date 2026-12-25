"""Independent read-only replay and score audit for the CMIP5 21-member holdout diagnostic.
Re-reads raw CMIP5 NetCDF via SciPy (never SODA/GODAS), verifies 21x141 splits/windows,
validates all 144 manifests/curves, replays ONLY final epoch-24 weights (model.pt) on 1 CPU
thread across all 4 eval groups, and audits all 3 score CSVs in float64. Earlier checkpoints
(4, 8, 12, 16, 20) are NOT saved as weights by training (verified from saved curves only).
Top-level stdlib only; lazy numpy/scipy/torch and only models.lead_controls.make_model.
"""
import argparse, csv, json, math, re, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

REPO_ROOT, SCHEMA_VERSION = Path(__file__).resolve().parents[1], "member_holdout_v1"
VARIANTS, LEADS, START_MONTHS, SEEDS = ("fno_tf", "drop_tf", "ham30"), (3, 7, 15, 22), (3, 6, 9, 12), (42, 43, 44)
EXPECTED_PARAMS, EVAL_GROUPS = {"fno_tf": 75155, "drop_tf": 75155, "ham30": 117511}, ("train_mon", "time_val", "member_val", "member_late")
CHECKPOINT_EPOCHS, SAVED_ONLY_EPOCHS, DELTA_EPOCHS = (4, 8, 12, 16, 20, 24), (4, 8, 12, 16, 20), (8, 24)
# Production 21x141 layout constants (synthetic tests may patch these).
N_MEMBERS, MEMBER_ROWS, HELD_OUT_MEMBERS, TRAIN_YEARS, GAP_YEARS, TRAIN_MON_YEARS = 21, 141, (7, 14, 21), 111, 3, 20
EPOCHS, LR, BATCH_SIZE, EVAL_BATCH_SIZE, WEIGHT_DECAY, GRAD_CLIP = 24, 0.002, 128, 128, 0.0001, 1.0
RECORD_MONTHS, INPUT_MONTHS, MAX_ABS, TINY, TRUTH_TOL, CURVE_SUMMARY_TOL = 36, 3, 100.0, 1e-12, 1e-6, 1e-6
INPUT_FILE, LABEL_FILE, CHANNELS, WEIGHTS_FILE, CURVES_FILE = "CMIP5.input.36mon.1861_2001.nc", "CMIP5.label.12mon.1863_2003.nc", ("sst1", "t300"), "model.pt", "curves.npz"
CURVE_NPZ_KEYS = ("epochs",) + tuple("%s_%s" % (g, s) for g in EVAL_GROUPS for s in ("members", "local_rows", "rows", "truth", "pred"))
CODE_FILES = ("scripts/member_holdout.py", "scripts/lead_controls.py", "models/lead_controls.py", "models/factorial.py", "scripts/train_grid.py", "scripts/train_djf.py")
CURVES_CSV_HEADER = ("variant", "lead_group", "eval_group", "epoch", "n_cells", "n_members", "n_years", "rmse", "r")
DELTAS_CSV_HEADER = ("variant", "lead_group", "eval_group", "n_cells", "n_members", "n_years", "rmse_ep8", "rmse_ep24", "delta_rmse", "r_ep8", "r_ep24", "delta_r",
                     "seed42_delta_rmse", "seed43_delta_rmse", "seed44_delta_rmse", "seed_rmse_dirs", "n_seeds_rmse_up", "seed42_delta_r", "seed43_delta_r",
                     "seed44_delta_r", "seed_r_dirs", "n_seeds_r_down", "n_members_rmse_up", "n_members_r_down", "member_rmse_dirs", "member_r_dirs")
MEMBERS_CSV_HEADER = ("variant", "lead_group", "eval_group", "member_id", "n_cells", "n_years", "rmse_ep8", "rmse_ep24", "delta_rmse", "rmse_dir", "r_ep8", "r_ep24", "delta_r", "r_dir")
_HEX64_RE, _INT_RE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"^-?[0-9]+$")
_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|~[\\/])[^\s'\"<>|]+|(?<![A-Za-z0-9_.:])/(?:[^\s/'\"<>|]+/)+[^\s/'\"<>|]*")
TaskSpec = NamedTuple("TaskSpec", [("task_id", int), ("variant", str), ("lead", int), ("month", int), ("seed", int), ("run_rel", str)])

def _req(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _close(v: Any, want: float, tol: float = 1e-12) -> bool: return _is_num(v) and abs(float(v) - want) <= tol
def _int_list_eq(v: Any, want: Sequence[int]) -> bool: return isinstance(v, list) and len(v) == len(want) and all(_is_int(x) for x in v) and v == list(want)
def sanitize_message(text: str, limit: int = 320) -> str: return " ".join(_PATH_RE.sub("<path>", str(text)).split())[:limit]
def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]: return None if any(v is None for v in vals) else sum(float(v) for v in vals) / float(len(vals))
def _delta_opt(a: Optional[float], b: Optional[float]) -> Optional[float]: return None if (a is None or b is None) else float(b) - float(a)
def _dir_sign(d: Optional[float]) -> str: return "?" if d is None else ("+" if d > 0.0 else ("-" if d < 0.0 else "0"))
def active_lead_groups() -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
    long_l = tuple(l for l in LEADS if l >= 15)
    return (("ALL", tuple(LEADS)),) + tuple(("L%02d" % l, (l,)) for l in LEADS) + ((("LONG", long_l),) if long_l else ())
def encode_task_id(variant: str, lead: int, month: int, seed: int) -> int:
    _req(isinstance(variant, str) and variant in VARIANTS and _is_int(lead) and lead in LEADS and _is_int(month) and month in START_MONTHS and _is_int(seed) and seed in SEEDS, "invalid task")
    return (((VARIANTS.index(variant) * len(LEADS) + LEADS.index(lead)) * len(START_MONTHS) + START_MONTHS.index(month)) * len(SEEDS) + SEEDS.index(seed))
def decode_task_id(task_id: int) -> TaskSpec:
    _req(_is_int(task_id) and 0 <= task_id < len(VARIANTS) * len(LEADS) * len(START_MONTHS) * len(SEEDS), "task_id out of range")
    rem, si = divmod(task_id, len(SEEDS)); rem, mi = divmod(rem, len(START_MONTHS)); vi, li = divmod(rem, len(LEADS))
    v, l, m, s = VARIANTS[vi], LEADS[li], START_MONTHS[mi], SEEDS[si]; return TaskSpec(task_id, v, l, m, s, "%s/L%02d-M%02d-S%d" % (v, l, m, s))
def expected_tasks() -> List[TaskSpec]: return [decode_task_id(t) for t in range(len(VARIANTS) * len(LEADS) * len(START_MONTHS) * len(SEEDS))]
def calendar_spec(lead: int, month: int) -> Dict[str, Any]:
    _req(_is_int(lead) and lead in LEADS and _is_int(month) and month in START_MONTHS, "invalid lead/month")
    k, first = month - 1, 24 + (month - 1); last_in = first + 1 - lead; start, stop = last_in - (INPUT_MONTHS - 1), last_in + 1
    _req(0 <= start and stop <= RECORD_MONTHS and last_in < first and (first + 1) - last_in == lead, "invalid window")
    return {"input_slice": [start, stop], "target_months": [(k + i) % 12 + 1 for i in range(3)], "col": k}

def build_splits() -> Dict[str, Any]:
    _req(_is_int(N_MEMBERS) and N_MEMBERS >= 2 and _is_int(MEMBER_ROWS) and MEMBER_ROWS >= 1 and _is_int(TRAIN_YEARS) and TRAIN_YEARS >= 1 and _is_int(GAP_YEARS) and GAP_YEARS >= 1
         and _is_int(TRAIN_MON_YEARS) and 1 <= TRAIN_MON_YEARS <= TRAIN_YEARS and TRAIN_YEARS + GAP_YEARS < MEMBER_ROWS and len(HELD_OUT_MEMBERS) > 0
         and all(_is_int(m) and 1 <= m <= N_MEMBERS for m in HELD_OUT_MEMBERS) and len(set(HELD_OUT_MEMBERS)) == len(HELD_OUT_MEMBERS), "bad split layout")
    held, total_rows = tuple(int(m) for m in HELD_OUT_MEMBERS), N_MEMBERS * MEMBER_ROWS
    train_m = tuple(m for m in range(1, N_MEMBERS + 1) if m not in set(held))
    _req(len(train_m) > 0 and set(train_m).isdisjoint(set(held)) and (set(train_m) | set(held)) == set(range(1, N_MEMBERS + 1)), "bad member partition")
    def _grp(mems: Tuple[int, ...], locs: Tuple[int, ...]) -> Dict[str, Any]:
        r2d = [[(m - 1) * MEMBER_ROWS + lr for lr in locs] for m in mems]; flat = [r for row in r2d for r in row]
        _req(len(flat) > 0 and len(set(flat)) == len(flat) and all(0 <= r2d[mi][yi] < total_rows and r2d[mi][yi] // MEMBER_ROWS == m - 1 and r2d[mi][yi] % MEMBER_ROWS == lr for mi, m in enumerate(mems) for yi, lr in enumerate(locs)), "bad rows")
        return {"members": mems, "local_rows": locs, "rows_2d": r2d, "rows": flat, "n_members": len(mems), "n_years": len(locs), "n_rows": len(flat)}
    tr_l, gap_l, late_l, mon_l = tuple(range(TRAIN_YEARS)), tuple(range(TRAIN_YEARS, TRAIN_YEARS + GAP_YEARS)), tuple(range(TRAIN_YEARS + GAP_YEARS, MEMBER_ROWS)), tuple(range(TRAIN_MON_YEARS))
    g = {"train": _grp(train_m, tr_l), "train_mon": _grp(train_m, mon_l), "time_val": _grp(train_m, late_l), "member_val": _grp(held, tr_l), "member_late": _grp(held, late_l)}
    _req(set(g["train_mon"]["rows"]).issubset(set(g["train"]["rows"])) and all(set(g[a]["rows"]).isdisjoint(set(g[b]["rows"])) for a, b in (("train", "time_val"), ("train", "member_val"), ("train", "member_late"), ("time_val", "member_val"), ("time_val", "member_late"), ("member_val", "member_late"))), "split overlap")
    return {"n_members": N_MEMBERS, "member_rows": MEMBER_ROWS, "total_rows": total_rows, "train_members": train_m, "held_out_members": held, "gap_local_rows": gap_l, **g}
def verify_physical_month_isolation(lead: int, month: int, train_local_rows: Sequence[int], val_local_rows: Sequence[int]) -> int:
    start, stop = calendar_spec(lead, month)["input_slice"]; _req(len(train_local_rows) > 0 and len(val_local_rows) > 0, "empty row span")
    def _months(rows: Sequence[int]) -> Set[int]:
        out: Set[int] = set()
        for r in rows: _req(_is_int(r) and 0 <= r < MEMBER_ROWS, "bad local row %r" % (r,)); out.update(12 * (r - 2) + i for i in range(start, stop)); out.update(12 * r + (month - 1) + j for j in range(3))
        return out
    tm, vm = _months(train_local_rows), _months(val_local_rows)
    _req(tm.isdisjoint(vm) and min(vm) > max(tm), "physical-month overlap L=%d M=%d" % (lead, month)); return int(min(vm) - max(tm))
def load_json_strict(path: Path) -> Dict[str, Any]:
    def _reject(tok: str) -> None: raise ValueError("non-finite JSON %s in %s" % (tok, path.name))
    _req(path.is_file() and path.stat().st_size > 0, "missing or empty %s" % path.name)
    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject); _req(isinstance(obj, dict), "%s not JSON object" % path.name); return obj
def verify_runs_layout(runs_root: Path) -> None:
    _req(runs_root.is_dir(), "--runs-root is not a directory")
    for e in runs_root.iterdir(): _req(e.is_dir() and e.name in (set(VARIANTS) | {"logs"}), "unexpected entry %r" % (e.name,))
    want = {"L%02d-M%02d-S%d" % (l, m, s) for l in LEADS for m in START_MONTHS for s in SEEDS}
    for v in VARIANTS:
        vdir = runs_root / v; _req(vdir.is_dir(), "missing variant dir %s" % v); kids = list(vdir.iterdir())
        _req(len(kids) == len(want) and {p.name for p in kids} == want and all(p.is_dir() for p in kids), "bad run dirs under %s" % v)

def validate_run_manifest(info: Mapping[str, Any], task: TaskSpec, cal: Mapping[str, Any], splits: Mapping[str, Any], min_gap: int, expected_code_sha: Optional[Mapping[str, str]]) -> Dict[str, str]:
    sp, ne, tmse, fm, ver, el, dig = (info.get(k) for k in ("split", "n_eval", "train_mse", "final_train_mse", "versions", "elapsed_seconds", "code_sha256"))
    want_sp = {"n_members", "member_rows", "train_members", "held_out_members", "train_local_rows", "gap_local_rows", "time_val_local_rows", "train_mon_local_rows", "member_val_local_rows", "member_late_local_rows", "min_physical_month_gap"}
    _req(all(info.get(k) == w for k, w in (("schema_version", SCHEMA_VERSION), ("status", "completed"), ("source", "CMIP5"), ("variant", task.variant), ("input_file", INPUT_FILE), ("label_file", LABEL_FILE), ("label_kind", "3mv"), ("curves_file", CURVES_FILE), ("weights_file", WEIGHTS_FILE)))
         and all(_is_int(info.get(k)) and info[k] == w for k, w in (("task_id", task.task_id), ("lead", task.lead), ("month", task.month), ("seed", task.seed), ("n_train", splits["train"]["n_rows"]), ("parameters", EXPECTED_PARAMS[task.variant]), ("epochs", EPOCHS), ("batch_size", BATCH_SIZE), ("eval_batch_size", EVAL_BATCH_SIZE)))
         and all(_close(info.get(k), w) for k, w in (("lr", LR), ("weight_decay", WEIGHT_DECAY), ("grad_clip", GRAD_CLIP)))
         and _int_list_eq(info.get("target_months"), cal["target_months"]) and _int_list_eq(info.get("input_slice"), cal["input_slice"]) and _int_list_eq(info.get("checkpoint_epochs"), CHECKPOINT_EPOCHS) and _is_int(info.get("threads")) and info["threads"] >= 1
         and isinstance(sp, dict) and set(sp.keys()) == want_sp and _is_int(sp["n_members"]) and sp["n_members"] == splits["n_members"] and _is_int(sp["member_rows"]) and sp["member_rows"] == splits["member_rows"]
         and _int_list_eq(sp["train_members"], splits["train_members"]) and _int_list_eq(sp["held_out_members"], splits["held_out_members"]) and _int_list_eq(sp["gap_local_rows"], splits["gap_local_rows"]) and _is_int(sp["min_physical_month_gap"]) and sp["min_physical_month_gap"] == min_gap
         and all(_int_list_eq(sp["%s_local_rows" % g], [splits[g]["local_rows"][0], splits[g]["local_rows"][-1]]) for g in ("train", "time_val", "train_mon", "member_val", "member_late"))
         and isinstance(ne, dict) and set(ne.keys()) == set(EVAL_GROUPS) and all(_is_int(ne[g]) and ne[g] == splits[g]["n_rows"] for g in EVAL_GROUPS)
         and isinstance(tmse, list) and len(tmse) == EPOCHS and all(_is_num(x) and float(x) >= 0.0 for x in tmse) and _is_num(fm) and float(fm) >= 0.0 and abs(float(fm) - float(tmse[-1])) <= 1e-12
         and isinstance(ver, dict) and len(ver) > 0 and all(isinstance(k, str) and bool(k) and isinstance(v, str) and bool(v) for k, v in ver.items())
         and isinstance(el, dict) and set(el.keys()) == {"train", "total"} and all(_is_num(el[k]) and float(el[k]) >= 0.0 for k in ("train", "total"))
         and isinstance(dig, dict) and set(dig.keys()) == set(CODE_FILES) and all(isinstance(v, str) and bool(_HEX64_RE.match(v)) for v in dig.values()), "%s run.json invalid" % task.run_rel)
    if expected_code_sha is not None: _req(dig == dict(expected_code_sha), "%s code_sha256 differs" % task.run_rel)
    return dict(dig)

# --------------------------------------------------------------------------- pure-Python float64 scoring & CSV audit
def metrics_1d(pred: Sequence[float], truth: Sequence[float]) -> Tuple[float, Optional[float]]:
    n = len(pred); _req(n > 0 and len(truth) == n, "metric length mismatch")
    pv, tv = [float(v) for v in pred], [float(v) for v in truth]; _req(all(math.isfinite(v) for v in pv) and all(math.isfinite(v) for v in tv), "non-finite metric")
    nf = float(n); mse = sum((p - t) ** 2 for p, t in zip(pv, tv)) / nf; mp, mt = sum(pv) / nf, sum(tv) / nf
    sp, st = math.sqrt(sum((p - mp) ** 2 for p in pv) / nf), math.sqrt(sum((t - mt) ** 2 for t in tv) / nf)
    return math.sqrt(mse), ((sum((p - mp) * (t - mt) for p, t in zip(pv, tv)) / nf) / (sp * st) if (sp > TINY and st > TINY) else None)
def member_equal_metrics(pred_2d: Sequence[Sequence[float]], truth_2d: Sequence[Sequence[float]]) -> Tuple[float, Optional[float]]:
    _req(len(pred_2d) > 0 and len(pred_2d) == len(truth_2d), "member count mismatch")
    ms = [metrics_1d(p, t) for p, t in zip(pred_2d, truth_2d)]; return sum(m[0] for m in ms) / float(len(ms)), _mean_opt([m[1] for m in ms])

def aggregate_scores(cell_truth: Mapping[Tuple[int, int, str], Sequence[Sequence[float]]], cell_preds: Mapping[Tuple[str, int, int, int, str], Sequence[Sequence[Sequence[float]]]], splits: Optional[Mapping[str, Any]] = None) -> Dict[str, List[Dict[str, Any]]]:
    sp, ep_idx, (ep8, ep24) = (splits if splits is not None else build_splits()), {ep: i for i, ep in enumerate(CHECKPOINT_EPOCHS)}, DELTA_EPOCHS
    ens_rmse: Dict[Tuple[str, int, int, str, int], List[float]] = {}; ens_r: Dict[Tuple[str, int, int, str, int], List[Optional[float]]] = {}; seed_m: Dict[Tuple[str, int, int, int, str, int], Tuple[float, Optional[float]]] = {}
    for v, l, m, g in ((v, l, m, g) for v in VARIANTS for l in LEADS for m in START_MONTHS for g in EVAL_GROUPS):
        t2d, n_m, n_y, ps = cell_truth[(l, m, g)], sp[g]["n_members"], sp[g]["n_years"], [cell_preds[(v, l, m, s, g)] for s in SEEDS]
        for ei, ep in enumerate(CHECKPOINT_EPOCHS):
            ms = [metrics_1d([sum(float(p[ei][mi][y]) for p in ps) / float(len(SEEDS)) for y in range(n_y)], t2d[mi]) for mi in range(n_m)]
            ens_rmse[(v, l, m, g, ep)], ens_r[(v, l, m, g, ep)] = [x[0] for x in ms], [x[1] for x in ms]
        for si, s in enumerate(SEEDS):
            for ep in DELTA_EPOCHS: seed_m[(v, l, m, s, g, ep)] = member_equal_metrics(ps[si][ep_idx[ep]], t2d)
    curves_rows, deltas_rows, members_rows = [], [], []
    for v, (lg_name, lg_leads), g in ((v, lg, g) for v in VARIANTS for lg in active_lead_groups() for g in EVAL_GROUPS):
        cells = [(l, m) for l in lg_leads for m in START_MONTHS]; nc = float(len(cells)); mems, n_m, n_y, ep_sum = sp[g]["members"], sp[g]["n_members"], sp[g]["n_years"], {}
        base = {"variant": v, "lead_group": lg_name, "eval_group": g, "n_cells": len(cells), "n_years": n_y}
        for ep in CHECKPOINT_EPOCHS:
            mr, mc = sum(sum(ens_rmse[(v, l, m, g, ep)]) / float(n_m) for l, m in cells) / nc, _mean_opt([_mean_opt(ens_r[(v, l, m, g, ep)]) for l, m in cells])
            ep_sum[ep] = (mr, mc); curves_rows.append({**base, "epoch": ep, "n_members": n_m, "rmse": mr, "r": mc})
        m_dr, m_dc = [], []
        for mi, mid in enumerate(mems):
            r8, r24 = sum(ens_rmse[(v, l, m, g, ep8)][mi] for l, m in cells) / nc, sum(ens_rmse[(v, l, m, g, ep24)][mi] for l, m in cells) / nc
            c8, c24 = _mean_opt([ens_r[(v, l, m, g, ep8)][mi] for l, m in cells]), _mean_opt([ens_r[(v, l, m, g, ep24)][mi] for l, m in cells])
            dr, dc = r24 - r8, _delta_opt(c8, c24); m_dr.append(dr); m_dc.append(dc)
            members_rows.append({**base, "member_id": mid, "rmse_ep8": r8, "rmse_ep24": r24, "delta_rmse": dr, "rmse_dir": _dir_sign(dr), "r_ep8": c8, "r_ep24": c24, "delta_r": dc, "r_dir": _dir_sign(dc)})
        s_dr = {s: sum(seed_m[(v, l, m, s, g, ep24)][0] for l, m in cells) / nc - sum(seed_m[(v, l, m, s, g, ep8)][0] for l, m in cells) / nc for s in SEEDS}
        s_dc = {s: _delta_opt(_mean_opt([seed_m[(v, l, m, s, g, ep8)][1] for l, m in cells]), _mean_opt([seed_m[(v, l, m, s, g, ep24)][1] for l, m in cells])) for s in SEEDS}
        (er8, ec8), (er24, ec24) = ep_sum[ep8], ep_sum[ep24]
        deltas_rows.append({**base, "n_members": n_m, "rmse_ep8": er8, "rmse_ep24": er24, "delta_rmse": er24 - er8, "r_ep8": ec8, "r_ep24": ec24, "delta_r": _delta_opt(ec8, ec24),
                            "seed42_delta_rmse": s_dr[42], "seed43_delta_rmse": s_dr[43], "seed44_delta_rmse": s_dr[44], "seed_rmse_dirs": "/".join(_dir_sign(s_dr[s]) for s in SEEDS),
                            "n_seeds_rmse_up": sum(1 for s in SEEDS if s_dr[s] > 0.0), "seed42_delta_r": s_dc[42], "seed43_delta_r": s_dc[43], "seed44_delta_r": s_dc[44],
                            "seed_r_dirs": "/".join(_dir_sign(s_dc[s]) for s in SEEDS), "n_seeds_r_down": sum(1 for s in SEEDS if s_dc[s] is not None and s_dc[s] < 0.0),
                            "n_members_rmse_up": sum(1 for d in m_dr if d > 0.0), "n_members_r_down": sum(1 for d in m_dc if d is not None and d < 0.0),
                            "member_rmse_dirs": "/".join(_dir_sign(d) for d in m_dr), "member_r_dirs": "/".join(_dir_sign(d) for d in m_dc)})
    return {"curves": curves_rows, "deltas": deltas_rows, "members": members_rows}

def _parse_int_cell(raw: str, ctx: str) -> int: _req(bool(_INT_RE.match(raw)), "bad int %r in %s" % (raw, ctx)); return int(raw)
def _parse_float_cell(raw: str, allow_blank: bool, ctx: str) -> Optional[float]:
    if raw == "": _req(allow_blank, "blank in %s" % ctx); return None
    _req(raw == raw.strip() and raw.lower() not in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "none"), "bad float %r in %s" % (raw, ctx))
    val = float(raw); _req(math.isfinite(val), "non-finite %r in %s" % (raw, ctx)); return val
def _audit_csv_table(path: Path, header: Sequence[str], key_cols: Sequence[str], int_cols: Set[str], float_cols: Set[str], opt_float_cols: Set[str], expected_rows: Sequence[Mapping[str, Any]], metric_atol: float) -> Tuple[int, float]:
    _req(path.is_file() and path.stat().st_size > 0, "missing or empty %s" % path.name)
    with path.open("r", encoding="utf-8", newline="") as fh: raw_rows = list(csv.reader(fh))
    _req(len(raw_rows) >= 1 and raw_rows[0] == list(header), "%s header mismatch" % path.name)
    exp_map, seen, max_dev = {tuple(r[k] for k in key_cols): r for r in expected_rows}, set(), 0.0
    for idx, row in enumerate(raw_rows[1:], start=2):
        ctx = "%s:%d" % (path.name, idx); _req(len(row) == len(header), "%s col count" % ctx); parsed = dict(zip(header, row))
        key = tuple(_parse_int_cell(parsed[k], ctx) if k in int_cols else parsed[k] for k in key_cols)
        _req(key not in seen and key in exp_map, "%s duplicate or unexpected key" % ctx); seen.add(key); want = exp_map[key]
        for col in header:
            rv = parsed[col]
            if col in int_cols: _req(_parse_int_cell(rv, ctx) == int(want[col]), "%s.%s int mismatch" % (ctx, col))
            elif col in float_cols or col in opt_float_cols:
                gf, wf = _parse_float_cell(rv, col in opt_float_cols, "%s.%s" % (ctx, col)), want[col]
                if wf is None: _req(gf is None, "%s.%s expected blank" % (ctx, col))
                else: _req(gf is not None, "%s.%s unexpected blank" % (ctx, col)); diff = abs(float(gf) - float(wf)); max_dev = max(max_dev, diff); _req(diff <= metric_atol, "%s.%s mismatch %.3e" % (ctx, col, diff))
            else: _req(rv == str(want[col]), "%s.%s string mismatch" % (ctx, col))
    _req(seen == set(exp_map.keys()), "%s missing rows (%d/%d)" % (path.name, len(seen), len(exp_map))); return len(seen), max_dev
def audit_score_csvs(scores_dir: Path, expected: Mapping[str, Sequence[Mapping[str, Any]]], metric_atol: float) -> Tuple[Dict[str, int], Dict[str, float]]:
    _req(scores_dir.is_dir(), "--scores is not a directory")
    specs = (("deltas", "deltas.csv", DELTAS_CSV_HEADER, ("variant", "lead_group", "eval_group"), {"n_cells", "n_members", "n_years", "n_seeds_rmse_up", "n_seeds_r_down", "n_members_rmse_up", "n_members_r_down"}, {"rmse_ep8", "rmse_ep24", "delta_rmse", "seed42_delta_rmse", "seed43_delta_rmse", "seed44_delta_rmse"}, {"r_ep8", "r_ep24", "delta_r", "seed42_delta_r", "seed43_delta_r", "seed44_delta_r"}),
             ("curves", "curves.csv", CURVES_CSV_HEADER, ("variant", "lead_group", "eval_group", "epoch"), {"epoch", "n_cells", "n_members", "n_years"}, {"rmse"}, {"r"}),
             ("members", "members.csv", MEMBERS_CSV_HEADER, ("variant", "lead_group", "eval_group", "member_id"), {"member_id", "n_cells", "n_years"}, {"rmse_ep8", "rmse_ep24", "delta_rmse"}, {"r_ep8", "r_ep24", "delta_r"}))
    counts, devs = {}, {}
    for name, fn, hdr, kc, ic, fc, ofc in specs: counts[name], devs[name] = _audit_csv_table(scores_dir / fn, hdr, kc, ic, fc, ofc, expected[name], metric_atol)
    return counts, devs

# --------------------------------------------------------------------------- lazy NumPy / SciPy / PyTorch replay
def _load_cmip5_eval_arrays(data_dir: Path, splits: Mapping[str, Any]) -> Tuple[Any, Any, Dict[int, int]]:
    import numpy as np
    from scipy.io import netcdf_file
    def _read_var(ds: Any, name: str, want_shape: Optional[Tuple[int, ...]] = None, ridx: Any = None, squeeze: bool = False) -> Any:
        _req(name in ds.variables, "missing %s" % name); v = ds.variables[name]
        try: shp = v.shape; arr = None if (want_shape is not None and shp != want_shape) else (np.array(v.data[ridx], dtype=np.float32, copy=True) if ridx is not None else (np.array(v.data[:, :, 0, 0], dtype=np.float32, copy=True) if squeeze else np.array(v.data, copy=True)))
        finally: del v
        if want_shape is not None: _req(shp == want_shape and arr is not None, "%s shape mismatch" % name)
        return arr
    in_path, lbl_path = data_dir / INPUT_FILE, data_dir / LABEL_FILE; _req(in_path.is_file() and lbl_path.is_file(), "missing CMIP5 NetCDF")
    total_rows, unique_rows = int(splits["total_rows"]), sorted({r for g in EVAL_GROUPS for r in splits[g]["rows"]})
    row_to_idx, ridx = {r: i for i, r in enumerate(unique_rows)}, np.asarray(unique_rows, dtype=np.int64)
    with netcdf_file(str(in_path), "r", mmap=True) as ds:
        for ax, want in (("lev", np.arange(1, 37)), ("lat", np.arange(-55, 61, 5)), ("lon", np.arange(0, 360, 5))): _req(bool(np.array_equal(_read_var(ds, ax), want)), "%s axis mismatch" % ax)
        raw_x = np.empty((len(unique_rows), RECORD_MONTHS, 2, 24, 72), dtype=np.float32)
        for ci, ch in enumerate(CHANNELS): raw_x[:, :, ci] = _read_var(ds, ch, (total_rows, RECORD_MONTHS, 24, 72), ridx=ridx)
    _req(bool(np.isfinite(raw_x).all()) and float(np.max(np.abs(raw_x))) <= MAX_ABS, "bad values in %s" % INPUT_FILE)
    # NetCDF variable "pr" is the archived Nino3.4 3-month label, NOT precipitation.
    with netcdf_file(str(lbl_path), "r", mmap=True) as ds:
        _req(bool(np.array_equal(_read_var(ds, "lev"), np.arange(1, 13))), "label lev axis mismatch")
        raw_y = _read_var(ds, "pr", (total_rows, 12, 1, 1), squeeze=True)
    _req(bool(np.isfinite(raw_y).all()) and float(np.max(np.abs(raw_y))) <= MAX_ABS, "bad values in %s" % LABEL_FILE)
    return raw_x, raw_y, row_to_idx
def _load_model_strict(variant: str, weight_path: Path) -> Any:
    import torch
    if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
    from models.lead_controls import make_model
    _req(weight_path.is_file() and weight_path.stat().st_size > 0, "missing or empty %s" % WEIGHTS_FILE)
    model = make_model(variant); _req(sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()) == EXPECTED_PARAMS[variant], "param count")
    sd = torch.load(str(weight_path), map_location="cpu", weights_only=True); _req(isinstance(sd, Mapping), "%s not state_dict" % WEIGHTS_FILE)
    model.load_state_dict(sd, strict=True)
    _ok = lambda t: bool(torch.isfinite(t.real).all().item() and torch.isfinite(t.imag).all().item()) if t.is_complex() else bool(torch.isfinite(t).all().item())
    for name, p in model.named_parameters(): _req(_ok(p), "non-finite parameter %s" % name)
    for name, b in model.named_buffers():
        if b.is_floating_point() or b.is_complex(): _req(_ok(b), "non-finite buffer %s" % name)
    return model.eval()
def _predict_batches(model: Any, x_np: Any) -> Any:
    import numpy as np, torch
    x, outs = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)), []
    with torch.inference_mode():
        for a in range(0, int(x.shape[0]), EVAL_BATCH_SIZE):
            xb = x[a:a + EVAL_BATCH_SIZE]; p = model(xb); _req(p.ndim == 1 and int(p.shape[0]) == int(xb.shape[0]), "replay shape")
            outs.append(p.detach().cpu().numpy().astype(np.float64))
    arr = np.concatenate(outs); _req(arr.shape == (int(x.shape[0]),) and bool(np.isfinite(arr).all()), "non-finite replay prediction"); return arr

def _verify_curves_and_replay_task(rd: Path, task: TaskSpec, info: Mapping[str, Any], cal: Mapping[str, Any], splits: Mapping[str, Any], raw_x: Any, raw_y: Any, row_to_idx: Mapping[int, int], atol: float, max_replay: Dict[str, float]) -> Tuple[Dict[str, List[List[float]]], Dict[str, List[List[List[float]]]]]:
    import numpy as np
    npz_path = rd / CURVES_FILE; _req(npz_path.is_file() and npz_path.stat().st_size > 0, "%s missing %s" % (task.run_rel, CURVES_FILE))
    with np.load(str(npz_path), allow_pickle=False) as npz: _req(set(npz.files) == set(CURVE_NPZ_KEYS), "%s curves.npz keys" % task.run_rel); arrs = {k: np.array(npz[k], copy=True) for k in CURVE_NPZ_KEYS}
    cs = info.get("curves_summary")
    _req(np.issubdtype(arrs["epochs"].dtype, np.integer) and bool(np.array_equal(arrs["epochs"], np.asarray(CHECKPOINT_EPOCHS))) and isinstance(cs, dict) and set(cs.keys()) == ({"epochs"} | set(EVAL_GROUPS)) and _int_list_eq(cs.get("epochs"), CHECKPOINT_EPOCHS), "%s curves invalid" % task.run_rel)
    model, (s0, s1), col, truth_out, pred_out = _load_model_strict(task.variant, rd / WEIGHTS_FILE), cal["input_slice"], cal["col"], {}, {}
    for g in EVAL_GROUPS:
        n_m, n_y = int(splits[g]["n_members"]), int(splits[g]["n_years"])
        mems, locs, rows2d, truth, pred = (arrs["%s_%s" % (g, s)] for s in ("members", "local_rows", "rows", "truth", "pred"))
        _req(np.issubdtype(mems.dtype, np.integer) and bool(np.array_equal(mems, np.asarray(splits[g]["members"]))) and np.issubdtype(locs.dtype, np.integer) and bool(np.array_equal(locs, np.asarray(splits[g]["local_rows"]))) and np.issubdtype(rows2d.dtype, np.integer) and bool(np.array_equal(rows2d, np.asarray(splits[g]["rows_2d"])))
             and all(int(rows2d[mi, yi]) // MEMBER_ROWS == int(mems[mi]) - 1 and int(rows2d[mi, yi]) % MEMBER_ROWS == int(locs[yi]) for mi in range(n_m) for yi in range(n_y))
             and np.issubdtype(truth.dtype, np.floating) and truth.shape == (n_m, n_y) and bool(np.isfinite(truth).all()) and np.issubdtype(pred.dtype, np.floating) and pred.shape == (len(CHECKPOINT_EPOCHS), n_m, n_y) and bool(np.isfinite(pred).all()), "%s %s arrays" % (task.run_rel, g))
        t_err = float(np.max(np.abs(truth.astype(np.float64) - raw_y[splits[g]["rows"], col].reshape(n_m, n_y).astype(np.float64))))
        _req(math.isfinite(t_err) and t_err <= TRUTH_TOL, "%s %s truth mismatch %.3e" % (task.run_rel, g, t_err))
        t_list, p_list, cg = truth.tolist(), pred.tolist(), cs[g]
        _req(all(math.sqrt(sum((x - sum(rt) / float(n_y)) ** 2 for x in rt) / float(n_y)) > TINY for rt in t_list) and isinstance(cg, dict) and set(cg.keys()) == {"rmse", "r"} and isinstance(cg["rmse"], list) and len(cg["rmse"]) == len(CHECKPOINT_EPOCHS) and isinstance(cg["r"], list) and len(cg["r"]) == len(CHECKPOINT_EPOCHS), "%s %s truth/summary" % (task.run_rel, g))
        for ei in range(len(CHECKPOINT_EPOCHS)):
            rm, rv = member_equal_metrics(p_list[ei], t_list)
            _req(_is_num(cg["rmse"][ei]) and abs(float(cg["rmse"][ei]) - rm) <= CURVE_SUMMARY_TOL and (cg["r"][ei] is None if rv is None else (_is_num(cg["r"][ei]) and abs(float(cg["r"][ei]) - rv) <= CURVE_SUMMARY_TOL)), "%s %s summary" % (task.run_rel, g))
        # Replay FINAL epoch-24 weights (model.pt) ONLY against curves.npz["{g}_pred"][-1].
        r_err = float(np.max(np.abs(_predict_batches(model, raw_x[[row_to_idx[r] for r in splits[g]["rows"]], s0:s1]).reshape(n_m, n_y) - pred[-1].astype(np.float64))))
        max_replay[g], max_replay["overall"] = max(max_replay[g], r_err), max(max_replay["overall"], r_err)
        _req(math.isfinite(r_err) and r_err <= atol, "%s %s epoch-24 replay mismatch %.3e" % (task.run_rel, g, r_err)); truth_out[g], pred_out[g] = t_list, p_list
    return truth_out, pred_out

def run_audit(runs_root: Path, data_dir: Path, scores_dir: Path, atol: float = 2e-5, metric_atol: float = 1e-9) -> Dict[str, Any]:
    _req(_is_num(atol) and float(atol) >= 0.0 and _is_num(metric_atol) and float(metric_atol) >= 0.0, "bad tolerances")
    verify_runs_layout(runs_root); splits, tasks = build_splits(), expected_tasks()
    cal_map = {(l, m): calendar_spec(l, m) for l in LEADS for m in START_MONTHS}
    gap_map = {(l, m): verify_physical_month_isolation(l, m, splits["train"]["local_rows"], splits["time_val"]["local_rows"]) for l in LEADS for m in START_MONTHS}
    import torch; torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try: torch.set_num_interop_threads(1)
        except RuntimeError: pass
    raw_x, raw_y, row_to_idx = _load_cmip5_eval_arrays(data_dir, splits)
    max_replay: Dict[str, float] = {**{g: 0.0 for g in EVAL_GROUPS}, "overall": 0.0}; cell_truth, cell_preds, expected_sha = {}, {}, None
    for task in tasks:
        rd = runs_root / task.run_rel; _req(rd.is_dir() and not (rd / "failed.json").exists(), "%s missing or has failed.json" % task.run_rel)
        info = load_json_strict(rd / "run.json"); dig = validate_run_manifest(info, task, cal_map[(task.lead, task.month)], splits, gap_map[(task.lead, task.month)], expected_sha)
        expected_sha = dig if expected_sha is None else expected_sha
        t_map, p_map = _verify_curves_and_replay_task(rd, task, info, cal_map[(task.lead, task.month)], splits, raw_x, raw_y, row_to_idx, float(atol), max_replay)
        for g in EVAL_GROUPS:
            ckey = (task.lead, task.month, g)
            if ckey not in cell_truth: cell_truth[ckey] = t_map[g]
            else: _req(all(abs(a - b) <= TRUTH_TOL for ra, rb in zip(t_map[g], cell_truth[ckey]) for a, b in zip(ra, rb)), "%s %s truth differs" % (task.run_rel, g))
            cell_preds[(task.variant, task.lead, task.month, task.seed, g)] = p_map[g]
    row_counts, score_devs = audit_score_csvs(scores_dir, aggregate_scores(cell_truth, cell_preds, splits), float(metric_atol))
    return {"tasks": len(tasks), "weights_replayed": len(tasks), "replayed_epoch": EPOCHS, "saved_curves_only_epochs": SAVED_ONLY_EPOCHS, "max_replay": max_replay, "score_devs": score_devs, "row_counts": row_counts}
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Read-only CMIP5 member-holdout audit (epoch-24 weight replay only; saved-curve score check).")
    for flag, kw in (("--runs-root", {"type": Path, "default": Path("runs/member-v1")}), ("--data", {"type": Path, "default": Path("data")}), ("--scores", {"type": Path, "default": Path("runs/member-scores-v1")}), ("--atol", {"type": float, "default": 2e-5}), ("--metric-atol", {"type": float, "default": 1e-9})): ap.add_argument(flag, **kw)
    return ap
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try: res = run_audit(args.runs_root, args.data, args.scores, atol=args.atol, metric_atol=args.metric_atol)
    except Exception as exc: print("FAIL: %s" % (sanitize_message(str(exc)) or type(exc).__name__), file=sys.stderr); return 1
    mr, sd, rc = res["max_replay"], res["score_devs"], res["row_counts"]
    print("PASS: tasks=%d/%d replayed_epoch=24_only saved_curves_only_epochs=4,8,12,16,20 weights_replayed=%d max_replay(overall=%.3e train_mon=%.3e time_val=%.3e member_val=%.3e member_late=%.3e) max_score_dev(deltas=%.3e curves=%.3e members=%.3e) rows(deltas=%d curves=%d members=%d)"
          % (res["tasks"], res["tasks"], res["weights_replayed"], mr["overall"], mr["train_mon"], mr["time_val"], mr["member_val"], mr["member_late"], sd["deltas"], sd["curves"], sd["members"], rc["deltas"], rc["curves"], rc["members"]))
    return 0
if __name__ == "__main__": raise SystemExit(main())
