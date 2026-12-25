"""Independent read-only replay audit for lead controls (C) and transfer curves (B).
Re-reads raw NetCDF via SciPy, derives calendar windows, validates run.json manifests,
loads CPU weights strictly, replays predictions within atol, writes summary/failures only.
Lazy-imports numpy/scipy/torch and only models.lead_controls / models.factorial from repo.
"""
import argparse, csv, json, math, os, re, sys
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

REPO_ROOT, SCHEMA_VERSION = Path(__file__).resolve().parents[1], "replay_lead_controls_v1"
CONTROLS_VARIANTS = ("ham30", "cnn_tf", "drop_tf", "fno_tf", "early_fno")
CONTROLS_LEADS, TRANSFER_LEADS = (3, 7, 12, 15, 18, 21, 23), tuple(range(2, 24))
MONTHS_OF_YEAR, SEEDS = tuple(range(1, 13)), (42, 43, 44)
CHECKPOINT_EPOCHS, TRANSFER_CHECKPOINTS = (4, 8, 12, 16, 20, 24), (0, 1, 3, 5, 10, 20)
TRANSFER_CKPT_KEYS = tuple("ep%02d" % ep for ep in TRANSFER_CHECKPOINTS)
CURVE_NPZ_KEYS = ("epochs", "soda_rows", "soda_truth", "soda_pred", "cmip5_rows", "cmip5_truth", "cmip5_pred")
EXPECTED_PARAMS, TRANSFER_PARAMS = {"ham30": 117511, "cnn_tf": 43165, "drop_tf": 75155, "fno_tf": 75155, "early_fno": 66491}, 75155
# Production NetCDF layout constants (synthetic tests may patch CMIP5_* only).
CMIP5_ROWS, CMIP5_SEGMENT, CMIP5_PER_MEMBER = 2961, 141, 20
SODA_ROWS, GODAS_ROWS, GODAS_SKIP, GODAS_EVAL_ROWS, GODAS_YEARS = 100, 36, 2, 34, tuple(range(1984, 2018))
TRAIN_ROWS, GAP_ROWS, VAL_ROWS = tuple(range(0, 74)), tuple(range(74, 77)), tuple(range(77, 100))
TRAIN_YEARS, VAL_YEARS = tuple(1873 + r for r in TRAIN_ROWS), tuple(1873 + r for r in VAL_ROWS)
RECORD_MONTHS, INPUT_MONTHS, BATCH_SIZE, MAX_ABS, TINY, CURVE_METRIC_TOL, CKPT_METRIC_TOL = 36, 3, 20, 100.0, 1e-12, 1e-6, 1e-7
INPUT_FILES = {"CMIP5": "CMIP5.input.36mon.1861_2001.nc", "SODA": "SODA.input.36mon.1871_1970.nc", "GODAS": "GODAS.input.36mon.1980_2015.nc"}
LABEL_FILES = {"CMIP5": "CMIP5.label.12mon.1863_2003.nc", "SODA": "SODA.label.12mon.1873_1972.nc", "GODAS": "GODAS.label.12mn_3mv.1982_2017.nc"}
CHANNELS = {"CMIP5": ("sst1", "t300"), "SODA": ("sst", "t300"), "GODAS": ("sst", "t300")}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|~[\\/])[^\s'\"<>|]+|(?<![A-Za-z0-9_.:])/(?:[^\s/'\"<>|]+/)+[^\s/'\"<>|]*")
TaskSpec = NamedTuple("TaskSpec", [("variant", Optional[str]), ("lead", int), ("month", int), ("seed", int), ("task_id", int), ("run_rel", str)])

def _req(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _close(v: Any, want: float, tol: float = 1e-12) -> bool: return _is_num(v) and abs(float(v) - want) <= tol
def _int_list_eq(v: Any, want: Sequence[int]) -> bool: return isinstance(v, list) and len(v) == len(want) and all(_is_int(x) for x in v) and v == list(want)
def _sha256_file(path: Path) -> str: return sha256(path.read_bytes()).hexdigest()
def sanitize_message(text: str, limit: int = 240) -> str: return " ".join(_PATH_RE.sub("<path>", str(text)).split())[:limit]
def encode_task_id(lead: int, month: int, seed: int) -> int: return ((lead - 1) * 12 + (month - 1)) * 3 + (seed - 42)

def validate_out_dir(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    raw = Path(out_dir).expanduser(); resolved, archive = raw.resolve(), (Path(repo_root) / "results").resolve()
    _req(resolved != archive and archive not in resolved.parents, "refusing to write inside results/ archive")
    _req(not raw.exists() and not raw.is_symlink() and not resolved.exists(), "--out already exists; refusing to overwrite")
    return resolved

def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    tmp = path.parent / (".%s.tmp" % path.name)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
    except BaseException:
        tmp.unlink(missing_ok=True); raise

def expected_tasks(kind: str) -> List[TaskSpec]:
    if kind == "controls":
        return [TaskSpec(v, l, m, s, encode_task_id(l, m, s), "%s/L%02d-M%02d-S%d" % (v, l, m, s))
                for v in CONTROLS_VARIANTS for l in CONTROLS_LEADS for m in MONTHS_OF_YEAR for s in SEEDS]
    if kind == "transfer":
        return [TaskSpec(None, l, m, s, encode_task_id(l, m, s), "L%02d-M%02d-S%d" % (l, m, s))
                for l in TRANSFER_LEADS for m in MONTHS_OF_YEAR for s in SEEDS]
    raise ValueError("invalid kind: %r" % (kind,))

def shard_tasks(tasks: Sequence[TaskSpec], part: int, parts: int) -> List[TaskSpec]:
    _req(_is_int(parts) and parts >= 1 and _is_int(part) and 0 <= part < parts, "invalid --part/--parts")
    selected = [t for i, t in enumerate(tasks) if i % parts == part]
    _req(len(selected) > 0, "empty shard")
    return selected

def calendar_spec(lead: int, month: int) -> Dict[str, Any]:
    _req(_is_int(lead) and 2 <= lead <= 23 and _is_int(month) and 1 <= month <= 12, "invalid lead/month")
    k, first = month - 1, 24 + (month - 1)
    last_in = first + 1 - lead
    start, end = last_in - (INPUT_MONTHS - 1), last_in + 1
    _req(0 <= start and end <= RECORD_MONTHS and last_in < first and (first + 1) - last_in == lead, "bad calendar window")
    return {"input_slice": [start, end], "target_months": [(k + i) % 12 + 1 for i in range(3)], "col": k}
def verify_soda_no_overlap(lead: int, month: int) -> None:
    _req((1950 - 2) * 12 + calendar_spec(lead, month)["input_slice"][0] > 1946 * 12 + 11 + 2, "SODA overlap")
def cmip5_monitor_indices() -> List[int]:
    _req(CMIP5_ROWS >= 1 and CMIP5_SEGMENT >= 1 and CMIP5_PER_MEMBER >= 1 and CMIP5_ROWS % CMIP5_SEGMENT == 0, "bad CMIP5 layout")
    return [m * CMIP5_SEGMENT + r for m in range(CMIP5_ROWS // CMIP5_SEGMENT) for r in range(min(CMIP5_PER_MEMBER, CMIP5_SEGMENT))]

def load_json_strict(path: Path) -> Dict[str, Any]:
    def _reject(tok: str) -> None: raise ValueError("non-finite JSON constant %s in %s" % (tok, path.name))
    _req(path.is_file() and path.stat().st_size > 0, "missing or empty %s" % path.name)
    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)
    _req(isinstance(obj, dict), "%s top-level payload is not an object" % path.name)
    return obj

def read_pred_csv(path: Path, header: Sequence[str], years: Sequence[int]) -> Dict[str, Any]:
    import numpy as np
    _req(path.is_file() and path.stat().st_size > 0, "missing or empty %s" % path.name)
    with path.open("r", encoding="utf-8", newline="") as fh: rows = list(csv.reader(fh))
    _req(rows[:1] == [list(header)] and len(rows) == len(years) + 1, "%s header/row count" % path.name)
    cols: Dict[str, List[float]] = {k: [] for k in header[1:]}
    for idx, row in enumerate(rows[1:]):
        _req(len(row) == len(header) and row[0].isascii() and row[0].isdigit() and int(row[0]) == years[idx],
             "%s year mismatch at row %d" % (path.name, idx + 2))
        for key, raw in zip(header[1:], row[1:]):
            val = float(raw); _req(math.isfinite(val), "non-finite %s in %s" % (key, path.name))
            cols[key].append(val)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}

def compute_metrics_1d(pred: Any, truth: Any) -> Dict[str, Optional[float]]:
    import numpy as np
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    _req(p.ndim == 1 and p.shape == t.shape and p.size > 0 and bool(np.isfinite(p).all()) and bool(np.isfinite(t).all()), "bad metric vectors")
    mse = float(np.mean((p - t) ** 2))
    pd, td = p - float(np.mean(p)), t - float(np.mean(t))
    sp, st = math.sqrt(float(np.mean(pd * pd))), math.sqrt(float(np.mean(td * td)))
    return {"mse": mse, "rmse": math.sqrt(mse), "r": float(np.mean(pd * td)) / (sp * st) if (sp > TINY and st > TINY) else None}

def _read_nc(path: Path, expected_rows: int, rows: Sequence[int], channels: Optional[Tuple[str, str]] = None) -> Any:
    # For label files (channels is None), NetCDF "pr" is the archived Nino3.4 3-month label, NOT precipitation.
    import numpy as np
    from scipy.io import netcdf_file
    _req(path.is_file(), "missing NetCDF %s" % path.name)
    ridx = np.asarray(rows, dtype=np.int64)
    with netcdf_file(str(path), "r", mmap=True) as ds:
        if channels is not None:
            for k, w in (("lev", np.arange(1, 37)), ("lat", np.arange(-55, 61, 5)), ("lon", np.arange(0, 360, 5))):
                _req(bool(np.array_equal(np.array(ds.variables[k].data, copy=True), w)), "%s axis in %s" % (k, path.name))
            out = np.empty((len(ridx), RECORD_MONTHS, 2, 24, 72), dtype=np.float32)
            for ci, ch in enumerate(channels):
                var = ds.variables[ch]; _req(var.shape == (expected_rows, RECORD_MONTHS, 24, 72), "%s shape" % ch)
                out[:, :, ci] = var.data[ridx]; del var
        else:
            _req(bool(np.array_equal(np.array(ds.variables["lev"].data, copy=True), np.arange(1, 13))), "lev axis")
            var = ds.variables["pr"]; _req(var.shape == (expected_rows, 12, 1, 1), "pr shape")
            out = np.array(var.data[ridx, :, 0, 0], dtype=np.float32, copy=True); del var
    _req(bool(np.isfinite(out).all()) and float(np.max(np.abs(out))) <= MAX_ABS, "bad values in %s" % path.name)
    return out

def _load_model_strict(kind: str, variant: Optional[str], weight_path: Path) -> Any:
    import torch
    if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
    from models.factorial import SeasonalForecaster, count_parameters
    _req(weight_path.is_file() and weight_path.stat().st_size > 0, "missing or empty %s" % weight_path.name)
    if kind == "controls":
        from models.lead_controls import make_model
        _req(variant in EXPECTED_PARAMS, "invalid controls variant")
        model, want_params = make_model(str(variant)), EXPECTED_PARAMS[str(variant)]
    else:
        model, want_params = SeasonalForecaster("fno", "transformer", months=INPUT_MONTHS), TRANSFER_PARAMS
    _req(int(count_parameters(model, real_equivalent=True)) == want_params, "parameter count mismatch")
    sd = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    _req(isinstance(sd, Mapping), "%s payload is not a state_dict mapping" % weight_path.name)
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
        for a in range(0, int(x.shape[0]), BATCH_SIZE):
            xb = x[a:a + BATCH_SIZE]; p = model(xb)
            _req(p.ndim == 1 and int(p.shape[0]) == int(xb.shape[0]), "replay output shape")
            outs.append(p.detach().cpu().numpy().astype(np.float64))
    arr = np.concatenate(outs)
    _req(arr.shape == (int(x.shape[0]),) and bool(np.isfinite(arr).all()), "non-finite replay output")
    return arr

def _check_err(a: Any, b: Any, atol: float, dev: Dict[str, float], key: str, label: str, is_pred: bool = False) -> None:
    import numpy as np
    err = float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
    if math.isfinite(err):
        dev[key] = max(dev[key], err)
        if is_pred: dev["overall_pred"] = max(dev["overall_pred"], err)
    _req(math.isfinite(err) and err <= atol, "%s mismatch %.2e" % (label, err))
def _check_metric(got: Optional[float], want: Any, tol: float, dev: Dict[str, float], key: str, label: str) -> None:
    if want is None: _req(got is None, "%s expected None" % label); return
    _req(got is not None and _is_num(want), "%s non-numeric/None mismatch" % label)
    diff = abs(float(got) - float(want))
    if math.isfinite(diff): dev[key] = max(dev[key], diff)
    _req(diff <= tol, "%s mismatch %.2e" % (label, diff))
def _check_common(info: Dict[str, Any], task: TaskSpec, cal: Dict[str, Any], schema: str, ints: Sequence[Tuple[str, int]], flts: Sequence[Tuple[str, float]]) -> None:
    _req(info.get("schema_version") == schema and info.get("status") == "completed" and info.get("label_kind") == "3mv"
         and info.get("smoke", False) is False and info.get("synthetic", False) is False and info.get("error") is None
         and _int_list_eq(info.get("target_months"), cal["target_months"]) and _int_list_eq(info.get("input_slice"), cal["input_slice"]), "manifest header/calendar")
    for k, w in (("task_id", task.task_id), ("lead", task.lead), ("month", task.month), ("seed", task.seed), ("months", INPUT_MONTHS)) + tuple(ints):
        _req(_is_int(info.get(k)) and info[k] == w, "run.json %s" % k)
    for k, w in (("weight_decay", 0.0001), ("grad_clip", 1.0)) + tuple(flts): _req(_close(info.get(k), w), "run.json %s" % k)

def validate_controls_manifest(info: Dict[str, Any], task: TaskSpec, cal: Dict[str, Any], cmip_n: int) -> None:
    _req(info.get("smoke") is False and info.get("variant") == task.variant and info.get("train_label_source") == "archive_3mv"
         and info.get("godas_label_file") == LABEL_FILES["GODAS"], "controls manifest header")
    _check_common(info, task, cal, "lead_controls_v1",
                  (("n_eval", GODAS_EVAL_ROWS), ("pre_epochs", 24), ("ft_epochs", 10), ("pre_batch_size", 128),
                   ("ft_batch_size", BATCH_SIZE), ("parameters", EXPECTED_PARAMS[str(task.variant)])),
                  (("pre_lr", 0.002), ("ft_lr", 0.0005)))
    nt, mse, fin, pc = info.get("n_train"), info.get("train_mse"), info.get("final_train_mse"), info.get("pretrain_curves")
    _req(isinstance(nt, dict) and set(nt) == {"CMIP5", "SODA"} and _is_int(nt["CMIP5"]) and nt["CMIP5"] == CMIP5_ROWS
         and _is_int(nt["SODA"]) and nt["SODA"] == SODA_ROWS and info.get("weights") == {"pre": "pre.pt", "post": "post.pt"}
         and info.get("weights_saved_before_eval") is True and info.get("predictions_file") == "predictions.csv"
         and isinstance(mse, dict) and set(mse) == {"pre", "post"} and isinstance(fin, dict)
         and isinstance(pc, dict) and pc.get("file") == "pretrain_curves.npz" and _int_list_eq(pc.get("epochs"), CHECKPOINT_EPOCHS)
         and _is_int(pc.get("soda_n")) and pc["soda_n"] == SODA_ROWS and _is_int(pc.get("cmip5_subset_n"))
         and pc["cmip5_subset_n"] == cmip_n and _is_int(pc.get("cmip5_monitor_per_member"))
         and pc["cmip5_monitor_per_member"] == CMIP5_PER_MEMBER, "run.json controls fields")
    for st, n_ep in (("pre", 24), ("post", 10)):
        seq = mse[st]
        _req(isinstance(seq, list) and len(seq) == n_ep and all(_is_num(x) and float(x) >= 0.0 for x in seq)
             and _close(fin.get(st), float(seq[-1])), "train_mse %s" % st)

def validate_transfer_manifest(info: Dict[str, Any], task: TaskSpec, cal: Dict[str, Any]) -> None:
    _req(info.get("godas_accessed") is False and info.get("spatial") == "fno" and info.get("temporal") == "transformer", "transfer header")
    _check_common(info, task, cal, "transfer_curve_v1",
                  (("total_epochs", 20), ("batch_size", BATCH_SIZE), ("order_seed", task.seed + 1), ("parameters", TRANSFER_PARAMS)),
                  (("lr", 0.0005),))
    sp, mse, want_w = info.get("split"), info.get("train_mse"), {ck: ck + ".pt" for ck in TRANSFER_CKPT_KEYS}
    wsha, psha, cm = info.get("weights_sha256"), info.get("predictions_sha256"), info.get("checkpoint_metrics")
    _req(_int_list_eq(info.get("checkpoints"), TRANSFER_CHECKPOINTS)
         and isinstance(sp, dict) and set(sp) == {"train_years", "gap_years", "val_years", "n_train", "n_gap", "n_val"}
         and _int_list_eq(sp["train_years"], [1873, 1946]) and _int_list_eq(sp["gap_years"], [1947, 1949])
         and _int_list_eq(sp["val_years"], [1950, 1972]) and _is_int(sp["n_train"]) and sp["n_train"] == 74
         and _is_int(sp["n_gap"]) and sp["n_gap"] == 3 and _is_int(sp["n_val"]) and sp["n_val"] == 23
         and isinstance(mse, list) and len(mse) == 20 and all(_is_num(x) and float(x) >= 0.0 for x in mse)
         and info.get("weights") == want_w and info.get("predictions") == {"train": "train_predictions.csv", "val": "val_predictions.csv"}
         and isinstance(wsha, dict) and set(wsha) == set(want_w.values()) and all(isinstance(v, str) and bool(_HEX64.match(v)) for v in wsha.values())
         and isinstance(psha, dict) and set(psha) == {"train_predictions.csv", "val_predictions.csv"}
         and all(isinstance(v, str) and bool(_HEX64.match(v)) for v in psha.values())
         and isinstance(cm, dict) and set(cm) == set(TRANSFER_CKPT_KEYS)
         and all(isinstance(cm[ck], dict) and set(cm[ck]) == {"train_rmse", "train_r", "val_rmse", "val_r"} for ck in TRANSFER_CKPT_KEYS),
         "run.json transfer fields")

def _open_task(runs_root: Path, task: TaskSpec) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    rd = runs_root / task.run_rel
    _req(rd.is_dir() and not (rd / "failed.json").exists(), "run dir missing or failed.json present")
    return rd, calendar_spec(task.lead, task.month), load_json_strict(rd / "run.json")

def _verify_controls_task(runs_root: Path, task: TaskSpec, cache: Dict[str, Any], atol: float, dev: Dict[str, float]) -> int:
    import numpy as np
    rd, cal, info = _open_task(runs_root, task)
    cmip_rows = cache["cmip5_rows"]
    validate_controls_manifest(info, task, cal, len(cmip_rows))
    s0, s1, col = cal["input_slice"][0], cal["input_slice"][1], cal["col"]
    pred = read_pred_csv(rd / "predictions.csv", ("year", "truth", "pre", "post"), GODAS_YEARS)
    _check_err(pred["truth"], cache["godas_y"][:, col], atol, dev, "godas_truth", "GODAS truth")
    pre_m = _load_model_strict("controls", task.variant, rd / "pre.pt")
    _check_err(_predict_batches(pre_m, cache["godas_x"][:, s0:s1]), pred["pre"], atol, dev, "godas_pre", "pre", True)
    npz_path = rd / "pretrain_curves.npz"
    _req(npz_path.is_file() and npz_path.stat().st_size > 0, "missing or empty pretrain_curves.npz")
    with np.load(str(npz_path), allow_pickle=False) as npz:
        _req(set(npz.files) == set(CURVE_NPZ_KEYS), "pretrain_curves.npz keys")
        arrs = {k: np.array(npz[k], copy=True) for k in CURVE_NPZ_KEYS}
    n_ck, n_cmip = len(CHECKPOINT_EPOCHS), len(cmip_rows)
    for k, w in (("epochs", CHECKPOINT_EPOCHS), ("soda_rows", range(SODA_ROWS)), ("cmip5_rows", cmip_rows)):
        _req(np.issubdtype(arrs[k].dtype, np.integer) and bool(np.array_equal(arrs[k], np.asarray(w))), "npz %s" % k)
    for k, shp in (("soda_truth", (SODA_ROWS,)), ("soda_pred", (n_ck, SODA_ROWS)), ("cmip5_truth", (n_cmip,)), ("cmip5_pred", (n_ck, n_cmip))):
        _req(np.issubdtype(arrs[k].dtype, np.floating) and arrs[k].shape == shp and bool(np.isfinite(arrs[k]).all()), "npz %s" % k)
    pc = info["pretrain_curves"]
    for prefix, pk, tk in (("soda", "soda_pred", "soda_truth"), ("cmip5_subset", "cmip5_pred", "cmip5_truth")):
        for mname in ("mse", "rmse", "r"): _req(isinstance(pc.get("%s_%s" % (prefix, mname)), list) and len(pc["%s_%s" % (prefix, mname)]) == n_ck, "curve len")
        for i in range(n_ck):
            m = compute_metrics_1d(arrs[pk][i], arrs[tk])
            for mname in ("mse", "rmse", "r"): _check_metric(m[mname], pc["%s_%s" % (prefix, mname)][i], CURVE_METRIC_TOL, dev, "curve_metrics", "%s_%s" % (prefix, mname))
    for a, b, dk, lbl, ip in ((arrs["soda_truth"], cache["soda_y"][:, col], "curve_soda_truth", "curve SODA truth", False),
                              (arrs["cmip5_truth"], cache["cmip5_y"][:, col], "curve_cmip5_truth", "curve CMIP5 truth", False),
                              (_predict_batches(pre_m, cache["soda_x"][:, s0:s1]), arrs["soda_pred"][-1], "curve_soda_last_pred", "curve SODA last", True),
                              (_predict_batches(pre_m, cache["cmip5_x"][:, s0:s1]), arrs["cmip5_pred"][-1], "curve_cmip5_last_pred", "curve CMIP5 last", True)):
        _check_err(a, b, atol, dev, dk, lbl, ip)
    post_m = _load_model_strict("controls", task.variant, rd / "post.pt")
    _check_err(_predict_batches(post_m, cache["godas_x"][:, s0:s1]), pred["post"], atol, dev, "godas_post", "post", True)
    return 2

def _verify_transfer_task(runs_root: Path, task: TaskSpec, cache: Dict[str, Any], atol: float, dev: Dict[str, float]) -> int:
    rd, cal, info = _open_task(runs_root, task)
    verify_soda_no_overlap(task.lead, task.month)
    validate_transfer_manifest(info, task, cal)
    s0, s1, col = cal["input_slice"][0], cal["input_slice"][1], cal["col"]
    header, tr_p, va_p = ("year", "truth") + TRANSFER_CKPT_KEYS, rd / "train_predictions.csv", rd / "val_predictions.csv"
    tr_csv, va_csv = read_pred_csv(tr_p, header, TRAIN_YEARS), read_pred_csv(va_p, header, VAL_YEARS)
    _req(_sha256_file(tr_p) == info["predictions_sha256"]["train_predictions.csv"]
         and _sha256_file(va_p) == info["predictions_sha256"]["val_predictions.csv"], "predictions_sha256 mismatch")
    _check_err(tr_csv["truth"], cache["soda_y"][list(TRAIN_ROWS), col], atol, dev, "soda_train_truth", "SODA train truth")
    _check_err(va_csv["truth"], cache["soda_y"][list(VAL_ROWS), col], atol, dev, "soda_val_truth", "SODA val truth")
    x_tr, x_va = cache["soda_x"][list(TRAIN_ROWS), s0:s1], cache["soda_x"][list(VAL_ROWS), s0:s1]
    for ck in TRANSFER_CKPT_KEYS:
        wpath = rd / (ck + ".pt")
        _req(wpath.is_file() and _sha256_file(wpath) == info["weights_sha256"][ck + ".pt"], "weights_sha256 %s" % ck)
        model = _load_model_strict("transfer", None, wpath)
        _check_err(_predict_batches(model, x_tr), tr_csv[ck], atol, dev, "soda_train_pred", ck + " train", True)
        _check_err(_predict_batches(model, x_va), va_csv[ck], atol, dev, "soda_val_pred", ck + " val", True)
        cm, m_tr, m_va = info["checkpoint_metrics"][ck], compute_metrics_1d(tr_csv[ck], tr_csv["truth"]), compute_metrics_1d(va_csv[ck], va_csv["truth"])
        for got, want, lbl in ((m_tr["rmse"], cm["train_rmse"], "train_rmse"), (m_tr["r"], cm["train_r"], "train_r"),
                               (m_va["rmse"], cm["val_rmse"], "val_rmse"), (m_va["r"], cm["val_r"], "val_r")):
            _check_metric(got, want, CKPT_METRIC_TOL, dev, "checkpoint_metrics", ck + " " + lbl)
    return len(TRANSFER_CKPT_KEYS)

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Independent read-only replay audit for controls (C) / transfer (B).")
    ap.add_argument("--kind", choices=("controls", "transfer"), required=True)
    for flag, kw in (("--runs-root", {"type": Path, "required": True}), ("--data", {"type": Path, "default": Path("data")}),
                     ("--part", {"type": int, "default": 0}), ("--parts", {"type": int, "default": 1}),
                     ("--out", {"type": Path, "required": True}), ("--atol", {"type": float, "default": 2e-5})):
        ap.add_argument(flag, **kw)
    return ap

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        _req(_is_num(args.atol) and float(args.atol) >= 0.0, "--atol must be finite and >= 0")
        all_tasks, out_dir = expected_tasks(args.kind), validate_out_dir(args.out)
        shard = shard_tasks(all_tasks, args.part, args.parts); out_dir.mkdir(parents=True, exist_ok=False)
    except Exception as exc:
        print("FAIL: %s" % sanitize_message(str(exc)), file=sys.stderr); return 1
    dev_keys = (("godas_truth", "godas_pre", "godas_post", "curve_soda_truth", "curve_soda_last_pred",
                 "curve_cmip5_truth", "curve_cmip5_last_pred", "curve_metrics", "overall_pred") if args.kind == "controls"
                else ("soda_train_truth", "soda_val_truth", "soda_train_pred", "soda_val_pred", "checkpoint_metrics", "overall_pred"))
    dev, failures, passed, checked, weights_replayed, godas_loaded = {k: 0.0 for k in dev_keys}, [], 0, 0, 0, False
    try:
        _req(args.runs_root.is_dir(), "--runs-root is not a directory")
        import torch
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            try: torch.set_num_interop_threads(1)
            except RuntimeError: pass
        cache: Dict[str, Any] = {}; sources: List[Tuple[str, str, int, Sequence[int]]] = [("soda", "SODA", SODA_ROWS, range(SODA_ROWS))]
        if args.kind == "controls":
            c_rows = cmip5_monitor_indices(); cache["cmip5_rows"] = c_rows
            sources += [("godas", "GODAS", GODAS_ROWS, range(GODAS_SKIP, GODAS_ROWS)), ("cmip5", "CMIP5", CMIP5_ROWS, c_rows)]
        for pfx, key, nrows, rows in sources:
            if key == "GODAS": godas_loaded = True
            cache[pfx + "_x"] = _read_nc(args.data / INPUT_FILES[key], nrows, rows, CHANNELS[key])
            cache[pfx + "_y"] = _read_nc(args.data / LABEL_FILES[key], nrows, rows)
        verify = _verify_controls_task if args.kind == "controls" else _verify_transfer_task
        for task in shard:
            checked += 1
            try: weights_replayed += verify(args.runs_root, task, cache, float(args.atol), dev); passed += 1
            except Exception as exc: failures.append({"task": task.run_rel, "task_id": task.task_id, "error": sanitize_message(str(exc))})
    except Exception as exc:
        failures.append({"task": "__global__", "task_id": None, "error": sanitize_message(str(exc))})
    ok = len(failures) == 0 and passed == len(shard) and passed > 0
    summary = {"schema_version": SCHEMA_VERSION, "kind": args.kind, "status": "PASS" if ok else "FAIL", "part": args.part,
               "parts": args.parts, "expected_total": len(all_tasks), "shard_tasks": len(shard), "checked_tasks": checked,
               "passed_tasks": passed, "failed_tasks": len(failures), "weights_replayed": weights_replayed,
               "atol": float(args.atol), "godas_loaded": godas_loaded, "max_deviations": dev, "failures_file": "failures.json"}
    atomic_write_json(out_dir / "failures.json", failures); atomic_write_json(out_dir / "summary.json", summary)
    print("%s: kind=%s part=%d/%d passed=%d/%d failed=%d weights=%d godas_loaded=%s max_pred=%.3e" % (
        summary["status"], args.kind, args.part, args.parts, passed, len(shard), len(failures), weights_replayed, godas_loaded, dev["overall_pred"]))
    return 0 if ok else 1

if __name__ == "__main__": raise SystemExit(main())
