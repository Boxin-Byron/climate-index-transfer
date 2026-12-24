"""Read-only independent replay audit for the 18-run DJF Niño3.4 factorial grid.

Verifies GODAS NetCDF inputs/labels, 18 run.json manifests/hashes, 54 CPU weight
replays, and 18 stage ensemble metrics (r, rmse_C); never trains or writes files.
"""
import argparse, csv, json, math, sys
from hashlib import sha256
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.io import netcdf_file
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from models.factorial import SeasonalForecaster  # noqa: E402

SPATIALS, TEMPORALS, SEEDS = ("cnn", "unet", "fno"), ("lstm", "transformer"), (42, 43, 44)
STAGES, YEARS = ("pre", "post", "scratch"), tuple(range(1984, 2018))
N_YEARS, MONTHS, LEAD, DJF_CENTER, DJF_LEV = len(YEARS), 3, 7, 13, 12


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)

def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

def _pos_int(raw: str, name: str) -> int:
    _req(isinstance(raw, str) and raw.isascii() and raw.isdigit(), f"Invalid int for {name}: {raw!r}")
    return int(raw)

def _fin_flt(raw: str, name: str) -> float:
    val = float(raw)
    _req(math.isfinite(val), f"Non-finite float for {name}: {raw!r}")
    return val

def _read_godas_label(path: Path) -> np.ndarray:
    # Archived DL_ENSO NetCDF label files store the Niño3.4 anomaly label under key "pr" (NOT precipitation).
    with netcdf_file(str(path), "r", mmap=False) as ds:
        _req(np.array_equal(np.asarray(ds.variables["lev"].data), np.arange(1, 13)), f"Unexpected lev in {path.name}")
        var = ds.variables["pr"]
        _req(var.shape == (36, 12, 1, 1), f"Unexpected label shape in {path.name}: {var.shape}")
        return np.array(var.data[:, :, 0, 0], dtype=np.float32, copy=True)


def load_godas(data_dir: Path) -> Tuple[torch.Tensor, np.ndarray, bool]:
    # DJF center = Jan(Y+1) = month 13; lead=7 -> last input month = 6 (Jun, Year 3 -> slice 27:30).
    in_end = 24 + (DJF_CENTER - LEAD)
    in_start, rows = in_end - MONTHS, slice(2, 36)  # Year 3 = 1982..2017; eval 1984..2017 = rows 2..35.
    _req((in_start, in_end) == (27, 30), f"Derived DJF input slice mismatch: {(in_start, in_end)}")
    in_path = data_dir / "GODAS.input.36mon.1980_2015.nc"
    with netcdf_file(str(in_path), "r", mmap=False) as ds:
        for k, exp in (("lev", np.arange(1, 37)), ("lat", np.arange(-55, 61, 5)), ("lon", np.arange(0, 360, 5))):
            _req(np.array_equal(np.asarray(ds.variables[k].data), exp), f"Unexpected {k} in {in_path.name}")
        x = np.empty((N_YEARS, MONTHS, 2, 24, 72), dtype=np.float32)
        for ch, key in enumerate(("sst", "t300")):
            var = ds.variables[key]
            _req(var.shape == (36, 36, 24, 72), f"Unexpected {key} shape in {in_path.name}: {var.shape}")
            x[:, :, ch] = var.data[rows, in_start:in_end]
    _req(bool(np.isfinite(x).all()) and float(np.max(np.abs(x))) <= 100.0, f"Invalid inputs in {in_path.name}")
    lbl_path, alt_path = data_dir / "GODAS.label.12mn_3mv.1982_2017.nc", data_dir / "GODAS.label.12mon.1982_2017.nc"
    y_all, alt_checked = _read_godas_label(lbl_path), alt_path.exists()
    if alt_checked:
        _req(np.array_equal(y_all, _read_godas_label(alt_path)), f"Label mismatch: {lbl_path.name} vs {alt_path.name}")
    y_djf = np.ascontiguousarray(y_all[rows, DJF_LEV - 1], dtype=np.float64)
    _req(y_djf.shape == (N_YEARS,) and bool(np.isfinite(y_djf).all()) and float(np.max(np.abs(y_djf))) <= 20.0, f"Invalid DJF labels in {lbl_path.name}")
    return torch.from_numpy(x), y_djf, alt_checked


def check_run_json(run_dir: Path, tid: int, spatial: str, temporal: str, seed: int, sha_map: Dict[str, str]) -> None:
    path = run_dir / "run.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    _req(isinstance(info, dict), f"{path}: JSON root is not an object")
    slc = info.get("input_slice")
    _req(_is_int(info.get("task_id")) and info["task_id"] == tid and info.get("spatial") == spatial
         and info.get("temporal") == temporal and _is_int(info.get("seed")) and info["seed"] == seed, f"{path}: identity mismatch")
    _req(info.get("schema_version") == "djf_v1" and info.get("status") == "completed"
         and info.get("smoke") is False and info.get("synthetic") is False and info.get("weights_saved_before_eval") is True
         and "error" in info and info["error"] is None and info.get("weights") == {s: f"{s}.pt" for s in STAGES}, f"{path}: status/weights mismatch")
    _req(info.get("season") == "DJF" and _is_int(info.get("target_column")) and info["target_column"] == DJF_LEV
         and isinstance(slc, list) and len(slc) == 2 and all(_is_int(v) for v in slc) and slc == [27, 30]
         and _is_int(info.get("months")) and info["months"] == MONTHS and _is_int(info.get("lead")) and info["lead"] == LEAD, f"{path}: window mismatch")
    _req(info.get("code_sha256") == sha_map, f"{path}: code_sha256 mismatch")


def read_predictions(path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    _req(rows[:1] == [["year", "truth", "pre", "post", "scratch"]] and len(rows) == N_YEARS + 1, f"{path}: bad header/rows")
    cols: List[List[float]] = [[], [], [], []]
    for i, row in enumerate(rows[1:]):
        _req(len(row) == 5 and _pos_int(row[0], f"{path}:year") == YEARS[i], f"{path}: bad row/year at line {i + 2}")
        for k in range(4):
            cols[k].append(_fin_flt(row[k + 1], f"{path}:col{k + 1}"))
    return np.asarray(cols[0], dtype=np.float64), {s: np.asarray(cols[i + 1], dtype=np.float64) for i, s in enumerate(STAGES)}


def replay_weight(wpath: Path, spatial: str, temporal: str, x_godas: torch.Tensor) -> np.ndarray:
    _req(wpath.is_file() and wpath.stat().st_size > 0, f"Missing or empty weight file: {wpath}")
    model = SeasonalForecaster(spatial, temporal, months=MONTHS)
    model.load_state_dict(torch.load(str(wpath), map_location="cpu", weights_only=True), strict=True)
    model.eval()
    with torch.inference_mode():
        pred = model(x_godas)
    _req(pred.ndim == 1 and tuple(pred.shape) == (N_YEARS,), f"{wpath}: unexpected shape {tuple(pred.shape)}")
    arr = pred.detach().cpu().numpy().astype(np.float64)
    _req(bool(np.isfinite(arr).all()), f"{wpath}: non-finite replay output")
    return arr


def check_ensembles(scores_dir: Path, replayed: Dict[Tuple[str, str, str], List[np.ndarray]], y: np.ndarray, atol: float) -> Tuple[int, float, float]:
    csv_path = scores_dir / "ensemble_metrics.csv"
    expected = {(f"{s}_{t}", st): (s, t) for s in SPATIALS for t in TEMPORALS for st in STAGES}
    req_cols = {"spatial", "temporal", "method", "stage", "member", "n_years", "first_year", "last_year", "r", "rmse_C"}
    found: Dict[Tuple[str, str], Dict[str, str]] = {}
    seen_midterm: Set[Tuple[str, str]] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        flds = reader.fieldnames or []
        _req(len(flds) == len(set(flds)) and req_cols.issubset(flds), f"{csv_path}: bad header")
        for ln, row in enumerate(reader, start=2):
            _req(None not in row and all(v is not None for v in row.values()) and row["member"] == "ensemble", f"{csv_path}: malformed/non-ensemble row {ln}")
            _req(_pos_int(row["n_years"], "n_years") == N_YEARS and _pos_int(row["first_year"], "first_year") == YEARS[0]
                 and _pos_int(row["last_year"], "last_year") == YEARS[-1], f"{csv_path}: window mismatch at line {ln}")
            key = (row["method"], row["stage"])
            if row["method"] == "midterm_cnn":
                _req(row["spatial"] == "midterm_cnn" and row["temporal"] == "none" and row["stage"] in ("pre", "post")
                     and key not in seen_midterm, f"{csv_path}: invalid/duplicate midterm row {key} at line {ln}")
                _req(abs(_fin_flt(row["r"], "baseline r")) <= 1.0 and
                     _fin_flt(row["rmse_C"], "baseline RMSE") >= 0.0, "Invalid midterm metric")
                seen_midterm.add(key)
                continue
            _req(key in expected and key not in found and (row["spatial"], row["temporal"]) == expected[key], f"{csv_path}: invalid/duplicate row {key} at line {ln}")
            found[key] = row
    _req(len(seen_midterm) == 2, "Expected both midterm stages")
    _req(set(found) == set(expected), f"{csv_path}: missing rows {sorted(set(expected) - set(found))}")
    max_r_err, max_rmse_err, yc = 0.0, 0.0, y - float(np.mean(y))
    ss_y = float(np.sum(yc * yc))
    _req(math.isfinite(ss_y) and ss_y > 0.0, "Zero-variance GODAS DJF truth")
    for (method, stage), (s, t) in expected.items():
        members = replayed.get((s, t, stage), [])
        _req(len(members) == len(SEEDS), f"Expected {len(SEEDS)} seeds for {method}/{stage}, got {len(members)}")
        ens = np.mean(np.stack(members, axis=0), axis=0)
        rmse, ec = float(np.sqrt(np.mean((ens - y) ** 2))), ens - float(np.mean(ens))  # ddof=0 RMSE
        ss_e = float(np.sum(ec * ec))
        _req(math.isfinite(ss_e) and ss_e > 0.0, f"Zero-variance forecast for {method}/{stage}")
        r = float(np.sum(ec * yc) / math.sqrt(ss_e * ss_y))
        _req(math.isfinite(r) and math.isfinite(rmse), f"Non-finite metric for {method}/{stage}")
        r_err = abs(r - _fin_flt(found[(method, stage)]["r"], f"{method}/{stage}:r"))
        rmse_err = abs(rmse - _fin_flt(found[(method, stage)]["rmse_C"], f"{method}/{stage}:rmse_C"))
        max_r_err, max_rmse_err = max(max_r_err, r_err), max(max_rmse_err, rmse_err)
        _req(r_err <= atol and rmse_err <= atol, f"{csv_path}: {method}/{stage} (|dr|={r_err:.2e}, |drmse|={rmse_err:.2e})")
    return len(expected), max_r_err, max_rmse_err


def check_manifest(scores_dir: Path, runs_root: Path, sha_map: Dict[str, str]) -> None:
    """Independently compare training records, the scored run list and the fixed recipe."""
    config = json.loads((scores_dir / "run_config.json").read_text(encoding="utf-8"))
    recipe = dict(pre_epochs=24, ft_epochs=10, pre_batch_size=128, ft_batch_size=20,
                  pre_lr=0.002, ft_lr=0.0005, weight_decay=0.0001, grad_clip=1.0)
    fixed = dict(schema_version="djf_v1", season="DJF", target_column=12, months=3,
                 input_slice=[27, 30], lead=7, n_years=34, first_year=1984, last_year=2017,
                 n_runs=18, midterm_members=12, n_train={"CMIP5": 2961, "SODA": 100},
                 hyperparameters=recipe, code_sha256=sha_map,
                 score_code_sha256={"score_djf.py": sha256(
                     (REPO_ROOT / "scripts" / "score_djf.py").read_bytes()).hexdigest()})
    for key, value in fixed.items():
        _req(json.dumps(config[key], sort_keys=True) == json.dumps(value, sort_keys=True),
             f"Score manifest mismatch: {key}")
    linked = {row["task_id"]:row for row in config["runs"]}
    _req(len(config["runs"]) == len(linked) == 18, "Duplicate or missing scored runs")
    versions = config["train_versions"]
    for tid, (spatial, temporal, seed) in enumerate(
            (s, t, d) for s in SPATIALS for t in TEMPORALS for d in SEEDS):
        folder = runs_root / f"{spatial}-{temporal}-{seed}"
        raw = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        record = linked[tid]
        method = f"{spatial}_{temporal}"
        _req(record["method"] == method and raw["n_train"] == fixed["n_train"],
             f"Method or train size mismatch: {tid}")
        _req(all(type(raw[k]) is type(v) and raw[k] == v for k,v in recipe.items()),
             f"Training recipe mismatch: {tid}")
        for key in ("spatial", "temporal", "seed", "parameters", "elapsed_seconds",
                    "weights_saved_before_eval"):
            _req(record[key] == raw[key], f"Run {tid} disagrees with score manifest: {key}")
        net = SeasonalForecaster(spatial, temporal, months=MONTHS)
        count = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
        _req(config["parameters_by_method"][method] == raw["parameters"] == count,
             f"Parameter mismatch: {tid}")
        times = raw["elapsed_seconds"]
        _req(set(times) == {*STAGES, "eval", "total"} and
             all(type(t) in (int,float) and math.isfinite(t) and t >= 0 for t in times.values()),
             f"Invalid timing record: {tid}")
        _req(raw["versions"] == versions.get(folder.name, versions), f"Version mismatch: {tid}")
        for stage in STAGES:
            losses = raw["train_mse"][stage]
            _req(len(losses) == (24 if stage == "pre" else 10) and
                 all(type(v) in (float,int) and math.isfinite(v) and v >= 0 for v in losses)
                 and losses[-1] == record["final_train_mse"][stage], f"Invalid loss: {tid} {stage}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Independent read-only replay audit for DJF Niño3.4 runs.")
    for flag in ("--runs-root", "--data", "--scores"):
        ap.add_argument(flag, required=True, type=Path)
    ap.add_argument("--atol", type=float, default=1e-5)
    args = ap.parse_args(argv)
    try:
        _req(math.isfinite(args.atol) and args.atol >= 0.0, f"--atol must be finite and >= 0, got {args.atol!r}")
        x_godas, y_godas, alt_checked = load_godas(args.data)
        sha_map = {k: sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
                   for k, rel in (("train_djf.py", "scripts/train_djf.py"), ("factorial.py", "models/factorial.py"))}
        check_manifest(args.scores, args.runs_root, sha_map)
        replayed: Dict[Tuple[str, str, str], List[np.ndarray]] = {}
        tasks_ok, weights_ok, max_truth_err, max_replay_err = 0, 0, 0.0, 0.0
        for tid, (s, t, seed) in enumerate((s, t, sd) for s in SPATIALS for t in TEMPORALS for sd in SEEDS):
            run_dir = args.runs_root / f"{s}-{t}-{seed}"
            _req(run_dir.is_dir(), f"Missing run directory: {run_dir}")
            check_run_json(run_dir, tid, s, t, seed, sha_map)
            tasks_ok += 1
            csv_truth, csv_preds = read_predictions(run_dir / "predictions.csv")
            t_err = float(np.max(np.abs(csv_truth - y_godas)))
            max_truth_err = max(max_truth_err, t_err)
            _req(t_err <= min(1e-7, args.atol), f"{run_dir}: truth mismatch vs GODAS (max_err={t_err:.2e})")
            for st in STAGES:
                pred = replay_weight(run_dir / f"{st}.pt", s, t, x_godas)
                p_err = float(np.max(np.abs(pred - csv_preds[st])))
                max_replay_err = max(max_replay_err, p_err)
                _req(p_err <= args.atol, f"{run_dir}/{st}.pt: replay mismatch (max_err={p_err:.2e})")
                replayed.setdefault((s, t, st), []).append(pred)
                weights_ok += 1
        ens_ok, max_r_err, max_rmse_err = check_ensembles(args.scores, replayed, y_godas, args.atol)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: tasks_and_hashes={tasks_ok}/18 weights_replayed={weights_ok}/54 stage_ensembles={ens_ok}/18 "
          f"alt_godas_label_checked={alt_checked} max_truth_err={max_truth_err:.3e} "
          f"max_replay_err={max_replay_err:.3e} max_r_err={max_r_err:.3e} max_rmse_err={max_rmse_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
