"""Read-only independent replay audit for the 23-lead x 12-month Nino3.4 grid (828 runs).

Re-reads raw GODAS NetCDF, derives every input window from the physical calendar, checks run.json
manifests, replays the network stages pre/post/scratch on CPU against predictions.csv (atol), and
recomputes metrics from the 3 saved predictions.csv ensembles against <scores>/cells.csv
(zero baseline recomputed too; ham/persistence only checked for legality and season labels).
Never trains, never writes. Imports only models.factorial from the repository.

Cell index c = (lead-1)*12 + (month-1), 0..275; a shard takes c % shard_count == shard_index.
Strict (default): any missing run/table/row, NaN, failed.json next to run.json, or mismatch is a
FAIL (exit 1); only a strict pass prints PASS (exit 0).
--allow-partial (refused if <scores>/cells.csv exists): skips cells whose three runs are not all
complete, compares no table, ALWAYS prints PARTIAL and exits 3 (never PASS, never 0; argparse errors use 2).
"""
import argparse
import csv
import json
import math
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import netcdf_file
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from models.factorial import SeasonalForecaster, count_parameters  # noqa: E402

SEEDS, STAGES = (42, 43, 44), ("pre", "post", "scratch")
YEARS = tuple(range(1984, 2018))
N_YEARS, MONTHS, N_CELLS, BATCH = len(YEARS), 3, 23 * 12, 20
INPUT_FILE = "GODAS.input.36mon.1980_2015.nc"
LABEL_FILES = {"2mv": "GODAS.label.12mn_2mv.1982_2017.nc", "3mv": "GODAS.label.12mn_3mv.1982_2017.nc"}
CODE_FILES = {"factorial.py": "models/factorial.py", "train_djf.py": "scripts/train_djf.py",
              "train_grid.py": "scripts/train_grid.py", "climate_indices.py": "indices/climate_indices.py"}
PRED_HEADER = ["year", "truth", "pre", "post", "scratch"]
METHODS = ("pre", "post", "scratch", "ham", "persistence", "zero")
METRICS = ("r", "rmse", "mae", "bias", "sd_ratio")
CELLS_HEADER = ["lead", "month", "season", "target_months", "method", "n"] + list(METRICS)
DROP_RULE = "last row of each member segment dropped (January from same member's next row)"
TINY, N_PARAMS = 1e-12, 75155  # r undefined when forecast sd <= TINY; FNO+Transformer parameter count
ELAPSED_KEYS = ("pre", "post", "scratch", "eval", "total")
INITIALS = "JFMAMJJASOND"


def req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def jd(v: Any) -> str:  # type-strict equality helper (1 != 1.0 != True)
    return json.dumps(v, sort_keys=True)


def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def finite(raw: str, what: str) -> float:
    v = float(raw)
    req(math.isfinite(v), "non-finite %s" % what)
    return v


def calendar(lead: int, k: int) -> Dict[str, Any]:
    """Physical-calendar derivation. Month index 0 = Jan of Y-2 (record 0..35, target year Y = row year).

    Target starts at index 24+k (month k+1 of year Y); L=1: two-month target, last input is the month
    before it; L>=2: three-month target, last input is L months before the centre month (first+1).
    """
    first = 24 + k
    n_t = 2 if lead == 1 else 3
    last_in = first - 1 if lead == 1 else first + 1 - lead
    start, end = last_in - (MONTHS - 1), last_in + 1
    req(0 <= start and end <= 36 and last_in < first, "input window outside record or reaches the target")
    months = [(k + i) % 12 + 1 for i in range(n_t)]
    cross = lead == 1 and first + n_t - 1 >= 36  # reconstructed 2-month label needs next row's January
    return {"slice": [start, end], "target_months": months, "n_t": n_t,
            "season": "".join(INITIALS[m - 1] for m in months),
            "kind": "2mv" if lead == 1 else "3mv", "cross": cross}


def expected_manifest(lead: int, month: int, seed: int, code: Dict[str, str]) -> Dict[str, Any]:
    cal = calendar(lead, month - 1)
    cross = cal["cross"]
    return {
        "schema_version": "grid_v1", "status": "completed", "smoke": False,
        "spatial": "fno", "temporal": "transformer", "months": MONTHS,
        "lead": lead, "month": month, "seed": seed,
        "task_id": ((lead - 1) * 12 + (month - 1)) * 3 + (seed - 42),
        "target_months": cal["target_months"], "input_slice": cal["slice"],
        "label_kind": cal["kind"], "godas_label_file": LABEL_FILES[cal["kind"]],
        "train_label_source": "sst_reconstructed_2mv" if lead == 1 else "archive_3mv",
        "cross_year": cross,
        "n_train": {"CMIP5": 2961 - (21 if cross else 0), "SODA": 100 - (1 if cross else 0)},
        "dropped_rows": {"CMIP5": 21 if cross else 0, "SODA": 1 if cross else 0,
                         "rule": DROP_RULE if cross else "none"},
        "n_eval": N_YEARS, "pre_epochs": 24, "ft_epochs": 10, "pre_batch_size": 128,
        "ft_batch_size": 20, "pre_lr": 0.002, "ft_lr": 0.0005, "weight_decay": 0.0001,
        "grad_clip": 1.0, "weights_saved_before_eval": True, "threads": 1, "parameters": N_PARAMS,
        "weights": {s: s + ".pt" for s in STAGES}, "code_sha256": code,
    }


def load_run_json(path: Path) -> Dict[str, Any]:
    def bad(tok: str) -> None:
        raise ValueError("non-finite constant %s in run.json" % tok)
    info = json.loads(path.read_text(encoding="utf-8"), parse_constant=bad)
    req(isinstance(info, dict), "run.json is not an object")
    return info


def check_manifest(info: Dict[str, Any], lead: int, month: int, seed: int, code: Dict[str, str]) -> None:
    for key, want in expected_manifest(lead, month, seed, code).items():
        req(key in info and jd(info[key]) == jd(want), "run.json field %s" % key)
    req(info.get("synthetic", False) is False and info.get("error") is None, "run.json synthetic/error")
    mse = info.get("train_mse")
    req(isinstance(mse, dict) and set(mse) == set(STAGES), "run.json train_mse stages")
    for s, n in (("pre", 24), ("post", 10), ("scratch", 10)):
        v = mse[s]
        req(isinstance(v, list) and len(v) == n and all(is_num(x) and x >= 0 for x in v), "train_mse %s" % s)
    fin = info.get("final_train_mse")
    req(isinstance(fin, dict) and all(jd(fin.get(s)) == jd(mse[s][-1]) for s in STAGES), "final_train_mse")
    ver = info.get("versions")
    req(isinstance(ver, dict) and all(isinstance(ver.get(k), str) and ver[k]
                                      for k in ("python", "torch", "numpy", "scipy")), "run.json versions")
    el = info.get("elapsed_seconds")
    req(isinstance(el, dict) and all(is_num(el.get(k)) and el[k] >= 0 for k in ELAPSED_KEYS), "elapsed_seconds")


def read_predictions(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    req(rows[:1] == [PRED_HEADER] and len(rows) == N_YEARS + 1, "predictions.csv header/row count")
    out = {k: [] for k in PRED_HEADER[1:]}  # type: Dict[str, List[float]]
    for i, row in enumerate(rows[1:]):
        req(len(row) == 5 and row[0].isascii() and row[0].isdigit() and int(row[0]) == YEARS[i],
            "predictions.csv year at line %d" % (i + 2))
        for key, raw in zip(PRED_HEADER[1:], row[1:]):
            out[key].append(finite(raw, "predictions.csv %s line %d" % (key, i + 2)))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def replay(path: Path, x: torch.Tensor) -> np.ndarray:
    req(path.is_file() and path.stat().st_size > 0, "missing or empty %s" % path.name)
    model = SeasonalForecaster("fno", "transformer", months=MONTHS)
    req(count_parameters(model, real_equivalent=True) == N_PARAMS, "model parameter count != %d" % N_PARAMS)
    model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True), strict=True)
    model.eval()
    outs = []
    with torch.inference_mode():
        for a in range(0, N_YEARS, BATCH):
            p = model(x[a:a + BATCH])
            req(p.ndim == 1 and p.shape[0] == x[a:a + BATCH].shape[0], "replay output shape")
            outs.append(p.detach().cpu().numpy().astype(np.float64))
    arr = np.concatenate(outs)
    req(arr.shape == (N_YEARS,) and bool(np.isfinite(arr).all()), "non-finite replay output")
    return arr


def metrics(p: np.ndarray, t: np.ndarray) -> Dict[str, Optional[float]]:
    """Pearson r (ddof=0), rmse, mae, bias, sd_ratio; r=None when the forecast sd <= TINY."""
    err = p - t
    pd, td = p - p.mean(), t - t.mean()
    sp, st = math.sqrt(float(np.mean(pd * pd))), math.sqrt(float(np.mean(td * td)))
    req(st > TINY, "zero-variance truth")
    r = float(np.mean(pd * td)) / (sp * st) if sp > TINY else None
    m = {"r": r, "rmse": math.sqrt(float(np.mean(err * err))), "mae": float(np.mean(np.abs(err))),
         "bias": float(np.mean(err)), "sd_ratio": sp / st}
    req(all(v is None or math.isfinite(v) for v in m.values()), "non-finite metric")
    return m


def load_table(path: Path) -> Dict[Tuple[int, int, str], Dict[str, Any]]:
    """Whole cells.csv: header, 276x6 unique rows, season labels, legal values, zero r blank."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    req(rows[:1] == [CELLS_HEADER], "cells.csv header")
    table = {}  # type: Dict[Tuple[int, int, str], Dict[str, Any]]
    for ln, row in enumerate(rows[1:], start=2):
        req(len(row) == len(CELLS_HEADER), "cells.csv line %d width" % ln)
        lead, month, n = int(row[0]), int(row[1]), int(row[5])
        method = row[4]
        key = (lead, month, method)
        req(1 <= lead <= 23 and 1 <= month <= 12 and method in METHODS and n == N_YEARS
            and key not in table, "cells.csv line %d key/duplicate" % ln)
        cal = calendar(lead, month - 1)
        req(row[2] == cal["season"] and int(row[3]) == cal["n_t"], "cells.csv line %d season/target_months" % ln)
        rec = {}  # type: Dict[str, Any]
        for name, raw in zip(METRICS, row[6:]):
            rec[name] = None if (name == "r" and raw == "") else finite(raw, "cells.csv %s line %d" % (name, ln))
        eps = 1e-9
        req((rec["r"] is None or abs(rec["r"]) <= 1 + eps) and rec["rmse"] >= 0 and rec["mae"] >= 0
            and rec["sd_ratio"] >= 0 and rec["mae"] <= rec["rmse"] + eps and abs(rec["bias"]) <= rec["mae"] + eps
            and (method != "zero" or rec["r"] is None), "cells.csv line %d illegal value" % ln)
        table[key] = rec
    req(len(table) == N_CELLS * len(METHODS), "cells.csv must hold %d rows, has %d"
        % (N_CELLS * len(METHODS), len(table)))
    return table


def read_label(path: Path) -> np.ndarray:
    # Variable "pr" in the DL_ENSO label archives is the Nino3.4 target (NOT precipitation).
    with netcdf_file(str(path), "r", mmap=False) as ds:
        req(np.array_equal(np.asarray(ds.variables["lev"].data), np.arange(1, 13)), "lev in %s" % path.name)
        var = ds.variables["pr"]
        req(var.shape == (36, 12, 1, 1), "label shape in %s: %s" % (path.name, var.shape))
        y = np.array(var.data[:, :, 0, 0], dtype=np.float32)
    req(bool(np.isfinite(y).all()), "non-finite labels in %s" % path.name)
    return y[2:36]  # rows 2..35 = 1984..2017 (row r = year 1982+r)


def read_inputs(path: Path) -> np.ndarray:
    with netcdf_file(str(path), "r", mmap=False) as ds:
        for key, want in (("lev", np.arange(1, 37)), ("lat", np.arange(-55, 61, 5)),
                          ("lon", np.arange(0, 360, 5))):
            req(np.array_equal(np.asarray(ds.variables[key].data), want), "%s in %s" % (key, path.name))
        fields = []
        for key in ("sst", "t300"):
            var = ds.variables[key]
            req(var.shape == (36, 36, 24, 72), "%s shape in %s: %s" % (key, path.name, var.shape))
            fields.append(np.array(var.data[2:36], dtype=np.float32))
    return np.stack(fields, axis=2)  # [34 years, 36 months, 2 (sst,t300), 24, 72]


def code_hashes() -> Dict[str, str]:
    return {k: sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for k, rel in CODE_FILES.items()}


def cell_state(runs_root: Path, lead: int, month: int) -> str:
    dirs = [runs_root / ("L%02d-M%02d-S%d" % (lead, month, s)) for s in SEEDS]
    if any((d / "failed.json").is_file() for d in dirs):
        return "failed"
    return "ready" if all((d / "run.json").is_file() for d in dirs) else "pending"


def check_cell(args: argparse.Namespace, lead: int, month: int, inp: np.ndarray, labels: Dict[str, np.ndarray],
               code: Dict[str, str], table: Optional[Dict[Tuple[int, int, str], Dict[str, Any]]],
               acc: Dict[str, float]) -> None:
    k, cal = month - 1, calendar(lead, month - 1)
    s0, s1 = cal["slice"]
    xn = np.ascontiguousarray(inp[:, s0:s1])
    req(xn.shape == (N_YEARS, MONTHS, 2, 24, 72) and bool(np.isfinite(xn).all()), "non-finite or misshaped inputs")
    x = torch.from_numpy(xn)
    truth = labels[cal["kind"]][:, k].astype(np.float64)
    members = {s: [] for s in STAGES}  # type: Dict[str, List[np.ndarray]]
    for seed in SEEDS:
        name = "L%02d-M%02d-S%d" % (lead, month, seed)
        try:
            rd = args.runs_root / name
            req(not (rd / "failed.json").is_file(), "failed.json present")
            req((rd / "run.json").is_file(), "run.json missing")
            check_manifest(load_run_json(rd / "run.json"), lead, month, seed, code)
            pred = read_predictions(rd / "predictions.csv")
            req(np.array_equal(pred["truth"], truth), "truth differs from GODAS label (exact)")
            for st in STAGES:
                err = float(np.max(np.abs(replay(rd / (st + ".pt"), x) - pred[st])))
                req(err <= args.atol, "%s replay mismatch %.2e" % (st, err))
                acc["pred"] = max(acc["pred"], err)
                acc["weights"] += 1
                members[st].append(pred[st])
            acc["runs"] += 1
        except Exception as exc:
            raise ValueError("%s: %s" % (name, exc))
    ens = {s: np.mean(np.stack(members[s]), axis=0) for s in STAGES}
    ens["zero"] = np.zeros(N_YEARS)
    try:
        for st, p in ens.items():
            m = metrics(p, truth)
            acc["undef"] += st != "zero" and m["r"] is None
            if table is None:
                continue
            row = table[(lead, month, st)]
            for name in METRICS:
                a, b = m[name], row[name]
                req((a is None) == (b is None), "%s %s defined in only one of recomputed/table" % (st, name))
                if a is not None:
                    d = abs(a - b)
                    req(d <= args.metric_atol, "%s %s differs by %.2e" % (st, name, d))
                    key = name if name in ("r", "rmse") else "other"
                    acc[key] = max(acc[key], d)
            acc["rows"] += 1
    except Exception as exc:
        raise ValueError("L%02d-M%02d: %s" % (lead, month, exc))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Independent read-only replay audit for the Nino3.4 lead/season grid.")
    for flag in ("--runs-root", "--data", "--scores"):
        ap.add_argument(flag, required=True, type=Path)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--atol", type=float, default=1e-5, help="weight replay vs predictions.csv, absolute")
    ap.add_argument("--metric-atol", type=float, default=1e-9, help="recomputed metrics vs cells.csv, absolute")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--allow-partial", action="store_true",
                    help="skip incomplete cells, no table compare; only while cells.csv is absent; always PARTIAL")
    args = ap.parse_args(argv)
    try:
        req(args.shard_count >= 1 and 0 <= args.shard_index < args.shard_count, "bad shard arguments")
        req(math.isfinite(args.atol) and args.atol >= 0 and math.isfinite(args.metric_atol)
            and args.metric_atol >= 0 and args.threads >= 1, "bad tolerance/thread arguments")
        torch.set_num_threads(args.threads)
        cells = [c for c in range(N_CELLS) if c % args.shard_count == args.shard_index]
        req(len(cells) > 0, "empty shard")
        table_path = args.scores / "cells.csv"
        if args.allow_partial:
            req(not table_path.exists(), "cells.csv exists: strict verification required, drop --allow-partial")
            table = None
        else:
            req(table_path.is_file(), "cells.csv missing in --scores")
            table = load_table(table_path)
        code = code_hashes()
        inp = read_inputs(args.data / INPUT_FILE)
        labels = {kind: read_label(args.data / fn) for kind, fn in LABEL_FILES.items()}
        acc = {"pred": 0.0, "r": 0.0, "rmse": 0.0, "other": 0.0, "runs": 0, "weights": 0, "rows": 0, "undef": 0}
        done, skipped = 0, 0
        for c in cells:
            lead, month = c // 12 + 1, c % 12 + 1
            if args.allow_partial:
                state = cell_state(args.runs_root, lead, month)
                req(state != "failed", "L%02d-M%02d: failed.json present" % (lead, month))
                if state == "pending":
                    skipped += 1
                    continue
            check_cell(args, lead, month, inp, labels, code, table, acc)
            done += 1
        req(done > 0, "no complete cell to verify")
    except Exception as exc:
        print("FAIL: %s" % str(exc)[:400], file=sys.stderr)
        return 1
    print("%s: shard=%d/%d cells=%d/%d skipped_pending=%d runs=%d weights_replayed=%d table_rows=%d "
          "undefined_r=%d max_pred_err=%.3e max_r_err=%.3e max_rmse_err=%.3e max_other_err=%.3e"
          % ("PARTIAL" if args.allow_partial else "PASS", args.shard_index, args.shard_count, done, len(cells),
             skipped, acc["runs"], acc["weights"], acc["rows"], acc["undef"], acc["pred"], acc["r"],
             acc["rmse"], acc["other"]))
    return 3 if args.allow_partial else 0


if __name__ == "__main__":
    raise SystemExit(main())
