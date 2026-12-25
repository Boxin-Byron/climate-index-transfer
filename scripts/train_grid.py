"""Lead x target-season Niño3.4 grid training (23 leads x 12 start months x 3 seeds = 828 tasks).

One task = one independent FNO + Transformer (months=3) trained with the frozen
train_djf recipe: CMIP5 pretraining -> SODA fine-tuning (post) and SODA-only
(scratch), weights frozen and saved, and only then GODAS (1984..2017) is opened.

Design notes:
- Python 3.9; module top level uses only the standard library plus train_djf
  (itself stdlib-only at import). numpy / scipy / torch are imported lazily.
- Task id = ((L-1)*12 + k)*3 + (seed-42), L=1..23, k=0..11 (month = k+1).
- L>=2: input months [23-L+k, 26-L+k) of the 36-month record, target = archived
  three-month label column k (NetCDF variable "pr" is the Niño3.4 label, not rain).
- L=1: input [21+k, 24+k), target = mean of record months 24+k and 25+k.
  GODAS uses the archived two-month label; CMIP5/SODA have none, so it is rebuilt
  from the same file's SST over 5S-5N, 190-240E (indices.climate_indices area
  weights). For k=11 the second month is January of the SAME member's next row
  (record month 24), so the last row of every member segment is dropped.
- Outputs are never overwritten or deleted. run.json exists only after a complete
  success; failures write failed.json (never run.json). Smoke runs live in
  <out_root>/smoke/ and never touch GODAS.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import train_djf as djf  # noqa: E402  (top level is stdlib only)

SCHEMA_VERSION = "grid_v1"
SPATIAL = "fno"
TEMPORAL = "transformer"
MONTHS = djf.MONTHS
SEEDS = djf.SEEDS
N_LEADS = 23
N_START_MONTHS = 12
N_TASKS = N_LEADS * N_START_MONTHS * len(SEEDS)  # 828

GODAS_LABEL_2MV = "GODAS.label.12mn_2mv.1982_2017.nc"
NINO34_BOX = (-5, 5, 190, 240)  # south, north, west, east (degrees E)
MAX_ABS = 100.0
RECORD_MONTHS = 36

# Layout table (tests may patch it with small row counts; grid axes stay 24x72).
SOURCES: Dict[str, Dict[str, Any]] = {
    "CMIP5": {"rows": djf.EXPECTED_ROWS["CMIP5"], "segment": 141},
    "SODA": {"rows": djf.EXPECTED_ROWS["SODA"], "segment": 100},
    "GODAS": {"rows": djf.EXPECTED_ROWS["GODAS"], "segment": djf.EXPECTED_ROWS["GODAS"],
              "label_2mv": GODAS_LABEL_2MV},
}
for _name, _lay in SOURCES.items():
    _lay.update(input=djf.INPUT_FILES[_name], label=djf.LABEL_FILES[_name],
                channels=djf.SOURCE_CHANNELS[_name])


# --------------------------------------------------------------------------- tasks
class GridTask(NamedTuple):
    task_id: int
    lead: int
    month: int
    seed: int

    @property
    def k(self) -> int:
        return self.month - 1


def _int_in(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in {lo}..{hi}, got {value!r}")
    return value


def decode_task(task_id: int) -> GridTask:
    _int_in("task_id", task_id, 0, N_TASKS - 1)
    lead_month, seed_idx = divmod(task_id, len(SEEDS))
    lead0, k = divmod(lead_month, N_START_MONTHS)
    return GridTask(task_id, lead0 + 1, k + 1, SEEDS[seed_idx])


def encode_task(lead: int, month: int, seed: int) -> int:
    _int_in("lead", lead, 1, N_LEADS)
    _int_in("month", month, 1, N_START_MONTHS)
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    return ((lead - 1) * N_START_MONTHS + (month - 1)) * len(SEEDS) + SEEDS.index(seed)


def run_dir_name(task: GridTask) -> str:
    return f"L{task.lead:02d}-M{task.month:02d}-S{task.seed}"


def window_spec(lead: int, month: int) -> Dict[str, Any]:
    """Input slice / target definition and the time-ordering checks for one (lead, month)."""
    _int_in("lead", lead, 1, N_LEADS)
    _int_in("month", month, 1, N_START_MONTHS)
    k = month - 1
    n_target = 3 if lead >= 2 else 2
    start = 23 - lead + k if lead >= 2 else 21 + k
    input_slice = (start, start + MONTHS)
    first = 24 + k  # record index of the first target month
    last_input = input_slice[1] - 1
    if not (0 <= input_slice[0] and input_slice[1] <= RECORD_MONTHS):
        raise ValueError(f"input slice {input_slice} outside the 36-month record")
    if first <= last_input:
        raise ValueError("target must start strictly after the last input month")
    if lead >= 2 and (first + 1) - last_input != lead:  # center of the 3-month season
        raise ValueError("last input month is not `lead` months before the target center")
    return {
        "input_slice": input_slice,
        "target_months": [(k + i) % 12 + 1 for i in range(n_target)],
        "label_kind": "3mv" if lead >= 2 else "2mv",
        "label_column": k,  # 0-based; NetCDF lev = k + 1
        "target_first_index": first,
        "last_input_index": last_input,
        # True only when the target needs the next row's January (reconstructed L=1, k=11).
        "cross_year": lead == 1 and k == 11,
    }


def select_rows(n_rows: int, segment: int, cross_year: bool,
                limit: Optional[int] = None) -> List[int]:
    """Training rows. cross_year drops each member segment's last row (needs row r+1)."""
    if n_rows < 1 or segment < 1 or n_rows % segment:
        raise ValueError(f"n_rows={n_rows} must be a positive multiple of segment={segment}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer or None, got {limit!r}")
    rows = [r for r in range(n_rows) if not cross_year or r % segment != segment - 1]
    return rows if limit is None else rows[:limit]


def _rows_for(source: str, task: GridTask, smoke: bool) -> List[int]:
    lay = SOURCES[source]
    cross = window_spec(task.lead, task.month)["cross_year"]
    return select_rows(lay["rows"], lay["segment"], cross, djf.SMOKE_ROWS if smoke else None)


# --------------------------------------------------------------------------- data
def _open_nc(path: Path):
    from scipy.io import netcdf_file

    return netcdf_file(str(path), mmap=True)  # read-only


def _wrap(x, y) -> Tuple[Any, Any, int]:
    import torch

    return torch.from_numpy(x), torch.from_numpy(y), int(len(y))


def _checked(arr, what: str):
    import numpy as np

    if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > MAX_ABS:
        raise ValueError(f"Non-finite or out-of-range values in {what}")
    return arr


def two_month_pair(sst, rows: Sequence[int], k: int, segment: int):
    """SST of record month 24+k and 25+k per row; k=11 takes January from row r+1 (same member)."""
    import numpy as np

    ridx = np.asarray(rows, dtype=np.int64)
    if k < 11:
        second = sst[ridx, 25 + k]
    else:
        if np.any(ridx % segment == segment - 1):
            raise ValueError("Row r+1 would cross a member boundary")
        if int(ridx.max()) + 1 >= sst.shape[0]:
            raise ValueError("Row r+1 lies beyond the end of the file")
        second = sst[ridx + 1, 24]
    first = sst[ridx, 24 + k]
    return np.array(first, dtype=np.float32, copy=True), np.array(second, dtype=np.float32, copy=True)


def reconstruct_two_month(first, second, lat, lon):
    """Mean of two monthly SST fields [n,24,72], each area-averaged over 5S-5N,190-240E."""
    import numpy as np

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from indices import climate_indices as ci

    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 3 or first.shape != second.shape or first.shape[1:] != (24, 72):
        raise ValueError(f"Expected two [n,24,72] SST arrays, got {first.shape}, {second.shape}")
    pair = np.stack([first, second], axis=1)
    _checked(pair, "SST used for the two-month label")
    in_box = ci.area_weights(lat, lon, NINO34_BOX) > 0
    if not (pair[..., in_box] != 0).reshape(len(pair), -1).any(axis=1).all():
        raise ValueError("A sample has SST identically zero over the Niño3.4 box (land fill?)")
    means = ci.area_mean(pair, lat, lon, NINO34_BOX, ocean_mask=np.ones((24, 72), dtype=bool))
    return np.array(means.mean(axis=1), dtype=np.float32)


def _read_inputs(path: Path, lay: Dict[str, Any], rows: Sequence[int],
                 window: Tuple[int, int], pair_k: Optional[int] = None):
    """Copy only the needed rows/months -> x [n,3,2,24,72] (+ optional SST pair, lat, lon)."""
    import numpy as np

    ridx = np.asarray(rows, dtype=np.int64)
    months = np.arange(*window)
    with _open_nc(path) as ds:
        axes = {k: np.array(ds.variables[k].data, copy=True) for k in ("lev", "lat", "lon")}
        for key, want in (("lev", np.arange(1, RECORD_MONTHS + 1)),
                          ("lat", np.arange(-55, 61, 5)), ("lon", np.arange(0, 360, 5))):
            if not np.array_equal(axes[key], want):
                raise ValueError(f"Unexpected {key} coordinates in {path.name}")
        x = np.empty((len(ridx), len(months), 2, 24, 72), dtype=np.float32)
        for c, key in enumerate(lay["channels"]):
            var = ds.variables[key]
            if var.shape != (lay["rows"], RECORD_MONTHS, 24, 72):
                raise ValueError(f"Unexpected shape for {key} in {path.name}: {var.shape}")
            x[:, :, c] = var.data[ridx[:, None], months[None, :]]
        pair = None
        if pair_k is not None:
            var = ds.variables[lay["channels"][0]]
            pair = two_month_pair(var.data, ridx, pair_k, lay["segment"])
        del var  # drop mmap references before the file closes
    return _checked(x, f"inputs of {path.name}"), pair, axes["lat"], axes["lon"]


def _read_label(path: Path, n_rows: int, column: int):
    """One archived label column (variable "pr" = Niño3.4 target) for all rows."""
    import numpy as np

    with _open_nc(path) as ds:
        if not np.array_equal(np.array(ds.variables["lev"].data, copy=True), np.arange(1, 13)):
            raise ValueError(f"Unexpected lev coordinates in {path.name}")
        var = ds.variables["pr"]
        if var.shape != (n_rows, 12, 1, 1):
            raise ValueError(f"Unexpected label shape in {path.name}: {var.shape}")
        y = np.array(var.data[:, column, 0, 0], dtype=np.float32, copy=True)
        del var
    return y


def load_training_source(data_dir, source: str, task: GridTask, smoke: bool):
    """(x, y, n) for CMIP5 or SODA. Never touches GODAS files."""
    if source not in ("CMIP5", "SODA"):
        raise ValueError(f"Training source must be CMIP5 or SODA, got {source!r}")
    lay, spec = SOURCES[source], window_spec(task.lead, task.month)
    rows, data_dir = _rows_for(source, task, smoke), Path(data_dir)
    x, pair, lat, lon = _read_inputs(data_dir / lay["input"], lay, rows, spec["input_slice"],
                                     task.k if task.lead == 1 else None)
    if pair is not None:
        y = reconstruct_two_month(pair[0], pair[1], lat, lon)
    else:
        y = _read_label(data_dir / lay["label"], lay["rows"], spec["label_column"])[rows]
    return _wrap(x, _checked(y, f"{source} labels"))


def load_godas(data_dir, task: GridTask):
    """(x, y, 34) GODAS evaluation set, rows 2..35 = years 1984..2017. Call only after weights are saved."""
    lay, spec, data_dir = SOURCES["GODAS"], window_spec(task.lead, task.month), Path(data_dir)
    rows = list(range(djf.GODAS_SKIP_ROWS, lay["rows"]))
    x = _read_inputs(data_dir / lay["input"], lay, rows, spec["input_slice"])[0]
    label = lay["label_2mv"] if task.lead == 1 else lay["label"]
    y = _read_label(data_dir / label, lay["rows"], spec["label_column"])[rows]
    return _wrap(x, _checked(y, "GODAS labels"))


# --------------------------------------------------------------------------- run
def compute_code_sha256(repo_root: Path) -> Dict[str, str]:
    files = {"factorial.py": "models/factorial.py", "train_djf.py": "scripts/train_djf.py",
             "train_grid.py": "scripts/train_grid.py",
             "climate_indices.py": "indices/climate_indices.py"}
    return {name: sha256((Path(repo_root) / rel).read_bytes()).hexdigest()
            for name, rel in files.items()}


def _dropped_rows(task: GridTask) -> Dict[str, Any]:
    cross = window_spec(task.lead, task.month)["cross_year"]
    out: Dict[str, Any] = {s: SOURCES[s]["rows"] - len(select_rows(
        SOURCES[s]["rows"], SOURCES[s]["segment"], cross)) for s in ("CMIP5", "SODA")}
    out["rule"] = ("last row of each member segment dropped (January from same member's "
                   "next row)" if cross else "none")
    return out


def _initial_record(task: GridTask, spec: Dict[str, Any], smoke: bool, threads: int,
                    pre_epochs: int, ft_epochs: int) -> Dict[str, Any]:
    reconstructed = task.lead == 1
    lay = SOURCES["GODAS"]
    return {
        "schema_version": SCHEMA_VERSION, "task_id": task.task_id, "lead": task.lead,
        "month": task.month, "seed": task.seed, "spatial": SPATIAL, "temporal": TEMPORAL,
        "months": MONTHS, "target_months": spec["target_months"],
        "input_slice": list(spec["input_slice"]), "label_kind": spec["label_kind"],
        "train_label_source": "sst_reconstructed_2mv" if reconstructed else "archive_3mv",
        "godas_label_file": lay["label_2mv"] if reconstructed else lay["label"],
        "cross_year": spec["cross_year"], "dropped_rows": _dropped_rows(task),
        "n_train": {"CMIP5": None, "SODA": None}, "n_eval": None if smoke else djf.GODAS_EVAL_ROWS,
        "parameters": None, "pre_epochs": pre_epochs, "ft_epochs": ft_epochs,
        "pre_lr": djf.DEFAULT_PRE_LR, "ft_lr": djf.DEFAULT_FT_LR,
        "pre_batch_size": djf.DEFAULT_PRE_BATCH_SIZE, "ft_batch_size": djf.DEFAULT_FT_BATCH_SIZE,
        "weight_decay": djf.DEFAULT_WEIGHT_DECAY, "grad_clip": djf.DEFAULT_GRAD_CLIP,
        "train_mse": {s: [] for s in djf.STAGES}, "final_train_mse": {},
        "weights": {}, "weights_saved_before_eval": False, "smoke": smoke, "threads": int(threads),
        "versions": None, "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
        "elapsed_seconds": {"pre": 0.0, "post": 0.0, "scratch": 0.0, "eval": 0.0, "total": 0.0},
        "code_sha256": None,
    }


def _write_failed(run_dir: Path, record: Dict[str, Any], task: GridTask, exc: BaseException) -> None:
    error = f"{type(exc).__name__}: {exc}"
    full = dict(record, status="failed", task_id=task.task_id, error=error)
    for payload in (full, {"status": "failed", "task_id": task.task_id, "error": error}):
        try:
            djf.atomic_write_json(run_dir / "failed.json", payload)
            return
        except Exception:
            continue


def load_completed(run_dir: Path, smoke: bool) -> Dict[str, Any]:
    """Read a finished run's run.json; smoke and formal runs are not interchangeable."""
    info = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    if info.get("schema_version") != SCHEMA_VERSION or info.get("status") != "completed":
        raise ValueError(f"{run_dir} is not a completed {SCHEMA_VERSION} run")
    if info.get("smoke") is not bool(smoke):
        raise ValueError(f"{run_dir} has smoke={info.get('smoke')!r}, expected {bool(smoke)}")
    return info


def run_task(task_id: int, out_root, data_dir, threads: int = 1, smoke: bool = False,
             backend: Optional[Any] = None, repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Train and (formally) evaluate one grid task. Never overwrites an existing directory."""
    task = decode_task(task_id)
    spec = window_spec(task.lead, task.month)
    smoke = bool(smoke)
    run_dir = (Path(out_root) / "smoke" if smoke else Path(out_root)) / run_dir_name(task)
    run_dir.mkdir(parents=True, exist_ok=False)  # FileExistsError if present; nothing is removed

    pre_ep, ft_ep = ((djf.SMOKE_EPOCHS, djf.SMOKE_EPOCHS) if smoke
                     else (djf.DEFAULT_PRE_EPOCHS, djf.DEFAULT_FT_EPOCHS))
    record = _initial_record(task, spec, smoke, threads, pre_ep, ft_ep)
    t_total = time.perf_counter()
    try:
        record["code_sha256"] = compute_code_sha256(Path(repo_root))
        be = backend if backend is not None else djf.TorchBackend(repo_root=Path(repo_root))
        record["versions"] = dict(be.get_versions())
        be.configure_runtime(int(threads), task.seed)
        model, n_params = be.build_model(SPATIAL, TEMPORAL, MONTHS, task.seed)
        record["parameters"] = int(n_params)
        scratch_model = be.clone_model(model)  # exact initial weights, before pretraining

        def load(source: str):
            data = load_training_source(data_dir, source, task, smoke)
            expected = len(_rows_for(source, task, smoke))
            if int(data[2]) != expected:
                raise ValueError(f"{source}: n_train {data[2]} != expected {expected}")
            record["n_train"][source] = int(data[2])
            return data

        def fit(stage, net, data, epochs, lr, batch, order_seed):
            t0 = time.perf_counter()
            losses = be.fit_stage(
                model=net, dataset=data, stage_name=stage, epochs=epochs, lr=lr,
                batch_size=batch, weight_decay=djf.DEFAULT_WEIGHT_DECAY,
                grad_clip=djf.DEFAULT_GRAD_CLIP, order_seed=order_seed)
            record["train_mse"][stage] = djf._validate_stage_mse(stage, losses, epochs)
            record["elapsed_seconds"][stage] = time.perf_counter() - t0

        cmip = load("CMIP5")
        fit("pre", model, cmip, pre_ep, djf.DEFAULT_PRE_LR, djf.DEFAULT_PRE_BATCH_SIZE, task.seed)
        del cmip
        pre_model = be.clone_model(model)  # CMIP5-pretrained snapshot before SODA

        soda = load("SODA")
        for stage, net in (("post", model), ("scratch", scratch_model)):
            fit(stage, net, soda, ft_ep, djf.DEFAULT_FT_LR, djf.DEFAULT_FT_BATCH_SIZE,
                task.seed + 1)  # identical SODA batch order for both branches
        del soda

        models = {"pre": pre_model, "post": model, "scratch": scratch_model}
        saved = be.freeze_and_save_weights(models, run_dir)
        for stage, fname in djf.WEIGHT_FILENAMES.items():
            path = run_dir / fname
            if saved.get(stage) != fname or not path.is_file() or path.stat().st_size <= 0:
                raise IOError(f"Weight snapshot missing or empty before evaluation: {path}")
        record["weights"] = dict(saved)
        record["weights_saved_before_eval"] = True
        record["final_train_mse"] = {s: record["train_mse"][s][-1] for s in djf.STAGES}

        if not smoke:  # GODAS is opened here for the first time
            t_eval = time.perf_counter()
            godas = load_godas(data_dir, task)
            if int(godas[2]) != djf.GODAS_EVAL_ROWS:
                raise ValueError(f"Expected {djf.GODAS_EVAL_ROWS} GODAS rows, got {godas[2]}")
            truth = be.extract_truth(godas)
            preds = {s: be.predict(models[s], godas, djf.DEFAULT_FT_BATCH_SIZE) for s in djf.STAGES}
            djf.atomic_write_predictions_csv(run_dir / "predictions.csv", djf.GODAS_YEARS, truth, preds)
            record["elapsed_seconds"]["eval"] = time.perf_counter() - t_eval

        record["elapsed_seconds"]["total"] = time.perf_counter() - t_total
        record["status"] = "completed"
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        record["elapsed_seconds"]["total"] = time.perf_counter() - t_total
        _write_failed(run_dir, record, task, exc)
        raise


# --------------------------------------------------------------------------- CLI
def _task_id_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid task id {text!r}")
    if not 0 <= value < N_TASKS:
        raise argparse.ArgumentTypeError(f"task id must be in 0..{N_TASKS - 1}, got {value}")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train one Niño3.4 lead/season grid task (FNO + Transformer).")
    p.add_argument("--task-id", type=_task_id_arg, required=True, help=f"0..{N_TASKS - 1}")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--threads", type=_positive_int, default=1)
    p.add_argument("--smoke", action="store_true",
                   help="first 8 CMIP5/SODA rows, 1 epoch each, no GODAS; output under <out-root>/smoke/")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_task(args.task_id, args.out_root, args.data, args.threads, args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
