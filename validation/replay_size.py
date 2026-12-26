"""Independent read-only replay audit for runs/size-v1 (4 cells x 40 seeds = 160 tasks).

Re-reads raw GODAS NetCDF only (where variable "pr" is the archived Nino3.4 3-month
label, not precipitation), verifies directory completeness, run.json manifests, and
SHA-256 digests, strictly loads all 4 fno_tf CPU weights per task (640 total), and
replays predictions within atol. Strictly read-only; lazy-imports numpy and torch.
"""
import argparse, json, math, sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from validation import replay_lead_controls as rlc  # noqa: E402

SCHEMA_VERSION, VARIANT = "size_control_v1", "fno_tf"
CELLS: Tuple[Tuple[int, int], ...] = ((15, 4), (15, 12), (21, 4), (21, 12))
SEASONS: Dict[int, str] = {4: "AMJ", 12: "DJF"}
SEEDS: Tuple[int, ...] = tuple(range(42, 82))
STAGES: Tuple[str, ...] = ("pre08", "pre24", "ft08", "ft24")
WEIGHT_FILENAMES: Dict[str, str] = {s: "%s.pt" % s for s in STAGES}
IGNORED_DIRS: Tuple[str, ...] = ("logs", "smoke")
CODE_FILES: Tuple[str, ...] = (
    "models/factorial.py", "models/lead_controls.py", "scripts/train_djf.py",
    "scripts/train_grid.py", "scripts/lead_controls.py", "scripts/size_control.py",
)
PRE_EPOCHS, PRE_CKPT_EPOCH, FT_EPOCHS = 24, 8, 10
PRE_BATCH_SIZE, FT_BATCH_SIZE = 128, rlc.BATCH_SIZE
PRE_LR, FT_LR, WEIGHT_DECAY, GRAD_CLIP, DEFAULT_ATOL = 0.002, 0.0005, 0.0001, 1.0, 2e-5
NPZ_KEYS: Tuple[str, ...] = ("years", "truth") + STAGES
SizeTask = NamedTuple("SizeTask", [("task_id", int), ("lead", int), ("month", int), ("seed", int), ("run_rel", str)])


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and bool(rlc._HEX64.fullmatch(val))


def encode_task(lead: int, month: int, seed: int) -> int:
    rlc._req(rlc._is_int(lead) and rlc._is_int(month) and rlc._is_int(seed) and (lead, month) in CELLS and seed in SEEDS,
             "invalid task coordinates: lead=%r month=%r seed=%r" % (lead, month, seed))
    return (seed - SEEDS[0]) * len(CELLS) + CELLS.index((lead, month))


def expected_tasks() -> List[SizeTask]:
    return [SizeTask(encode_task(lead, month, seed), lead, month, seed, "L%02d-M%02d-S%d" % (lead, month, seed))
            for seed in SEEDS for lead, month in CELLS]


def check_runs_root(runs_root: Path, tasks: Sequence[SizeTask]) -> None:
    rlc._req(len(tasks) > 0, "expected task list is empty")
    rlc._req(runs_root.is_dir(), "--runs-root is not a directory")
    want = {t.run_rel for t in tasks}
    have = {p.name for p in runs_root.iterdir() if not (p.name in IGNORED_DIRS and p.is_dir())}
    rlc._req(have == want, "runs_root mismatch: %d missing, %d extra" % (len(want - have), len(have - want)))
    for task in tasks:
        rd = runs_root / task.run_rel
        rlc._req(rd.is_dir() and not (rd / "failed.json").exists(), "%s missing dir or has failed.json" % task.run_rel)


def validate_manifest(info: Dict[str, Any], task: SizeTask) -> None:
    rlc._req(
        isinstance(info, dict) and info.get("schema_version") == SCHEMA_VERSION and info.get("status") == "completed"
        and info.get("smoke") is False and info.get("error") is None and info.get("variant") == VARIANT
        and task.month in SEASONS and info.get("season") == SEASONS[task.month]
        and info.get("weights_saved_before_eval") is True
        and info.get("predictions_file") == "predictions.npz" and info.get("weights") == WEIGHT_FILENAMES,
        "%s: invalid manifest header/status" % task.run_rel,
    )
    for key, want in (
        ("task_id", task.task_id), ("lead", task.lead), ("month", task.month), ("seed", task.seed),
        ("months", rlc.INPUT_MONTHS), ("parameters", rlc.EXPECTED_PARAMS[VARIANT]),
        ("pre_epochs", PRE_EPOCHS), ("pre_ckpt_epoch", PRE_CKPT_EPOCH), ("ft_epochs", FT_EPOCHS),
        ("pre_batch_size", PRE_BATCH_SIZE), ("ft_batch_size", FT_BATCH_SIZE), ("n_eval", rlc.GODAS_EVAL_ROWS),
    ):
        rlc._req(rlc._is_int(info.get(key)) and info[key] == want, "%s: bad %s" % (task.run_rel, key))
    for key, want in (("pre_lr", PRE_LR), ("ft_lr", FT_LR), ("weight_decay", WEIGHT_DECAY), ("grad_clip", GRAD_CLIP)):
        rlc._req(rlc._close(info.get(key), want), "%s: bad %s" % (task.run_rel, key))
    nt, mse = info.get("n_train"), info.get("train_mse")
    rlc._req(isinstance(nt, dict) and set(nt) == {"CMIP5", "SODA"} and rlc._is_int(nt["CMIP5"]) and nt["CMIP5"] == rlc.CMIP5_ROWS
             and rlc._is_int(nt["SODA"]) and nt["SODA"] == rlc.SODA_ROWS, "%s: bad n_train" % task.run_rel)
    rlc._req(isinstance(mse, dict) and set(mse) == {"pre", "ft08", "ft24"}, "%s: bad train_mse keys" % task.run_rel)
    for key, n_ep in (("pre", PRE_EPOCHS), ("ft08", FT_EPOCHS), ("ft24", FT_EPOCHS)):
        seq = mse[key]
        rlc._req(isinstance(seq, list) and len(seq) == n_ep and all(rlc._is_num(x) and float(x) >= 0.0 for x in seq),
                 "%s: bad train_mse[%s]" % (task.run_rel, key))
    wsha, osha, csha = info.get("weight_sha256"), info.get("output_sha256"), info.get("code_sha256")
    rlc._req(isinstance(wsha, dict) and set(wsha) == set(STAGES) and all(_is_hex64(v) for v in wsha.values()), "%s: bad weight_sha256" % task.run_rel)
    rlc._req(isinstance(osha, dict) and set(osha) == {"predictions.npz"} and _is_hex64(osha["predictions.npz"]), "%s: bad output_sha256" % task.run_rel)
    rlc._req(isinstance(csha, dict) and set(csha) == set(CODE_FILES) and all(_is_hex64(v) for v in csha.values()), "%s: bad code_sha256" % task.run_rel)


def _load_predictions_npz(path: Path, run_rel: str) -> Dict[str, Any]:
    import numpy as np
    with np.load(str(path), allow_pickle=False) as npz:
        rlc._req(set(npz.files) == set(NPZ_KEYS), "%s: predictions.npz keys mismatch" % run_rel)
        arrs = {k: np.array(npz[k], copy=True) for k in NPZ_KEYS}
    years = arrs["years"]
    rlc._req(np.issubdtype(years.dtype, np.integer) and years.shape == (rlc.GODAS_EVAL_ROWS,)
             and bool(np.array_equal(years, np.asarray(rlc.GODAS_YEARS))), "%s: invalid years axis" % run_rel)
    for key in ("truth",) + STAGES:
        arr = arrs[key]
        rlc._req(arr.dtype == np.float64 and arr.shape == (rlc.GODAS_EVAL_ROWS,) and bool(np.isfinite(arr).all()),
                 "%s: invalid %s array" % (run_rel, key))
    return arrs


def verify_size_runs(runs_root: Path, data_dir: Path, atol: float = DEFAULT_ATOL) -> Dict[str, Any]:
    rlc._req(rlc._is_num(atol) and float(atol) >= 0.0, "--atol must be finite and >= 0")
    tol, tasks = float(atol), expected_tasks()
    check_runs_root(runs_root, tasks)
    import numpy as np, torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    # Read raw GODAS only; NetCDF "pr" is the archived Nino3.4 3-month label, NOT precipitation.
    godas_rows = range(rlc.GODAS_SKIP, rlc.GODAS_ROWS)
    godas_x = rlc._read_nc(data_dir / rlc.INPUT_FILES["GODAS"], rlc.GODAS_ROWS, godas_rows, rlc.CHANNELS["GODAS"])
    godas_y = rlc._read_nc(data_dir / rlc.LABEL_FILES["GODAS"], rlc.GODAS_ROWS, godas_rows)
    cell_x, cell_y = {}, {}
    for lead, month in CELLS:
        cal = rlc.calendar_spec(lead, month)
        s0, s1 = cal["input_slice"]
        cell_x[(lead, month)], cell_y[(lead, month)] = godas_x[:, s0:s1], godas_y[:, cal["col"]].astype(np.float64)
    max_truth_err, weights_replayed, code_variants = 0.0, 0, set()
    max_stage_err: Dict[str, float] = {s: 0.0 for s in STAGES}
    for task in tasks:
        rd = runs_root / task.run_rel
        info = rlc.load_json_strict(rd / "run.json")
        validate_manifest(info, task)
        code_variants.add(json.dumps(info["code_sha256"], sort_keys=True))
        rlc._req(len(code_variants) == 1, "%s: code_sha256 inconsistent across tasks" % task.run_rel)
        pp = rd / "predictions.npz"
        rlc._req(pp.is_file() and pp.stat().st_size > 0 and rlc._sha256_file(pp) == info["output_sha256"]["predictions.npz"],
                 "%s: predictions.npz missing or sha256 mismatch" % task.run_rel)
        arrs, cell = _load_predictions_npz(pp, task.run_rel), (task.lead, task.month)
        truth_err = float(np.max(np.abs(arrs["truth"] - cell_y[cell])))
        rlc._req(math.isfinite(truth_err) and truth_err <= tol, "%s: truth mismatch %.2e" % (task.run_rel, truth_err))
        max_truth_err = max(max_truth_err, truth_err)
        for stage in STAGES:
            wp = rd / WEIGHT_FILENAMES[stage]
            rlc._req(wp.is_file() and wp.stat().st_size > 0 and rlc._sha256_file(wp) == info["weight_sha256"][stage],
                     "%s: %s missing or sha256 mismatch" % (task.run_rel, WEIGHT_FILENAMES[stage]))
            model = rlc._load_model_strict("controls", VARIANT, wp)
            err = float(np.max(np.abs(rlc._predict_batches(model, cell_x[cell]) - arrs[stage])))
            rlc._req(math.isfinite(err) and err <= tol, "%s: %s replay mismatch %.2e" % (task.run_rel, stage, err))
            max_stage_err[stage], weights_replayed = max(max_stage_err[stage], err), weights_replayed + 1
    return {"tasks": len(tasks), "weights_replayed": weights_replayed, "atol": tol,
            "max_truth_err": max_truth_err, "max_stage_err": max_stage_err}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Independent read-only replay audit for runs/size-v1.")
    ap.add_argument("--runs-root", type=Path, default=Path("runs/size-v1"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        res = verify_size_runs(args.runs_root, args.data, args.atol)
    except Exception as exc:
        print("FAIL: %s" % rlc.sanitize_message(str(exc)), file=sys.stderr)
        return 1
    st = res["max_stage_err"]
    print("PASS: tasks=%d weights=%d max_truth=%.3e pre08=%.3e pre24=%.3e ft08=%.3e ft24=%.3e atol=%.1e" % (
        res["tasks"], res["weights_replayed"], res["max_truth_err"],
        st["pre08"], st["pre24"], st["ft08"], st["ft24"], res["atol"],
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
