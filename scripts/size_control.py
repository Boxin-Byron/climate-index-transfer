"""Ensemble-size & pretraining-budget control (4 cells x 40 seeds = 160 tasks).

Cells: L15/L21 x month 4 (AMJ)/12 (DJF); seeds 42..81 (fixed3 = 42..44).
Runs one 24-epoch CMIP5 pretraining of fno_tf (epoch-8 deepcopy pre08 + pre24),
fine-tunes ft08/ft24 on SODA (10 epochs, seed+1), freezes/saves all 4 weights
before GODAS, and supports full --summarize verification and public CSV export.
"""
import argparse, csv, io, itertools, json, os, re, shutil, sys, time
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts import lead_controls as lc  # noqa: E402
from scripts import train_grid  # noqa: E402

djf = train_grid.djf
SCHEMA_VERSION, VARIANT = "size_control_v1", "fno_tf"
CELLS: Tuple[Tuple[int, int], ...] = ((15, 4), (15, 12), (21, 4), (21, 12))
SEEDS: Tuple[int, ...] = tuple(range(42, 82))
FIXED3_SEEDS: Tuple[int, ...] = (42, 43, 44)
N_TASKS = len(SEEDS) * len(CELLS)  # 160
STAGES: Tuple[str, ...] = ("pre08", "pre24", "ft08", "ft24")
WEIGHT_FILENAMES: Dict[str, str] = {s: f"{s}.pt" for s in STAGES}
PRE_CKPT_EPOCH, PRE_EPOCHS, FT_EPOCHS = 8, djf.DEFAULT_PRE_EPOCHS, djf.DEFAULT_FT_EPOCHS
REPLAY_TOL, TRUTH_TOL = 2e-5, 1e-6
BOOTSTRAP_SEED, BOOTSTRAP_BLOCK, DEFAULT_DRAWS = 20261225, 3, 10000
IGNORED_DIRS: Tuple[str, ...] = ("logs", "smoke")
CODE_FILES: Tuple[str, ...] = (
    "models/factorial.py", "models/lead_controls.py", "scripts/train_djf.py",
    "scripts/train_grid.py", "scripts/lead_controls.py", "scripts/size_control.py",
)
COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("ft24_n40_minus_ft24_n3", "ft24_n40", "ft24_n3"), ("ft24_n40_minus_ham", "ft24_n40", "ham"),
    ("ft08_n40_minus_ft24_n40", "ft08_n40", "ft24_n40"), ("ft08_n3_minus_ft24_n3", "ft08_n3", "ft24_n3"),
)
SUMMARY_HEADER = "scope lead month season ensemble stage n_members n_years r rmse bias sd_ratio".split()
TRIPLETS_HEADER = (
    "scope lead month season stage distribution_kind n_triplets n_valid_r fixed3_r r_mean r_sd r_min r_q025 r_q05 r_q25 r_q50 r_q75 r_q95 r_q975 r_max "
    "fixed3_rmse rmse_mean rmse_sd rmse_min rmse_q025 rmse_q05 rmse_q25 rmse_q50 rmse_q75 rmse_q95 rmse_q975 rmse_max"
).split()
PAIRED_HEADER = "scope lead month season comparison a b block_years draws seed delta_r r_low r_high delta_rmse rmse_low rmse_high".split()
AUDIT_HEADER = (
    "scope lead month season n_tasks n_replayed_weights max_replay_ft08_diff max_replay_ft24_diff replay_tol max_truth_diff_vs_godas max_truth_diff_vs_grid "
    "ft24_n3_vs_grid_post_max_abs_diff ft24_n3_vs_grid_post_delta_r ft24_n3_vs_grid_post_delta_rmse grid_post_note code_sha256_variants bootstrap_seed bootstrap_block bootstrap_draws"
).split()
_HEX64, _PATHLIKE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"[A-Za-z]:[\\/]|[\\/]")


# --------------------------------------------------------------------------- tasks & helpers
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)
def _check(cond: bool, msg: str, exc_cls: type = ValueError) -> None:
    if not cond:
        raise exc_cls(msg)
def _check_pos_int(name: str, value: Any) -> int:
    _check(_is_int(value) and value >= 1, f"{name} must be a positive integer, got {value!r}")
    return value
def decode_task(task_id: int) -> train_grid.GridTask:
    """Decode task_id in 0..159 to GridTask (independent of train_grid's 3-seed limit)."""
    _check(_is_int(task_id) and 0 <= task_id < N_TASKS, f"task_id must be in 0..{N_TASKS - 1}, got {task_id!r}")
    lead, month = CELLS[task_id % len(CELLS)]
    return train_grid.GridTask(task_id=task_id, lead=lead, month=month, seed=SEEDS[0] + task_id // len(CELLS))
def encode_task(lead: int, month: int, seed: int) -> int:
    """Inverse of decode_task for (lead, month) in CELLS and seed in 42..81."""
    _check(_is_int(lead) and _is_int(month) and _is_int(seed) and (lead, month) in CELLS and seed in SEEDS,
           f"Invalid task coordinates: lead={lead!r}, month={month!r}, seed={seed!r}")
    return (seed - SEEDS[0]) * len(CELLS) + CELLS.index((lead, month))
def expected_tasks() -> List[train_grid.GridTask]:
    return [decode_task(i) for i in range(N_TASKS)]
def _sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()
def compute_code_sha256(repo_root: Path) -> Dict[str, str]:
    root = Path(repo_root)
    return {rel: _sha256_file(root / rel) for rel in CODE_FILES}
def _load_json_strict(path: Path) -> Any:
    def _reject(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant {tok!r} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)
def _atomic_write_bin(path: Path, writer: Callable[[Any], None]) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    try:
        with tmp.open("wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
def _write_failed(run_dir: Path, record: Dict[str, Any], task: train_grid.GridTask, exc: BaseException) -> None:
    err = f"{type(exc).__name__}: {exc}"
    for payload in (dict(record, status="failed", task_id=task.task_id, error=err),
                    {"schema_version": SCHEMA_VERSION, "status": "failed", "task_id": task.task_id, "error": err}):
        try:
            djf.atomic_write_json(run_dir / "failed.json", payload)
            return
        except Exception:
            continue


# --------------------------------------------------------------------------- backend
class SizeControlBackend(lc.LeadControlsBackend):
    """Extends LeadControlsBackend with 4-stage saving, npz export, and weight replay."""

    def freeze_and_save_four(self, models: Mapping[str, Any], run_dir: Path) -> Dict[str, str]:
        import torch
        saved: Dict[str, str] = {}
        for stage in STAGES:
            net = models[stage]
            net.eval()
            net.requires_grad_(False)
            fname, target = WEIGHT_FILENAMES[stage], run_dir / WEIGHT_FILENAMES[stage]
            _atomic_write_bin(target, lambda fh, sd=net.state_dict(): torch.save(sd, fh))
            _check(target.is_file() and target.stat().st_size > 0, f"Saved weight missing or empty: {target}", IOError)
            saved[stage] = fname
        return saved

    def save_predictions_npz(self, path: Path, years: Sequence[int], truth: Sequence[float], preds: Mapping[str, Sequence[float]]) -> None:
        import numpy as np
        yr_tuple = tuple(int(y) for y in years)
        _check(yr_tuple == djf.GODAS_YEARS, f"years must be 1984..2017 (34 rows), got {len(yr_tuple)}")
        arrays: Dict[str, Any] = {"years": np.asarray(yr_tuple, dtype=np.int32)}
        for key, vals in [("truth", truth)] + [(s, preds[s]) for s in STAGES]:
            arr = np.asarray(vals, dtype=np.float64)
            _check(arr.shape == (djf.GODAS_EVAL_ROWS,) and bool(np.isfinite(arr).all()), f"Invalid/non-finite array: {key}")
            arrays[key] = arr
        _atomic_write_bin(path, lambda fh: np.savez(fh, **arrays))

    def replay_weight(self, weight_path: Path, godas_dataset: Tuple[Any, Any, int], seed: int, batch_size: int) -> List[float]:
        import torch
        model, _ = self.build_model(VARIANT, seed)
        try:
            state = torch.load(str(weight_path), map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(str(weight_path), map_location="cpu")
        _check(isinstance(state, Mapping), f"Weight file is not a pure state_dict: {weight_path}")
        model.load_state_dict(state, strict=True)
        return self.predict(model, godas_dataset, batch_size)


# --------------------------------------------------------------------------- training
def run_task(
    task_id: int, out_root: Any, data_dir: Any, threads: int = 1,
    pre_epochs: int = PRE_EPOCHS, pre_ckpt_epoch: int = PRE_CKPT_EPOCH, ft_epochs: int = FT_EPOCHS,
    backend: Optional[Any] = None, repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Train pre08/pre24/ft08/ft24 for one task; freeze weights before opening GODAS."""
    task = decode_task(task_id)
    threads, pre_epochs, pre_ckpt_epoch, ft_epochs = (_check_pos_int(k, v) for k, v in (
        ("threads", threads), ("pre_epochs", pre_epochs), ("pre_ckpt_epoch", pre_ckpt_epoch), ("ft_epochs", ft_epochs)))
    _check(pre_ckpt_epoch <= pre_epochs, f"pre_ckpt_epoch={pre_ckpt_epoch} exceeds pre_epochs={pre_epochs}")
    run_dir = Path(out_root) / train_grid.run_dir_name(task)
    run_dir.mkdir(parents=True, exist_ok=False)
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "status": "running", "task_id": task.task_id, "lead": task.lead,
        "month": task.month, "season": djf.SEASONS[task.month - 1], "seed": task.seed, "smoke": False,
        "months": train_grid.MONTHS, "variant": VARIANT, "parameters": None, "pre_epochs": pre_epochs,
        "pre_ckpt_epoch": pre_ckpt_epoch, "ft_epochs": ft_epochs, "pre_lr": djf.DEFAULT_PRE_LR,
        "ft_lr": djf.DEFAULT_FT_LR, "pre_batch_size": djf.DEFAULT_PRE_BATCH_SIZE, "ft_batch_size": djf.DEFAULT_FT_BATCH_SIZE,
        "weight_decay": djf.DEFAULT_WEIGHT_DECAY, "grad_clip": djf.DEFAULT_GRAD_CLIP, "n_train": {"CMIP5": None, "SODA": None},
        "n_eval": djf.GODAS_EVAL_ROWS, "train_mse": {"pre": [], "ft08": [], "ft24": []}, "weights": {},
        "weight_sha256": {}, "weights_saved_before_eval": False, "predictions_file": "predictions.npz", "output_sha256": {},
        "code_sha256": None, "elapsed_seconds": {"pre": 0.0, "ft08": 0.0, "ft24": 0.0, "eval": 0.0, "total": 0.0},
        "versions": None, "threads": threads, "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
    }
    t_total = time.perf_counter()
    try:
        be = backend if backend is not None else SizeControlBackend(repo_root=Path(repo_root))
        record["code_sha256"], record["versions"] = compute_code_sha256(Path(repo_root)), dict(be.get_versions())
        be.configure_runtime(threads, task.seed)
        model, n_params = be.build_model(VARIANT, task.seed)
        record["parameters"] = int(n_params)
        reg = {"weight_decay": djf.DEFAULT_WEIGHT_DECAY, "grad_clip": djf.DEFAULT_GRAD_CLIP}

        def load_src(source: str) -> Tuple[Any, Any, int]:
            ds = be.load_training_source(Path(data_dir), source, task, False)
            exp = len(train_grid._rows_for(source, task, False))
            _check(int(ds[2]) == exp, f"{source}: n_train {ds[2]} != expected {exp}")
            record["n_train"][source] = int(ds[2])
            return ds

        cmip, captured, t0 = load_src("CMIP5"), [], time.perf_counter()
        pre_losses = be.fit_stage(
            model, cmip, "pre", pre_epochs, djf.DEFAULT_PRE_LR, djf.DEFAULT_PRE_BATCH_SIZE,
            order_seed=task.seed, checkpoint_epochs=(pre_ckpt_epoch,),
            on_checkpoint=lambda ep, m: captured.append(be.clone_model(m)) if ep == pre_ckpt_epoch else None, **reg)
        record["elapsed_seconds"]["pre"] = float(max(0.0, time.perf_counter() - t0))
        record["train_mse"]["pre"] = djf._validate_stage_mse("pre", pre_losses, pre_epochs)
        _check(len(captured) == 1, f"Expected 1 epoch-{pre_ckpt_epoch} snapshot, got {len(captured)}", RuntimeError)
        pre08, pre24 = captured[0], be.clone_model(model)
        del cmip, model

        soda = load_src("SODA")
        ft08, ft24 = be.clone_model(pre08), be.clone_model(pre24)
        for stage, net in (("ft08", ft08), ("ft24", ft24)):
            t1 = time.perf_counter()
            losses = be.fit_stage(net, soda, stage, ft_epochs, djf.DEFAULT_FT_LR, djf.DEFAULT_FT_BATCH_SIZE, order_seed=task.seed + 1, **reg)
            record["elapsed_seconds"][stage] = float(max(0.0, time.perf_counter() - t1))
            record["train_mse"][stage] = djf._validate_stage_mse(stage, losses, ft_epochs)
        del soda

        models = {"pre08": pre08, "pre24": pre24, "ft08": ft08, "ft24": ft24}
        saved = be.freeze_and_save_four(models, run_dir)
        w_sha: Dict[str, str] = {}
        for stage, fname in WEIGHT_FILENAMES.items():
            wp = run_dir / fname
            _check(saved.get(stage) == fname and wp.is_file() and wp.stat().st_size > 0, f"Missing/empty weight: {wp}", IOError)
            w_sha[stage] = _sha256_file(wp)
        record["weights"], record["weight_sha256"], record["weights_saved_before_eval"] = {s: saved[s] for s in STAGES}, w_sha, True

        t_ev = time.perf_counter()
        godas = be.load_godas(Path(data_dir), task)
        _check(int(godas[2]) == djf.GODAS_EVAL_ROWS, f"Expected {djf.GODAS_EVAL_ROWS} GODAS rows, got {godas[2]}")
        truth = be.extract_truth(godas)
        preds = {s: be.predict(models[s], godas, djf.DEFAULT_FT_BATCH_SIZE) for s in STAGES}
        pred_path = run_dir / "predictions.npz"
        be.save_predictions_npz(pred_path, djf.GODAS_YEARS, truth, preds)
        _check(pred_path.is_file() and pred_path.stat().st_size > 0, f"Missing/empty predictions archive: {pred_path}", IOError)
        record["output_sha256"] = {"predictions.npz": _sha256_file(pred_path)}
        record["elapsed_seconds"]["eval"] = float(max(0.0, time.perf_counter() - t_ev))
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        record["status"] = "completed"
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        djf._cleanup_tmp_files(run_dir)
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        _write_failed(run_dir, record, task, exc)
        raise


# --------------------------------------------------------------------------- summarize
def _dist_stats(vec: Any) -> Tuple[int, List[float]]:
    import numpy as np
    v = np.asarray(vec, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0, [float("nan")] * 11
    return int(v.size), [float(v.mean()), float(v.std(ddof=0))] + [float(q) for q in np.percentile(v, [0, 2.5, 5, 25, 50, 75, 95, 97.5, 100])]

def _csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]], fmt_fn: Any) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(list(header))
    w.writerows([[fmt_fn(v) for v in r] for r in rows])
    text = buf.getvalue()
    _check(not _PATHLIKE.search(text), "Path-like string detected in public CSV output")
    return text

def _validate_run(run_dir: Path, task: train_grid.GridTask) -> Dict[str, Any]:
    _check(not (run_dir / "failed.json").exists() and (run_dir / "run.json").is_file(), f"{run_dir.name}: failed or missing run.json")
    info = _load_json_strict(run_dir / "run.json")
    exp_nt = {s: len(train_grid._rows_for(s, task, False)) for s in ("CMIP5", "SODA")}
    req_ints = (
        ("task_id", task.task_id), ("lead", task.lead), ("month", task.month), ("seed", task.seed),
        ("n_eval", djf.GODAS_EVAL_ROWS), ("months", train_grid.MONTHS),
        ("pre_epochs", PRE_EPOCHS), ("pre_ckpt_epoch", PRE_CKPT_EPOCH), ("ft_epochs", FT_EPOCHS),
    )
    _check(
        isinstance(info, dict) and info.get("schema_version") == SCHEMA_VERSION and info.get("status") == "completed"
        and info.get("smoke") is False and info.get("variant") == VARIANT
        and info.get("weights_saved_before_eval") is True and info.get("weights") == WEIGHT_FILENAMES
        and all(_is_int(info.get(k)) and info[k] == v for k, v in req_ints),
        f"{run_dir.name}: invalid manifest fields",
    )
    nt, csha, wsha, osha = (info.get(k) for k in ("n_train", "code_sha256", "weight_sha256", "output_sha256"))
    _check(isinstance(nt, dict) and nt == exp_nt and all(_is_int(v) and v > 0 for v in nt.values()), f"{run_dir.name}: n_train mismatch")
    _check(isinstance(csha, dict) and set(csha) == set(CODE_FILES) and all(isinstance(v, str) and _HEX64.match(v) for v in csha.values()), f"{run_dir.name}: invalid code_sha256")
    _check(isinstance(wsha, dict) and set(wsha) == set(STAGES), f"{run_dir.name}: invalid weight_sha256")
    for s, fname in WEIGHT_FILENAMES.items():
        wp = run_dir / fname
        _check(wp.is_file() and wp.stat().st_size > 0 and _sha256_file(wp) == wsha.get(s), f"{run_dir.name}: missing/corrupt {fname}")
    pp = run_dir / "predictions.npz"
    _check(isinstance(osha, dict) and pp.is_file() and pp.stat().st_size > 0 and _sha256_file(pp) == osha.get("predictions.npz"), f"{run_dir.name}: missing/corrupt predictions.npz")
    return info

def summarize(
    out_dir: Any, out_root: Any, grid_path: Any, data_dir: Any,
    threads: int = 1, draws: int = DEFAULT_DRAWS, backend: Optional[Any] = None, repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate 160 runs, replay 320 weights, audit vs grid.npz, and write public CSVs."""
    import numpy as np
    from scripts import score_grid as sg

    threads, draws = _check_pos_int("threads", threads), _check_pos_int("draws", draws)
    out_path, partial = Path(out_dir), Path(out_dir).with_name(Path(out_dir).name + ".partial")
    _check(not out_path.exists() and not partial.exists(), f"Output or stale .partial already exists: {out_path}", FileExistsError)
    runs_root = Path(out_root)
    _check(runs_root.is_dir(), f"out_root is not a directory: {runs_root}", FileNotFoundError)
    tasks = expected_tasks()
    want_dirs = {train_grid.run_dir_name(t) for t in tasks}
    have_dirs = {p.name for p in runs_root.iterdir() if not (p.name in IGNORED_DIRS and p.is_dir())}
    _check(want_dirs == have_dirs and all((runs_root / d).is_dir() for d in want_dirs),
           f"out_root mismatch: {len(want_dirs - have_dirs)} missing, {len(have_dirs - want_dirs)} extra")

    with np.load(str(Path(grid_path))) as g:
        _check(all(k in g for k in ("truth", "post", "ham")), "grid.npz missing required keys")
        g_truth, g_post, g_ham = (np.asarray(g[k], dtype=np.float64) for k in ("truth", "post", "ham"))
    _check(all(a.shape == (23, 12, djf.GODAS_EVAL_ROWS) and bool(np.isfinite(a).all()) for a in (g_truth, g_post, g_ham)), "grid.npz arrays malformed")

    be = backend if backend is not None else SizeControlBackend(repo_root=Path(repo_root))
    be.configure_runtime(threads, BOOTSTRAP_SEED)
    godas_ds: Dict[Tuple[int, int], Any] = {}
    truth4, ham4 = np.empty((len(CELLS), djf.GODAS_EVAL_ROWS)), np.empty((len(CELLS), djf.GODAS_EVAL_ROWS))
    for ci, (L, M) in enumerate(CELLS):
        ds = be.load_godas(Path(data_dir), train_grid.GridTask(0, L, M, FIXED3_SEEDS[0]))
        _check(int(ds[2]) == djf.GODAS_EVAL_ROWS, f"GODAS rows mismatch for L{L}-M{M}: {ds[2]}")
        godas_ds[(L, M)], truth4[ci], ham4[ci] = ds, np.asarray(be.extract_truth(ds), dtype=np.float64), g_ham[L - 1, M - 1]
        _check(bool(np.isfinite(truth4[ci]).all()) and float(np.max(np.abs(truth4[ci] - g_truth[L - 1, M - 1]))) <= TRUTH_TOL, f"GODAS vs grid truth mismatch for L{L}-M{M}")

    preds = {s: np.empty((len(CELLS), len(SEEDS), djf.GODAS_EVAL_ROWS), dtype=np.float64) for s in STAGES}
    max_rep = {st: [0.0] * len(CELLS) for st in ("ft08", "ft24")}
    max_t_godas, max_t_grid, code_variants = [0.0] * len(CELLS), [0.0] * len(CELLS), set()
    want_years = np.arange(djf.GODAS_FIRST_YEAR, djf.GODAS_LAST_YEAR + 1, dtype=np.int32)
    for task in tasks:
        ci, si, rdir = CELLS.index((task.lead, task.month)), SEEDS.index(task.seed), runs_root / train_grid.run_dir_name(task)
        info = _validate_run(rdir, task)
        code_variants.add(json.dumps(info["code_sha256"], sort_keys=True))
        with np.load(str(rdir / "predictions.npz")) as z:
            _check("years" in z and np.array_equal(z["years"], want_years), f"{rdir.name}: invalid years in predictions.npz")
            for k in ("truth",) + STAGES:
                _check(k in z and z[k].dtype == np.float64 and z[k].shape == (djf.GODAS_EVAL_ROWS,) and bool(np.isfinite(z[k]).all()), f"{rdir.name}: invalid {k!r}")
            dg, dr = float(np.max(np.abs(z["truth"] - truth4[ci]))), float(np.max(np.abs(z["truth"] - g_truth[task.lead - 1, task.month - 1])))
            _check(dg <= TRUTH_TOL and dr <= TRUTH_TOL, f"{rdir.name}: truth mismatch (godas={dg:.3g}, grid={dr:.3g})")
            max_t_godas[ci], max_t_grid[ci] = max(max_t_godas[ci], dg), max(max_t_grid[ci], dr)
            for s in STAGES:
                preds[s][ci, si] = z[s]
        for st in ("ft08", "ft24"):
            rep = np.asarray(be.replay_weight(rdir / WEIGHT_FILENAMES[st], godas_ds[(task.lead, task.month)], task.seed, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
            _check(rep.shape == (djf.GODAS_EVAL_ROWS,) and bool(np.isfinite(rep).all()), f"{rdir.name}: invalid replay for {st}")
            diff = float(np.max(np.abs(rep - preds[st][ci, si])))
            _check(diff <= REPLAY_TOL, f"{rdir.name}: {st} replay diff {diff:.3g} > {REPLAY_TOL:.1g}")
            max_rep[st][ci] = max(max_rep[st][ci], diff)
    _check(len(code_variants) == 1, f"code_sha256 not identical across 160 runs ({len(code_variants)} variants)")

    ens: Dict[str, Any] = {"ham": ham4}
    for s in STAGES:
        ens[f"{s}_n3"], ens[f"{s}_n40"] = preds[s][:, :3, :].mean(axis=1), preds[s].mean(axis=1)
    pt = {k: sg.metrics(v, truth4) for k, v in ens.items()}

    mspecs = [(f"{s}_n3", "n3", s, 3) for s in STAGES] + [(f"{s}_n40", "n40", s, 40) for s in STAGES] + [("ham", "ham", "ham", "")]
    summary_rows = [
        ["cell", L, M, djf.SEASONS[M - 1], el, sl, nm, djf.GODAS_EVAL_ROWS, pt[k]["r"][ci], pt[k]["rmse"][ci], pt[k]["bias"][ci], pt[k]["sd_ratio"][ci]]
        for ci, (L, M) in enumerate(CELLS) for k, el, sl, nm in mspecs
    ] + [
        ["mean4", "", "", "MEAN4", el, sl, nm, djf.GODAS_EVAL_ROWS, float(pt[k]["r"].mean()), float(pt[k]["rmse"].mean()), float(pt[k]["bias"].mean()), float(pt[k]["sd_ratio"].mean())]
        for k, el, sl, nm in mspecs
    ]

    combos = np.array(list(itertools.combinations(range(len(SEEDS)), 3)), dtype=np.intp)
    n_trip, dkind, triplet_rows = int(combos.shape[0]), "member_combination_quantiles_not_time_ci", []
    for st in ("ft08", "ft24"):
        r_all, m_all = np.empty((len(CELLS), n_trip)), np.empty((len(CELLS), n_trip))
        for ci, (L, M) in enumerate(CELLS):
            arr = preds[st][ci]
            tm = sg.metrics((arr[combos[:, 0]] + arr[combos[:, 1]] + arr[combos[:, 2]]) / 3.0, truth4[ci])
            r_all[ci], m_all[ci] = tm["r"], tm["rmse"]
            n_vr, r_st = _dist_stats(tm["r"])
            triplet_rows.append(["cell", L, M, djf.SEASONS[M - 1], st, dkind, n_trip, n_vr, float(tm["r"][0])] + r_st + [float(tm["rmse"][0])] + _dist_stats(tm["rmse"])[1])
        r_m4, m_m4 = r_all.mean(axis=0), m_all.mean(axis=0)
        n_vr4, r_st4 = _dist_stats(r_m4)
        triplet_rows.append(["mean4", "", "", "MEAN4", st, dkind, n_trip, n_vr4, float(r_m4[0])] + r_st4 + [float(m_m4[0])] + _dist_stats(m_m4)[1])

    idx = sg.block_indices(djf.GODAS_EVAL_ROWS, BOOTSTRAP_BLOCK, draws, BOOTSTRAP_SEED)
    boot = {k: sg.boot_metrics(ens[k], truth4, idx) for k in ("ft24_n40", "ft24_n3", "ft08_n40", "ft08_n3", "ham")}
    paired_rows: List[List[Any]] = []
    for comp, a, b in COMPARISONS:
        (ra, ma), (rb, mb) = boot[a], boot[b]
        for ci, (L, M) in enumerate(CELLS):
            dr, rl, rh = sg._r_interval(pt[a]["r"][ci] - pt[b]["r"][ci], ra[:, ci] - rb[:, ci])
            ml, mh = sg._ci(ma[:, ci] - mb[:, ci])
            paired_rows.append(["cell", L, M, djf.SEASONS[M - 1], comp, a, b, BOOTSTRAP_BLOCK, draws, BOOTSTRAP_SEED, dr, rl, rh, float(pt[a]["rmse"][ci] - pt[b]["rmse"][ci]), ml, mh])
        dr4, rl4, rh4 = sg._r_interval(pt[a]["r"].mean() - pt[b]["r"].mean(), (ra - rb).mean(axis=1))
        ml4, mh4 = sg._ci((ma - mb).mean(axis=1))
        paired_rows.append(["mean4", "", "", "MEAN4", comp, a, b, BOOTSTRAP_BLOCK, draws, BOOTSTRAP_SEED, dr4, rl4, rh4, float(pt[a]["rmse"].mean() - pt[b]["rmse"].mean()), ml4, mh4])

    audit_rows, gp_stats = [], []
    gp_note = lambda d: "exact_within_2e-5" if d <= REPLAY_TOL else "cross_platform_fp_drift_recorded_original_grid_unmodified"
    for ci, (L, M) in enumerate(CELLS):
        gp = g_post[L - 1, M - 1]
        d_abs, mg = float(np.max(np.abs(ens["ft24_n3"][ci] - gp))), sg.metrics(gp, truth4[ci])
        d_r, d_m = float(pt["ft24_n3"]["r"][ci] - mg["r"]), float(pt["ft24_n3"]["rmse"][ci] - mg["rmse"])
        gp_stats.append((d_abs, d_r, d_m))
        audit_rows.append(["cell", L, M, djf.SEASONS[M - 1], len(SEEDS), 2 * len(SEEDS), max_rep["ft08"][ci], max_rep["ft24"][ci], REPLAY_TOL, max_t_godas[ci], max_t_grid[ci], d_abs, d_r, d_m, gp_note(d_abs), len(code_variants), BOOTSTRAP_SEED, BOOTSTRAP_BLOCK, draws])
    max_gp = max(x[0] for x in gp_stats)
    audit_rows.append(["all4", "", "", "ALL4", N_TASKS, 2 * N_TASKS, max(max_rep["ft08"]), max(max_rep["ft24"]), REPLAY_TOL, max(max_t_godas), max(max_t_grid), max_gp, float(np.mean([x[1] for x in gp_stats])), float(np.mean([x[2] for x in gp_stats])), gp_note(max_gp), len(code_variants), BOOTSTRAP_SEED, BOOTSTRAP_BLOCK, draws])

    files = {"summary.csv": _csv_text(SUMMARY_HEADER, summary_rows, sg.fmt), "triplets.csv": _csv_text(TRIPLETS_HEADER, triplet_rows, sg.fmt),
             "paired.csv": _csv_text(PAIRED_HEADER, paired_rows, sg.fmt), "audit.csv": _csv_text(AUDIT_HEADER, audit_rows, sg.fmt)}
    partial.mkdir(parents=True, exist_ok=False)
    try:
        for name, text in files.items():
            with (partial / name).open("x", encoding="utf-8", newline="") as fh:
                fh.write(text)
        _check(not out_path.exists(), f"Output directory appeared during summarize: {out_path}", FileExistsError)
        os.rename(str(partial), str(out_path))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return out_path


# --------------------------------------------------------------------------- CLI
def _int_arg(lo: int, hi: Optional[int] = None) -> Callable[[str], int]:
    def _parse(text: str) -> int:
        try:
            val = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
        if val < lo or (hi is not None and val > hi):
            raise argparse.ArgumentTypeError(f"out of range: {val}")
        return val
    return _parse
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Work Package Q: 4-cell x 40-seed size & budget control.")
    p.add_argument("--task-id", type=_int_arg(0, N_TASKS - 1), default=None, help=f"0..{N_TASKS - 1}")
    p.add_argument("--summarize", action="store_true", help="verify all 160 runs and write aggregated CSVs")
    p.add_argument("--out-root", type=Path, default=Path("runs/size-v1"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--grid", type=Path, default=Path("runs/lead-scores-v1/grid.npz"))
    p.add_argument("--out", type=Path, default=None, help="output dir for --summarize (must not exist)")
    p.add_argument("--threads", type=_int_arg(1), default=1)
    p.add_argument("--draws", type=_int_arg(1), default=DEFAULT_DRAWS)
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.summarize == (args.task_id is not None):
        parser.error("Specify exactly one of --task-id or --summarize.")
    if args.summarize and args.out is None:
        parser.error("--summarize requires --out.")
    if args.summarize:
        summarize(args.out, args.out_root, args.grid, args.data, args.threads, args.draws)
    else:
        run_task(args.task_id, args.out_root, args.data, args.threads)
    return 0
if __name__ == "__main__":
    sys.exit(main())
