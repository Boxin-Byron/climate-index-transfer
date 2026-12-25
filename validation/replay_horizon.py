"""Independent read-only replay audit for multi-horizon Nino3.4 runs (L=2..23).

Independently loads raw SODA/GODAS NetCDF (never CMIP5), checks 24-month overlaps,
causal first-year ocean masks, 10 XRO states, back-calculated origins o = t + 1 - L,
CPU single-forward replays, run.json manifests/hashes/proofs, and NPZ grids, then
writes a new audit JSON without overwriting. Stdlib-only top level (Python 3.9).
"""
import argparse, json, math, os, sys
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION, AUDIT_SCHEMA_VERSION = "horizon_v1", "horizon_audit_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = ("blind", "shared", "local", "state", "both", "ro", "xro", "shrink", "linear")
SEEDS: Tuple[int, ...] = (42, 43, 44)
TASKS: Tuple[Tuple[str, int], ...] = tuple((v, s) for v in VARIANTS for s in SEEDS)
DISTILL_VARIANTS = frozenset(("ro", "xro", "linear", "shrink"))
PHYSICS_VARIANTS = frozenset(("ro", "xro", "linear"))
VARIANT_FLAGS: Dict[str, Tuple[bool, bool, bool]] = {
    "blind": (False, False, False), "shared": (False, False, True), "local": (True, False, True),
    "state": (False, True, True), "both": (True, True, True), "ro": (True, True, True),
    "xro": (True, True, True), "shrink": (True, True, True), "linear": (True, True, True),
}
N_LEADS, N_SEASONS, N_STATES, N_LAT, N_LON = 22, 12, 10, 24, 72
MIN_LEAD, MAX_LEAD, RECORD_MONTHS, OVERLAP_MONTHS = 2, 23, 36, 24
MAX_ABS, DEFAULT_ATOL, EVAL_BATCH = 100.0, 2e-5, 64
CODE_FILES: Dict[str, str] = {
    "train_horizon.py": "scripts/train_horizon.py", "horizon_data.py": "scripts/horizon_data.py",
    "horizon.py": "models/horizon.py", "recharge.py": "models/recharge.py",
    "factorial.py": "models/factorial.py", "climate_indices.py": "indices/climate_indices.py",
}
WEIGHT_FILENAMES: Dict[str, str] = {"pre": "pre.pt", "dev": "dev.pt", "post": "post.pt"}
OUTPUT_FILENAMES: Dict[str, str] = {"dev": "dev.npz", "godas": "godas.npz"}
ELAPSED_KEYS, VERSION_KEYS = ("pre", "dev", "post", "dev_eval", "godas_eval", "total"), ("python", "numpy", "scipy", "torch")
EPOCH_ROW_KEYS = frozenset(("epoch", "lambda", "loss", "obs_mse", "distill_mse"))
HYPERPARAM_KEYS = frozenset(("pre_epochs", "ft_epochs", "pre_lr", "ft_lr", "weight_decay", "grad_clip",
                             "pre_batch_size", "ft_batch_size", "lambda_schedule", "splits", "threads", "deterministic"))
PHYS_MONTH_SPLITS: Dict[str, str] = {"cmip_phys_months": "cmip", "soda_dev_phys_months": "soda_dev_train", "soda_post_phys_months": "soda_post_train"}
FORMAL_SPEC: Dict[str, Any] = {
    "pre_epochs": 24, "ft_epochs": 10,
    "splits": {"cmip": [0, 141], "soda_dev_train": [0, 74], "soda_dev_val": [77, 100], "soda_post_train": [0, 100], "godas_eval": [2, 36]},
    "samples": {
        "cmip_members": 21, "pre_issues": 35973, "pre_valid_targets": 781704, "cmip_phys_months": 1716,
        "dev_issues": 909, "dev_valid_targets": 19536, "soda_dev_phys_months": 912,
        "post_issues": 1221, "post_valid_targets": 26400, "soda_post_phys_months": 1224,
        "dev_val_issues": 297, "dev_val_valid_targets": 6072, "godas_issues": 429, "godas_valid_targets": 8976,
    },
    "sources": {
        "SODA": {"input": "SODA.input.36mon.1871_1970.nc", "label": "SODA.label.12mon.1873_1972.nc", "rows": 100},
        "GODAS": {"input": "GODAS.input.36mon.1980_2015.nc", "label": "GODAS.label.12mn_3mv.1982_2017.nc", "rows": 36},
    },
}
_Box = Tuple[float, float, float, float]
STATE_SPECS: Tuple[Tuple[int, str, int, _Box, Optional[_Box]], ...] = (
    (0, "NINO34", 0, (-5.0, 5.0, 190.0, 240.0), None), (1, "EQ_T300", 1, (-5.0, 5.0, 120.0, 280.0), None),
    (2, "NPMM", 0, (10.0, 25.0, 200.0, 240.0), None), (3, "SPMM", 0, (-25.0, -15.0, 250.0, 270.0), None),
    (4, "IOBW", 0, (-20.0, 20.0, 40.0, 100.0), None), (5, "IOD", 0, (-10.0, 10.0, 50.0, 70.0), (-10.0, 0.0, 90.0, 110.0)),
    (6, "SIOD", 0, (-25.0, -10.0, 65.0, 85.0), (-30.0, -5.0, 90.0, 120.0)), (7, "NTA", 0, (5.0, 25.0, 305.0, 345.0), None),
    (8, "ATL3", 0, (-3.0, 3.0, 340.0, 360.0), None), (9, "SASD", 0, (-40.0, -30.0, 330.0, 350.0), (-25.0, -15.0, 340.0, 360.0)),
)

def _req(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _is_str(v: Any) -> bool: return isinstance(v, str) and len(v) > 0
def _file_sha256(path: Path) -> str: return sha256(Path(path).read_bytes()).hexdigest()
def _ensure_repo() -> None:
    if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
def _load_json_strict(path: Path) -> Any:
    def _reject(tok: str) -> Any: raise ValueError(f"Non-standard JSON constant {tok!r}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)

def compute_expected_code_sha(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    root, out = Path(repo_root), {}
    for name, rel in CODE_FILES.items():
        p = root / rel; _req(p.is_file() and p.stat().st_size > 0, f"Missing repo code file: {p}"); out[name] = _file_sha256(p)
    return out

def expected_lambda_schedule(variant: str, pre_epochs: int = 24, ft_epochs: int = 10) -> Dict[str, List[float]]:
    _req(variant in VARIANT_FLAGS, f"Unknown variant {variant!r}")
    if variant not in DISTILL_VARIANTS: return {"pre": [0.0] * pre_epochs, "dev": [0.0] * ft_epochs, "post": [0.0] * ft_epochs}
    ft = [max(0.0, 0.5 - 0.125 * i) for i in range(ft_epochs)]
    return {"pre": [0.5] * pre_epochs, "dev": list(ft), "post": list(ft)}

def select_tasks(part: int = 0, parts: int = 1, tasks: Sequence[Tuple[str, int]] = TASKS) -> List[Tuple[int, str, int]]:
    _req(_is_int(parts) and parts >= 1 and _is_int(part) and 0 <= part < parts, f"Invalid shard part={part!r}, parts={parts!r}")
    selected = [(i, v, s) for i, (v, s) in enumerate(tasks) if i % parts == part]
    _req(len(selected) > 0, f"Empty shard for part={part}, parts={parts} over {len(tasks)} tasks")
    return selected

def resolve_output_path(out_dir: Path, part: int = 0, parts: int = 1) -> Path:
    _req(_is_int(parts) and parts >= 1 and _is_int(part) and 0 <= part < parts, f"Invalid shard part={part!r}, parts={parts!r}")
    return Path(out_dir) / ("audit.json" if parts == 1 else f"part_{part:02d}_of_{parts:02d}.json")

def write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically without ever overwriting an existing target file."""
    target = Path(path)
    if target.exists(): raise FileExistsError(f"Output file already exists (refusing overwrite): {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = target.parent / f".{target.name}.{os.getpid()}.{id(payload)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as h: h.write(data); h.flush(); os.fsync(h.fileno())
        try: os.link(str(tmp), str(target))
        except FileExistsError: raise
        except OSError:
            with open(str(target), "xb") as h: h.write(data); h.flush(); os.fsync(h.fileno())
    finally:
        with suppress(OSError):
            if tmp.exists(): tmp.unlink()

def _import_horizon_net() -> Any:
    _ensure_repo(); from models.horizon import HorizonNet; return HorizonNet
def _import_area_weights() -> Any:
    _ensure_repo(); from indices.climate_indices import area_weights; return area_weights

def compute_states(fields: Any, lat: Any, lon: Any, source: str) -> Any:
    """Compute 10 XRO modal input states using first-year static masks and spherical weights."""
    import numpy as np
    _req(fields.ndim == 4 and fields.shape[1:] == (2, N_LAT, N_LON) and fields.shape[0] >= 12, f"Bad fields shape: {fields.shape}")
    area_weights = _import_area_weights()
    masks = (np.any(fields[:12, 0] != 0, axis=0), np.any(fields[:12, 1] != 0, axis=0))
    states = np.empty((fields.shape[0], N_STATES), dtype=np.float32)
    def _box_mean(series: Any, box: _Box, mask: Any, tag: str) -> Any:
        w = area_weights(lat, lon, box); use = (w > 0) & mask
        _req(bool(np.any(use)), f"No wet cells in box {tag}")
        return np.average(series[:, use].astype(np.float64, copy=False), axis=-1, weights=w[use])
    for idx, name, ch, box_w, box_e in STATE_SPECS:
        val = _box_mean(fields[:, ch], box_w, masks[ch], f"{source}:{name}_W" if box_e else f"{source}:{name}")
        if box_e is not None: val = val - _box_mean(fields[:, ch], box_e, masks[ch], f"{source}:{name}_E")
        states[:, idx] = val.astype(np.float32)
    _req(bool(np.isfinite(states).all()), f"Non-finite states reconstructed for {source}")
    return np.ascontiguousarray(states, dtype=np.float32)

def load_source_nc(data_dir: Path, source: str, source_spec: Optional[Mapping[str, Any]] = None) -> Tuple[Any, Any, Any]:
    """Independently load raw SODA or GODAS NetCDF (never opens CMIP5)."""
    import numpy as np
    from scipy.io import netcdf_file
    _req(source in ("SODA", "GODAS"), f"Refusing unsupported/forbidden NetCDF source {source!r}")
    spec = FORMAL_SPEC["sources"][source] if source_spec is None else source_spec
    rows = spec["rows"]
    _req(_is_int(rows) and rows >= 1, f"Invalid row count for {source}: {rows!r}")
    in_path, lbl_path = Path(data_dir) / str(spec["input"]), Path(data_dir) / str(spec["label"])
    _req(in_path.is_file() and lbl_path.is_file(), f"Missing NetCDF for {source}: {in_path} / {lbl_path}")
    fields = np.empty((12 * rows + OVERLAP_MONTHS, 2, N_LAT, N_LON), dtype=np.float32)
    with netcdf_file(str(in_path), "r", mmap=False) as ds:
        axes: Dict[str, Any] = {}
        for k, exp in (("lev", np.arange(1, RECORD_MONTHS + 1)), ("lat", np.arange(-55, 61, 5)), ("lon", np.arange(0, 360, 5))):
            _req(k in ds.variables, f"Missing axis {k!r} in {in_path.name}")
            axes[k] = np.array(ds.variables[k].data, copy=True)
            _req(axes[k].ndim == 1 and bool(np.array_equal(axes[k], exp)), f"Bad {k} axis in {in_path.name}")
        for c, ch in enumerate(("sst", "t300")):
            _req(ch in ds.variables and ds.variables[ch].shape == (rows, RECORD_MONTHS, N_LAT, N_LON), f"Bad {ch} in {in_path.name}")
            block = np.array(ds.variables[ch].data, dtype=np.float32, copy=True)
            _req(bool(np.isfinite(block).all()) and float(np.max(np.abs(block))) <= MAX_ABS
                 and (rows <= 1 or bool(np.array_equal(block[1:, :OVERLAP_MONTHS], block[:-1, 12:]))), f"Invalid/overlap {ch} in {source}")
            fields[: 12 * rows, c], fields[12 * rows :, c] = block[:, :12].reshape(12 * rows, N_LAT, N_LON), block[-1, 12:]
    with netcdf_file(str(lbl_path), "r", mmap=False) as ds:
        _req("lev" in ds.variables and "pr" in ds.variables, f"Missing lev/pr in {lbl_path.name}")
        lev, var = np.array(ds.variables["lev"].data, copy=True), ds.variables["pr"]  # Archived 3-month Nino3.4 target, NOT precipitation.
        _req(lev.ndim == 1 and bool(np.array_equal(lev, np.arange(1, N_SEASONS + 1))) and var.shape == (rows, N_SEASONS, 1, 1), f"Bad lev/pr in {lbl_path.name}")
        labels = np.array(var.data[:, :, 0, 0], dtype=np.float32, copy=True)
        _req(bool(np.isfinite(labels).all()) and float(np.max(np.abs(labels))) <= MAX_ABS, f"Invalid labels in {lbl_path.name}")
    return np.ascontiguousarray(fields, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.float32), compute_states(fields, axes["lat"], axes["lon"], source)

def build_issue_plan(n_months: int, first: int, stop: int) -> Dict[str, Any]:
    """Back-calculate unique origins o = t + 1 - L from every target cell (r, m, L)."""
    _req(_is_int(n_months) and _is_int(first) and _is_int(stop) and 0 <= first < stop, f"Invalid split [{first}, {stop})")
    raw_cells: List[Tuple[int, int, int, int]] = []
    origin_set = set()
    for r in range(first, stop):
        for m in range(N_SEASONS):
            t = OVERLAP_MONTHS + 12 * r + m
            for lead in range(MIN_LEAD, MAX_LEAD + 1):
                o = t + 1 - lead
                _req(2 <= o < t < n_months, f"Origin/target out of bounds for r={r}, m={m}, L={lead}: o={o}, t={t}, n={n_months}")
                origin_set.add(o); raw_cells.append((o, lead - MIN_LEAD, m, r - first))
    origins = tuple(sorted(origin_set))
    o_to_idx = {o: idx for idx, o in enumerate(origins)}
    return {"origins": origins, "entries": tuple((o_to_idx[o], l, m, y) for o, l, m, y in raw_cells), "first": first, "stop": stop, "n_years": stop - first}

def _configure_cpu_torch() -> None:
    import torch; torch.set_num_threads(1)
    if hasattr(torch, "get_num_interop_threads") and torch.get_num_interop_threads() != 1:
        with suppress(RuntimeError): torch.set_num_interop_threads(1)
def _count_params(model: Any) -> int:
    return sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in model.parameters())
def load_model_strict(weight_path: Path, variant: str, model_cls: Optional[Any] = None) -> Tuple[Any, int]:
    import torch
    _req(variant in VARIANT_FLAGS, f"Unknown variant {variant!r}"); _configure_cpu_torch()
    cls = _import_horizon_net() if model_cls is None else model_cls
    sd = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    _req(isinstance(sd, Mapping), f"{weight_path}: expected state_dict mapping")
    model = cls(*VARIANT_FLAGS[variant]); model.load_state_dict(sd, strict=True); model.eval()
    return model, _count_params(model)

def replay_model_on_plan(model: Any, fields: Any, states: Any, plan: Mapping[str, Any]) -> Any:
    """Run one CPU forward pass per unique issue o and scatter into (22, 12, n_years)."""
    import numpy as np, torch
    origins, n_years = np.asarray(plan["origins"], dtype=np.int64), int(plan["n_years"])
    n_orig = int(origins.size); issue_preds = np.empty((n_orig, N_LEADS), dtype=np.float32); model.eval()
    with torch.inference_mode():
        for start in range(0, n_orig, EVAL_BATCH):
            stop = min(start + EVAL_BATCH, n_orig); o_b = origins[start:stop]
            x_b = np.stack([fields[int(o) - 2 : int(o) + 1] for o in o_b], axis=0)
            s_b = np.stack([states[int(o) - 2 : int(o) + 1] for o in o_b], axis=0)
            out = model(torch.from_numpy(np.ascontiguousarray(x_b, dtype=np.float32)),
                        torch.from_numpy(np.ascontiguousarray(o_b, dtype=np.int64)),
                        torch.from_numpy(np.ascontiguousarray(s_b, dtype=np.float32)))
            _req(tuple(out.shape) == (stop - start, N_LEADS), f"Unexpected replay shape {tuple(out.shape)}")
            issue_preds[start:stop] = out.detach().cpu().numpy().astype(np.float32, copy=False)
    _req(bool(np.isfinite(issue_preds).all()), "Non-finite predictions during replay")
    entries = np.asarray(plan["entries"], dtype=np.int64)
    o_idx, l_idx, m_idx, y_idx = entries[:, 0], entries[:, 1], entries[:, 2], entries[:, 3]
    filled = np.zeros((N_LEADS, N_SEASONS, n_years), dtype=np.int64); np.add.at(filled, (l_idx, m_idx, y_idx), 1)
    _req(bool(np.all(filled == 1)), f"Cells not filled exactly once (min={filled.min()}, max={filled.max()})")
    grid = np.empty((N_LEADS, N_SEASONS, n_years), dtype=np.float32); grid[l_idx, m_idx, y_idx] = issue_preds[o_idx, l_idx]
    _req(bool(np.isfinite(grid).all()), "Non-finite values in replayed grid")
    return np.ascontiguousarray(grid, dtype=np.float32)

def check_manifest(
    run_dir: Path, variant: str, seed: int, expected_code_sha: Mapping[str, str], *,
    expected_params: Optional[int] = None, spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Independently verify run directory artifacts, run.json schema, hashes, and proofs."""
    _req(variant in VARIANT_FLAGS, f"Unknown variant {variant!r}")
    cfg, rdir = (FORMAL_SPEC if spec is None else spec), Path(run_dir)
    _req(rdir.is_dir() and not (rdir / "failed.json").exists()
         and all((rdir / fn).is_file() and (rdir / fn).stat().st_size > 0 for fn in ("run.json", "pre.pt", "dev.pt", "post.pt", "dev.npz", "godas.npz")),
         f"Missing/empty artifact or failed.json present: {rdir}")
    info, flags = _load_json_strict(rdir / "run.json"), VARIANT_FLAGS[variant]
    exp_flags = {"local": flags[0], "state": flags[1], "season": flags[2]}
    _req(isinstance(info, dict) and info.get("schema_version") == SCHEMA_VERSION and info.get("status") == "completed"
         and info.get("smoke") is False and info.get("variant") == variant and _is_int(info.get("seed")) and info["seed"] == seed
         and info.get("distill_mode") == (variant if variant in DISTILL_VARIANTS else None), f"{rdir}: identity/status mismatch")
    mf, params = info.get("model_flags"), info.get("parameters")
    _req(isinstance(mf, dict) and set(mf) == set(exp_flags) and all(isinstance(mf[k], bool) and mf[k] is exp_flags[k] for k in exp_flags)
         and _is_int(params) and params > 0 and (expected_params is None or params == expected_params), f"{rdir}: flags/parameters mismatch")
    hp, pre_ep, ft_ep = info.get("hyperparams"), int(cfg["pre_epochs"]), int(cfg["ft_epochs"])
    _req(isinstance(hp, dict) and set(hp) == HYPERPARAM_KEYS and hp.get("deterministic") is True
         and all(_is_int(hp[k]) and hp[k] == v for k, v in (("pre_epochs", pre_ep), ("ft_epochs", ft_ep), ("pre_batch_size", 128), ("ft_batch_size", 20), ("threads", 1)))
         and all(_is_num(hp[k]) and float(hp[k]) == v for k, v in (("pre_lr", 0.002), ("ft_lr", 0.0005), ("weight_decay", 0.0001), ("grad_clip", 1.0))),
         f"{rdir}: invalid hyperparams")
    exp_lams, ls, exp_splits, splits = expected_lambda_schedule(variant, pre_ep, ft_ep), hp["lambda_schedule"], cfg["splits"], hp["splits"]
    _req(isinstance(ls, dict) and set(ls) == {"pre", "dev", "post"}
         and all(isinstance(ls[s], list) and len(ls[s]) == len(q) and all(_is_num(x) and float(x) == y for x, y in zip(ls[s], q)) for s, q in exp_lams.items()),
         f"{rdir}: lambda_schedule mismatch")
    _req(isinstance(splits, dict) and set(splits) == set(exp_splits)
         and all(isinstance(splits[k], list) and len(splits[k]) == 2 and all(_is_int(x) for x in splits[k]) and splits[k] == list(v) for k, v in exp_splits.items())
         and splits["soda_dev_train"][1] + 3 <= splits["soda_dev_val"][0], f"{rdir}: splits/gap mismatch")
    exp_samples, samples, is_phys = cfg["samples"], info.get("samples"), (variant in PHYSICS_VARIANTS)
    _req(isinstance(samples, dict) and set(samples) == set(exp_samples), f"{rdir}: bad samples keys")
    for k, exp_v in exp_samples.items():
        if k in PHYS_MONTH_SPLITS:
            _req((_is_int(samples[k]) and samples[k] == int(exp_v) and samples[k] == OVERLAP_MONTHS + 12 * splits[PHYS_MONTH_SPLITS[k]][1])
                 if is_phys else (samples[k] is None), f"{rdir}: samples.{k} mismatch")
        else:
            _req(_is_int(samples[k]) and samples[k] == int(exp_v), f"{rdir}: samples.{k} mismatch")
    el, is_dist = info.get("epoch_losses"), (variant in DISTILL_VARIANTS)
    _req(isinstance(el, dict) and set(el) == {"pre", "dev", "post"}, f"{rdir}: bad epoch_losses keys")
    for stg, exp_seq in exp_lams.items():
        rows = el[stg]; _req(isinstance(rows, list) and len(rows) == len(exp_seq), f"{rdir}: epoch_losses.{stg} length mismatch")
        for idx, (row, exp_lam) in enumerate(zip(rows, exp_seq), start=1):
            _req(isinstance(row, dict) and set(row) == EPOCH_ROW_KEYS and _is_int(row["epoch"]) and row["epoch"] == idx
                 and _is_num(row["lambda"]) and float(row["lambda"]) == exp_lam and _is_num(row["loss"]) and float(row["loss"]) >= 0.0
                 and _is_num(row["obs_mse"]) and float(row["obs_mse"]) >= 0.0, f"{rdir}: bad epoch_losses.{stg}[{idx}]")
            lv, ov, dv = float(row["loss"]), float(row["obs_mse"]), row["distill_mse"]
            _req((_is_num(dv) and float(dv) >= 0.0 and (lv == ov if exp_lam == 0.0 else abs(lv - ((1.0 - exp_lam) * ov + exp_lam * float(dv))) <= 1e-6 * max(1.0, lv)))
                 if is_dist else (dv is None and lv == ov), f"{rdir}: loss mismatch in {stg}[{idx}]")
    es, vers, hashes = info.get("elapsed_seconds"), info.get("versions"), info.get("sha256")
    actual_w = {fn: _file_sha256(rdir / fn) for fn in WEIGHT_FILENAMES.values()}
    actual_o = {fn: _file_sha256(rdir / fn) for fn in OUTPUT_FILENAMES.values()}
    _req(isinstance(es, dict) and set(es) == set(ELAPSED_KEYS) and all(_is_num(es[k]) and float(es[k]) >= 0.0 for k in ELAPSED_KEYS)
         and isinstance(vers, dict) and set(vers) == set(VERSION_KEYS) and all(_is_str(vers[k]) for k in VERSION_KEYS)
         and info.get("weights") == WEIGHT_FILENAMES and info.get("outputs") == OUTPUT_FILENAMES
         and isinstance(hashes, dict) and set(hashes) == {"code", "weights", "outputs"}
         and hashes["code"] == dict(expected_code_sha) and hashes["weights"] == actual_w and hashes["outputs"] == actual_o, f"{rdir}: metadata/sha256 mismatch")
    proof = info.get("save_before_eval_proof")
    _req(isinstance(proof, dict) and proof.get("weights_saved_before_eval") is True and proof.get("godas_opened") is True
         and proof.get("weights_unchanged_after_eval") is True and _is_str(proof.get("weights_saved_at_utc")), f"{rdir}: bad proof flags")
    t_s, t_d, t_g = proof.get("weights_saved_at_monotonic"), proof.get("dev_eval_started_at_monotonic"), proof.get("godas_opened_at_monotonic")
    _req(_is_num(t_s) and _is_num(t_d) and _is_num(t_g) and float(t_s) <= float(t_d) <= float(t_g)
         and proof.get("pre_eval_weight_sha256") == actual_w and proof.get("post_eval_weight_sha256") == actual_w, f"{rdir}: bad proof timing/hash")
    return info

def _verify_npz(npz_path: Path, keys: Sequence[str], exp_truth: Any, replayed: Mapping[str, Any], atol: float) -> Tuple[Dict[str, float], Dict[str, Any]]:
    import numpy as np
    with np.load(str(npz_path), allow_pickle=False) as z:
        _req(set(z.files) == set(keys), f"{npz_path}: unexpected keys {z.files!r}")
        arrays = {k: np.array(z[k], copy=True) for k in keys}
    for k, arr in arrays.items():
        _req(arr.dtype == np.float32 and arr.shape == exp_truth.shape and bool(np.isfinite(arr).all()), f"{npz_path}[{k!r}]: bad array")
    _req(bool(np.array_equal(arrays["truth"], exp_truth)), f"{npz_path}: truth mismatch vs NetCDF")
    errs = {k: float(np.max(np.abs(arrays[k].astype(np.float64) - rep.astype(np.float64)))) for k, rep in replayed.items()}
    for k, err in errs.items(): _req(math.isfinite(err) and err <= atol, f"{npz_path}[{k!r}]: max_abs_err={err:.3e} > atol={atol:.3e}")
    return errs, arrays

def _ensemble_rmse(preds_by_seed: Mapping[int, Any], truth: Any, lead_slice: slice) -> float:
    import numpy as np
    ens = np.mean([preds_by_seed[s] for s in SEEDS], axis=0, dtype=np.float64)
    return float(np.mean(np.sqrt(np.mean((ens[lead_slice] - truth[lead_slice].astype(np.float64)) ** 2, axis=-1))))

def audit_runs(
    runs_root: Path, data_dir: Path, *, part: int = 0, parts: int = 1, atol: float = DEFAULT_ATOL,
    repo_root: Path = REPO_ROOT, expected_code_sha: Optional[Mapping[str, str]] = None,
    spec: Optional[Mapping[str, Any]] = None, tasks: Sequence[Tuple[str, int]] = TASKS, model_cls: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run independent replay audit across selected shard tasks and return report dict."""
    import numpy as np
    _req(_is_num(atol) and float(atol) >= 0.0, f"atol must be finite >= 0, got {atol!r}")
    atol_f, cfg, selected = float(atol), (FORMAL_SPEC if spec is None else spec), select_tasks(part, parts, tasks)
    code_sha = compute_expected_code_sha(repo_root) if expected_code_sha is None else dict(expected_code_sha)
    soda_f, soda_y, soda_s = load_source_nc(Path(data_dir), "SODA", cfg["sources"]["SODA"])
    godas_f, godas_y, godas_s = load_source_nc(Path(data_dir), "GODAS", cfg["sources"]["GODAS"])
    (dv0, dv1), (gd0, gd1) = map(int, cfg["splits"]["soda_dev_val"]), map(int, cfg["splits"]["godas_eval"])
    dev_plan, godas_plan = build_issue_plan(int(soda_f.shape[0]), dv0, dv1), build_issue_plan(int(godas_f.shape[0]), gd0, gd1)
    _req(len(dev_plan["origins"]) == int(cfg["samples"]["dev_val_issues"]) and len(dev_plan["entries"]) == int(cfg["samples"]["dev_val_valid_targets"])
         and len(godas_plan["origins"]) == int(cfg["samples"]["godas_issues"]) and len(godas_plan["entries"]) == int(cfg["samples"]["godas_valid_targets"]),
         "Reconstructed issue plan does not match expected sample counts")
    dev_truth = np.ascontiguousarray(np.broadcast_to(soda_y[dv0:dv1].T[None, :, :], (N_LEADS, N_SEASONS, dv1 - dv0)), dtype=np.float32)
    godas_truth = np.ascontiguousarray(np.broadcast_to(godas_y[gd0:gd1].T[None, :, :], (N_LEADS, N_SEASONS, gd1 - gd0)), dtype=np.float32)
    cls = _import_horizon_net() if model_cls is None else model_cls; _configure_cpu_torch()
    exp_params, task_records, seen_shas, params_by_var, saved_by_var = {}, [], [], {}, {}
    max_err = {"dev_pre": 0.0, "dev_dev": 0.0, "godas_pre": 0.0, "godas_post": 0.0}
    for t_idx, variant, seed in selected:
        if variant not in exp_params: exp_params[variant] = _count_params(cls(*VARIANT_FLAGS[variant]))
        exp_p, rdir = exp_params[variant], Path(runs_root) / variant / f"S{seed}"
        info = check_manifest(rdir, variant, seed, code_sha, expected_params=exp_p, spec=cfg)
        seen_shas.append(dict(info["sha256"]["code"])); params_by_var.setdefault(variant, set()).add(int(info["parameters"]))
        loaded = {s: load_model_strict(rdir / fn, variant, cls) for s, fn in WEIGHT_FILENAMES.items()}
        _req(all(p == exp_p for _, p in loaded.values()), f"{rdir}: loaded parameter count mismatch")
        pre_m, dev_m, post_m = loaded["pre"][0], loaded["dev"][0], loaded["post"][0]
        dev_errs, dev_arr = _verify_npz(rdir / "dev.npz", ("truth", "pre", "dev"), dev_truth,
                                        {"pre": replay_model_on_plan(pre_m, soda_f, soda_s, dev_plan), "dev": replay_model_on_plan(dev_m, soda_f, soda_s, dev_plan)}, atol_f)
        godas_errs, godas_arr = _verify_npz(rdir / "godas.npz", ("truth", "pre", "post"), godas_truth,
                                            {"pre": replay_model_on_plan(pre_m, godas_f, godas_s, godas_plan), "post": replay_model_on_plan(post_m, godas_f, godas_s, godas_plan)}, atol_f)
        saved_by_var.setdefault(variant, {})[seed] = {"dev_pre": dev_arr["pre"], "dev_dev": dev_arr["dev"], "godas_pre": godas_arr["pre"], "godas_post": godas_arr["post"]}
        errs = {"dev_pre": dev_errs["pre"], "dev_dev": dev_errs["dev"], "godas_pre": godas_errs["pre"], "godas_post": godas_errs["post"]}
        for k, v in errs.items(): max_err[k] = max(max_err[k], v)
        task_records.append({"task_index": t_idx, "variant": variant, "seed": seed, "parameters": exp_p,
                             **{f"{k}_max_err": v for k, v in errs.items()}, "dev_truth_exact": True, "godas_truth_exact": True})
    n_done = len(task_records)
    _req(all(s == seen_shas[0] for s in seen_shas) and all(len(ps) == 1 for ps in params_by_var.values()), "Aggregate consistency failed")
    ens_summary = {
        v: {name: _ensemble_rmse({s: bs[s][key] for s in SEEDS}, truth, slc) for name, key, truth, slc in (
            ("dev_pre_rmse_all", "dev_pre", dev_truth, slice(None)), ("dev_dev_rmse_all", "dev_dev", dev_truth, slice(None)),
            ("godas_pre_rmse_all", "godas_pre", godas_truth, slice(None)), ("godas_post_rmse_all", "godas_post", godas_truth, slice(None)),
            ("godas_post_rmse_13_23", "godas_post", godas_truth, slice(11, 22)))}
        for v, bs in sorted(saved_by_var.items()) if all(s in bs for s in SEEDS)
    }
    return {
        "schema_version": AUDIT_SCHEMA_VERSION, "status": "PASS", "runs_root": str(runs_root), "data_dir": str(data_dir), "part": part, "parts": parts, "atol": atol_f,
        "totals": {"tasks_verified": n_done, "expected_tasks_in_shard": len(selected), "weights_replayed": 3 * n_done,
                   "stage_replays": 4 * n_done, "dev_cells_checked": n_done * int(dev_truth.size), "godas_cells_checked": n_done * int(godas_truth.size)},
        "max_errors": {**max_err, "overall": max(max_err.values()), "dev_truth_exact": True, "godas_truth_exact": True}, "tasks": task_records,
        "aggregate_checks": {"is_full_audit": bool(parts == 1 and n_done == len(tasks)), "shard_complete": bool(n_done == len(selected)),
                             "code_sha256_consistent": True, "parameters_consistent_per_variant": True, "truth_grids_identical_across_tasks": True, "ensemble_rmse_summary": ens_summary},
    }

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent replay audit for multi-horizon Nino3.4 runs.")
    for flag, kw in (("--runs-root", {"type": Path, "default": Path("runs/horizon-v1")}), ("--data", {"type": Path, "default": Path("data")}),
                     ("--out", {"type": Path, "default": Path("runs/horizon-audit-v1")}), ("--part", {"type": int, "default": 0}),
                     ("--parts", {"type": int, "default": 1}), ("--atol", {"type": float, "default": DEFAULT_ATOL})):
        p.add_argument(flag, **kw)
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        out_path = resolve_output_path(args.out, args.part, args.parts)
        if out_path.exists(): raise FileExistsError(f"Output file already exists (refusing overwrite): {out_path}")
        report = audit_runs(args.runs_root, args.data, part=args.part, parts=args.parts, atol=args.atol)
        write_json_exclusive(out_path, report); tot = report["totals"]
        print(f"PASS: verified {tot['tasks_verified']} tasks ({tot['weights_replayed']} weights, max_err={report['max_errors']['overall']:.3e}) -> {out_path}")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr); return 1

if __name__ == "__main__": sys.exit(main())
