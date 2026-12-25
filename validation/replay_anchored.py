"""Independent replay and statistical audit for anchored fine-tuning runs.

Verifies the 4-mode x 3-seed diagnostic in ``docs/transfer-drift.md`` against
``models/anchored.py``, ``scripts/train_anchored.py`` (``anchored_v1``), and
``scripts/score_anchored.py`` (``anchored_score_v1``). Top-level imports are
Python 3.9 stdlib only; CPU single-threaded; never imports ``models.anchored.midpoint``
or any training/scoring script.
"""
import argparse, csv, json, math, os, sys
from collections.abc import Mapping
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

AUDIT_SCHEMA_VERSION, REPO_ROOT = "anchored_audit_v1", Path(__file__).resolve().parents[1]
MODES: Tuple[str, ...] = ("full", "labels", "readout", "adapter")
SEEDS: Tuple[int, ...] = (42, 43, 44)
TASKS: Tuple[Tuple[str, int], ...] = tuple((m, s) for m in MODES for s in SEEDS)
WEIGHT_FILES: Tuple[str, ...] = ("dev_early.pt", "dev_final.pt", "post_early.pt", "post_final.pt")
OUTPUT_FILES: Tuple[str, ...] = ("dev.npz", "godas.npz")
PRE_PARAMS, ADAPTER_SEED_OFFSET = 98518, 20
MODE_PARAMS: Dict[str, Tuple[int, int]] = {"full": (98518, 98518), "labels": (98518, 98518), "readout": (98518, 65), "adapter": (99047, 529)}
READOUT_OPEN = frozenset(("decoder.fc2.weight", "decoder.fc2.bias"))
ADAPTER_OPEN = frozenset(("decoder.fc2.down.weight", "decoder.fc2.down.bias", "decoder.fc2.up.weight", "decoder.fc2.up.bias"))
N_LEADS, N_SEASONS, OVERLAP_MONTHS, EVAL_BATCH = 22, 12, 24, 64
DEFAULT_ATOL, TRUTH_GRID_TOL, PROBE_TOL, DELTA_TOL, CI_TOL = 2e-5, 1e-6, 1e-6, 1e-9, 1e-7
DEFAULT_DRAWS, DEFAULT_BOOT_SEED, BOOT_BLOCK, BOOT_CHUNK = 10000, 20261225, 3, 500
FOCAL_SLICE = slice(11, 22)
FOCAL_BASELINES: Tuple[Tuple[str, str], ...] = (("full", "post_final"), ("xro", "pre"), ("old", "post"), ("ham", "ref"))
SCORE_BASE_ALIAS: Dict[Tuple[str, str], str] = {("full", "post_final"): "full_final", ("xro", "pre"): "pre", ("old", "post"): "old", ("ham", "ref"): "ham"}
PRIMARY_HEADER: Tuple[str, ...] = (
    "dataset", "band", "season", "metric", "a", "b", "block_years", "draws", "n_years", "cells",
    "delta", "ci_low", "ci_high", "sim_family_size", "sim_half_width", "sim_low", "sim_high",
    "seed42_delta", "seed43_delta", "seed44_delta",
)
FORMAL_SPEC: Dict[str, Any] = {
    "ft_epochs": 10, "ft_batch_size": 20, "dev_issues": 909, "post_issues": 1221,
    "splits": {"soda_dev_train": [0, 74], "soda_dev_val": [77, 100], "soda_post_train": [0, 100], "godas_eval": [2, 36]},
    "updates": {"dev_early": 40, "dev_final": 460, "post_early": 50, "post_final": 620},
}

def _req(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _close(v: Any, x: float) -> bool: return _is_num(v) and abs(float(v) - x) <= 1e-12
def _is_hex64(v: Any) -> bool: return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def _file_sha256(path: Path) -> str: return sha256(Path(path).read_bytes()).hexdigest()
def _ensure_repo() -> None:
    if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
def _load_json_strict(path: Path) -> Any:
    def _reject(tok: str) -> Any: raise ValueError(f"Non-standard JSON constant {tok!r} in {path.name}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)
def expected_lambda_schedule(mode: str, epochs: int = 10) -> List[float]:
    _req(mode in MODES and _is_int(epochs) and epochs >= 1, f"Bad mode/epochs: {mode!r}/{epochs!r}")
    return [0.0] * epochs if mode == "labels" else [max(0.0, 0.5 - 0.125 * i) for i in range(epochs)]
def expected_npz_keys(mode: str, split: str) -> Tuple[str, ...]:
    _req(mode in MODES and split in ("dev", "godas"), f"Bad mode/split: {mode!r}/{split!r}")
    base = ("truth", "dev_early", "dev_final") if split == "dev" else ("truth", "dev_early", "dev_final", "post_early", "post_final")
    return base + (("dev_mid",) if split == "dev" else ("dev_mid", "post_mid")) if mode == "full" else base

def ensure_safe_out_path(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    out_p, out_res = Path(out_dir), Path(out_dir).resolve()
    for base in (Path(repo_root), Path.cwd()):
        res_dir = (base / "results").resolve()
        _req(out_res != res_dir and res_dir not in out_res.parents, f"Refusing to write under results/: {out_p}")
    _req(not out_p.is_file(), f"Output path is an existing file: {out_p}")
    return out_p / "audit.json"

def write_json_exclusive(path: Path, payload: Mapping[str, Any], repo_root: Path = REPO_ROOT) -> None:
    target = Path(path)
    ensure_safe_out_path(target.parent, repo_root=repo_root)
    if target.exists() or target.is_symlink(): raise FileExistsError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = target.parent / f".{target.name}.{os.getpid()}.{id(payload)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try: os.link(str(tmp), str(target))
        except FileExistsError: raise
        except OSError:
            with open(str(target), "xb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
    finally:
        with suppress(OSError):
            if tmp.exists(): tmp.unlink()

def _configure_cpu_torch() -> None:
    import torch
    torch.set_num_threads(1)
    if hasattr(torch, "get_num_interop_threads") and torch.get_num_interop_threads() != 1:
        with suppress(RuntimeError): torch.set_num_interop_threads(1)
def _tensor_finite(t: Any) -> bool:
    import torch
    return (bool(torch.isfinite(t.real).all()) and bool(torch.isfinite(t.imag).all())) if t.is_complex() else bool(torch.isfinite(t).all())
def _count_params(model: Any, trainable_only: bool = False) -> int:
    return sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in model.parameters() if not trainable_only or p.requires_grad)
def _clone_sd(sd: Mapping[str, Any]) -> Dict[str, Any]: return {k: v.detach().cpu().clone() for k, v in sd.items()}
def _load_state_dict(path: Path) -> Dict[str, Any]:
    import torch
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    _req(isinstance(sd, Mapping) and len(sd) > 0, f"{path}: expected non-empty state_dict Mapping")
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        _req(isinstance(k, str) and isinstance(v, torch.Tensor), f"{path}: bad entry {k!r}")
        t = v.detach().cpu()
        _req(_tensor_finite(t), f"{path}: non-finite tensor {k!r}")
        out[k] = t.clone()
    return out

def independent_midpoint(pre_state: Mapping[str, Any], adapted_state: Mapping[str, Any]) -> Dict[str, Any]:
    """Locally compute 0.5*(pre + adapted) on float/complex tensors; require equal non-float buffers."""
    import torch
    _req(isinstance(pre_state, Mapping) and len(pre_state) > 0 and isinstance(adapted_state, Mapping) and len(adapted_state) > 0, "Empty midpoint input")
    _req(set(pre_state.keys()) == set(adapted_state.keys()), "Midpoint key set mismatch")
    out: Dict[str, Any] = {}
    for k in pre_state:
        _req(isinstance(k, str) and isinstance(pre_state[k], torch.Tensor) and isinstance(adapted_state[k], torch.Tensor), f"Bad midpoint entry {k!r}")
        a, b = pre_state[k].detach().cpu(), adapted_state[k].detach().cpu()
        _req(a.shape == b.shape and a.dtype == b.dtype and _tensor_finite(a) and _tensor_finite(b), f"Bad midpoint tensor {k!r}")
        if a.is_floating_point() or a.is_complex():
            mid = (0.5 * (a + b)).to(dtype=a.dtype)
            _req(mid.dtype == a.dtype and _tensor_finite(mid), f"Invalid midpoint output {k!r}")
            out[k] = mid
        else:
            _req(bool(torch.equal(a, b)), f"Non-floating buffer mismatch on {k!r}")
            out[k] = a.clone()
    return out

def _resolve_build_model(fn: Optional[Callable[..., Any]]) -> Callable[..., Any]:
    if fn is not None: return fn
    _ensure_repo()
    from models.anchored import build_model
    return build_model

def verify_reference_model(
    mode: str, pre_state: Mapping[str, Any], pre_model: Any, seed: int, build_model_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[Any, Set[str], Set[str]]:
    import torch
    ref = _resolve_build_model(build_model_fn)(mode, _clone_sd(pre_state), seed)
    _req((_count_params(ref, False), _count_params(ref, True)) == MODE_PARAMS[mode], f"{mode}/S{seed}: param count mismatch")
    all_n, open_n = {n for n, _ in ref.named_parameters()}, {n for n, p in ref.named_parameters() if p.requires_grad}
    frozen_n, buf_n, rsd = all_n - open_n, {n for n, _ in ref.named_buffers()}, ref.state_dict()
    if mode in ("full", "labels"): _req(open_n == all_n, f"{mode}/S{seed}: expected all params trainable")
    elif mode == "readout": _req(open_n == READOUT_OPEN, f"{mode}/S{seed}: bad readout open params")
    else:
        _req(open_n == ADAPTER_OPEN and all(bool(torch.all(rsd[f"decoder.fc2.up.{t}"] == 0)) for t in ("weight", "bias")), f"adapter/S{seed}: bad open/zero-init")
        gen = torch.Generator().manual_seed(0)
        x, o, s = torch.randn((2, 3, 2, 24, 72), generator=gen, dtype=torch.float32), torch.tensor([10, 25], dtype=torch.long), torch.randn((2, 3, 10), generator=gen, dtype=torch.float32)
        ref.eval()
        pre_model.eval()
        with torch.inference_mode():
            ref_out, pre_out = ref(x, o, s), pre_model(x, o, s)
            _req(tuple(ref_out.shape) == (2, N_LEADS) and _tensor_finite(ref_out), f"adapter/S{seed}: bad probe output")
            diff = float((ref_out - pre_out).abs().max().item())
        _req(math.isfinite(diff) and diff <= PROBE_TOL, f"adapter/S{seed}: init diff {diff:.3e} > {PROBE_TOL}")
    for name in sorted(frozen_n | buf_n):
        pre_key = name.replace("decoder.fc2.base.", "decoder.fc2.") if mode == "adapter" else name
        _req(pre_key in pre_state and bool(torch.equal(rsd[name], pre_state[pre_key])), f"{mode}/S{seed}: ref {name!r} != pre_state")
    ref.eval()
    return ref, frozen_n, buf_n

def load_and_verify_checkpoint(
    wpath: Path, mode: str, pre_state: Mapping[str, Any], ref_sd: Mapping[str, Any],
    frozen_names: Set[str], buffer_names: Set[str], seed: int, build_model_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    import torch
    sd = _load_state_dict(wpath)
    if mode in ("full", "labels", "readout"): _req(set(sd.keys()) == set(pre_state.keys()), f"{wpath}: keys != pre_state")
    _req(set(sd.keys()) == set(ref_sd.keys()) and all(sd[k].shape == t.shape and sd[k].dtype == t.dtype for k, t in ref_sd.items()), f"{wpath}: keys/shape/dtype mismatch")
    model = _resolve_build_model(build_model_fn)(mode, _clone_sd(pre_state), seed)
    model.load_state_dict(sd, strict=True)
    model.eval()
    lsd = model.state_dict()
    for name in sorted(frozen_names | buffer_names): _req(bool(torch.equal(lsd[name], ref_sd[name])), f"{wpath}: frozen/buffer {name!r} mutated")
    return model, sd

def check_xro_source(horizon_root: Path, seed: int) -> Dict[str, Any]:
    rdir = Path(horizon_root) / "xro" / f"S{seed}"
    _req(rdir.is_dir() and not (rdir / "failed.json").exists() and all((rdir / f).is_file() and (rdir / f).stat().st_size > 0 for f in ("run.json", "pre.pt", "dev.npz", "godas.npz")), f"Missing/failed xro: {rdir}")
    info = _load_json_strict(rdir / "run.json")
    shas, proof, pre_sha = (info.get("sha256"), info.get("save_before_eval_proof"), _file_sha256(rdir / "pre.pt")) if isinstance(info, dict) else (None, None, "")
    wsha, osha = (shas.get("weights"), shas.get("outputs")) if isinstance(shas, dict) else (None, None)
    _req(isinstance(info, dict) and info.get("schema_version") == "horizon_v1" and info.get("status") == "completed" and info.get("smoke") is False
         and info.get("variant") == "xro" and info.get("distill_mode") == "xro" and _is_int(info.get("seed")) and info["seed"] == seed
         and _is_int(info.get("parameters")) and info["parameters"] == PRE_PARAMS and isinstance(wsha, dict) and wsha.get("pre.pt") == pre_sha
         and isinstance(osha, dict) and osha.get("dev.npz") == _file_sha256(rdir / "dev.npz") and osha.get("godas.npz") == _file_sha256(rdir / "godas.npz")
         and isinstance(proof, dict) and proof.get("weights_saved_before_eval") is True and proof.get("godas_opened") is True and proof.get("weights_unchanged_after_eval") is True
         and isinstance(proof.get("pre_eval_weight_sha256"), dict) and proof["pre_eval_weight_sha256"].get("pre.pt") == pre_sha
         and isinstance(proof.get("post_eval_weight_sha256"), dict) and proof["post_eval_weight_sha256"].get("pre.pt") == pre_sha, f"{rdir}: bad xro run.json/sha/proof")
    return {"dir": rdir, "pre_path": rdir / "pre.pt", "pre_sha256": pre_sha, "run_json_sha256": _file_sha256(rdir / "run.json")}

def check_anchored_manifest(
    run_dir: Path, mode: str, seed: int, expected_pre_sha: str, expected_src_run_sha: str, *, spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    _req(mode in MODES and _is_int(seed) and seed in SEEDS, f"Bad mode/seed: {mode!r}/{seed!r}")
    cfg, rdir = (FORMAL_SPEC if spec is None else spec), Path(run_dir)
    _req(rdir.is_dir() and not (rdir / "failed.json").exists() and all((rdir / fn).is_file() and (rdir / fn).stat().st_size > 0 for fn in ("run.json",) + WEIGHT_FILES + OUTPUT_FILES), f"Missing/failed artifacts in {rdir}")
    info = _load_json_strict(rdir / "run.json")
    _req(isinstance(info, dict) and info.get("schema_version") == "anchored_v1" and info.get("status") == "completed"
         and info.get("smoke", False) is False and info.get("mode") == mode and _is_int(info.get("seed")) and info["seed"] == seed, f"{rdir}: bad identity/status")
    sx, shas, proof = info.get("source_xro"), info.get("sha256"), info.get("save_before_eval_proof")
    actual_w, actual_o = {fn: _file_sha256(rdir / fn) for fn in WEIGHT_FILES}, {fn: _file_sha256(rdir / fn) for fn in OUTPUT_FILES}
    t_s, t_d, t_g = (proof.get(k) if isinstance(proof, dict) else None for k in ("weights_saved_at_monotonic", "dev_eval_started_at_monotonic", "godas_opened_at_monotonic"))
    _req(isinstance(sx, dict) and sx.get("variant") == "xro" and _is_int(sx.get("seed")) and sx["seed"] == seed
         and sx.get("pre_pt_sha256") == expected_pre_sha and sx.get("run_json_sha256") == expected_src_run_sha
         and isinstance(shas, dict) and isinstance(shas.get("source"), dict) and shas["source"].get("pre.pt") == expected_pre_sha
         and shas["source"].get("run.json") == expected_src_run_sha and shas.get("weights") == actual_w and shas.get("outputs") == actual_o
         and isinstance(shas.get("code"), dict) and len(shas["code"]) > 0 and all(isinstance(k, str) and len(k) > 0 and _is_hex64(v) for k, v in shas["code"].items())
         and isinstance(proof, dict) and proof.get("weights_saved_before_eval") is True and proof.get("godas_opened") is True and proof.get("weights_unchanged_after_eval") is True
         and _is_num(t_s) and _is_num(t_d) and _is_num(t_g) and float(t_s) <= float(t_d) <= float(t_g)
         and proof.get("pre_eval_weight_sha256") == actual_w and proof.get("post_eval_weight_sha256") == actual_w, f"{rdir}: source/sha256/proof mismatch")
    tot, tr = MODE_PARAMS[mode]
    params, hp, samples, steps, el = (info.get(k) for k in ("parameters", "hyperparams", "samples", "steps", "epoch_losses"))
    ft_ep, ft_bs = int(cfg["ft_epochs"]), int(cfg["ft_batch_size"])
    exp_sp, exp_u, exp_lam = cfg["splits"], {k: int(v) for k, v in cfg["updates"].items()}, expected_lambda_schedule(mode, ft_ep)
    _req(isinstance(params, dict) and set(params) == {"total", "trainable", "frozen"} and all(_is_int(params[k]) for k in params)
         and (params["total"], params["trainable"], params["frozen"]) == (tot, tr, tot - tr)
         and isinstance(hp, dict) and _is_int(hp.get("ft_epochs")) and hp["ft_epochs"] == ft_ep and _is_int(hp.get("ft_batch_size")) and hp["ft_batch_size"] == ft_bs
         and _is_int(hp.get("threads")) and hp["threads"] == 1 and hp.get("deterministic") is True and _close(hp.get("ft_lr"), 0.0005)
         and _close(hp.get("weight_decay"), 0.0001) and _close(hp.get("grad_clip"), 1.0) and _is_int(hp.get("order_seed")) and hp["order_seed"] == seed + 1
         and ((_is_int(hp.get("adapter_init_seed")) and hp["adapter_init_seed"] == seed + ADAPTER_SEED_OFFSET)
              if mode == "adapter" else ("adapter_init_seed" in hp and hp["adapter_init_seed"] is None)), f"{rdir}: params/hyperparams mismatch")
    es, splits, ls = hp.get("early_steps"), hp.get("splits"), hp.get("lambda_schedule")
    _req(isinstance(es, dict) and set(es) == {"dev", "post"} and _is_int(es["dev"]) and es["dev"] == exp_u["dev_early"] and _is_int(es["post"]) and es["post"] == exp_u["post_early"]
         and isinstance(splits, dict) and set(splits) == set(exp_sp) and splits["soda_dev_train"][1] + 3 <= splits["soda_dev_val"][0]
         and all(isinstance(splits[k], list) and len(splits[k]) == 2 and all(_is_int(x) for x in splits[k]) and splits[k] == list(v) for k, v in exp_sp.items())
         and isinstance(ls, dict) and set(ls) == {"dev", "post"}
         and all(isinstance(ls[s], list) and len(ls[s]) == ft_ep and all(_close(a, b) for a, b in zip(ls[s], exp_lam)) for s in ("dev", "post")), f"{rdir}: splits/lambda/early_steps mismatch")
    _req(isinstance(samples, dict) and _is_int(samples.get("dev_issues")) and samples["dev_issues"] == int(cfg["dev_issues"])
         and _is_int(samples.get("post_issues")) and samples["post_issues"] == int(cfg["post_issues"]), f"{rdir}: samples issues mismatch")
    for key, sname in (("soda_dev_phys_months", "soda_dev_train"), ("soda_post_phys_months", "soda_post_train")):
        exp_pm = None if mode == "labels" else OVERLAP_MONTHS + 12 * int(exp_sp[sname][1])
        _req(key in samples and ((samples[key] is None) if exp_pm is None else (_is_int(samples[key]) and samples[key] == exp_pm)), f"{rdir}: samples.{key} mismatch")
    dev_bpe, post_bpe = -(-int(cfg["dev_issues"]) // ft_bs), -(-int(cfg["post_issues"]) // ft_bs)
    _req(isinstance(steps, dict) and set(steps) == {"dev", "post"} and isinstance(el, dict) and set(el) == {"dev", "post"}, f"{rdir}: missing steps/epoch_losses")
    for st, bpe, e_step, f_step in (("dev", dev_bpe, exp_u["dev_early"], exp_u["dev_final"]), ("post", post_bpe, exp_u["post_early"], exp_u["post_final"])):
        sd_st = steps[st]
        _req(isinstance(sd_st, dict) and all(_is_int(sd_st.get(k)) for k in ("early_step", "early_epoch", "steps_per_epoch", "total_steps"))
             and (sd_st["early_step"], sd_st["early_epoch"], sd_st["steps_per_epoch"], sd_st["total_steps"]) == (e_step, 1, bpe, f_step)
             and 0 < e_step < bpe and f_step == ft_ep * bpe and isinstance(el[st], list) and len(el[st]) == ft_ep, f"{rdir}: steps/losses.{st} mismatch")
        for idx, (row, lam) in enumerate(zip(el[st], exp_lam), start=1):
            _req(isinstance(row, dict) and _is_int(row.get("epoch")) and row["epoch"] == idx and _close(row.get("lambda"), lam)
                 and _is_num(row.get("loss")) and float(row["loss"]) >= 0.0 and _is_num(row.get("obs_mse")) and float(row["obs_mse"]) >= 0.0 and "distill_mse" in row, f"{rdir}: bad epoch_losses.{st}[{idx}]")
            lv, ov, dv = float(row["loss"]), float(row["obs_mse"]), row["distill_mse"]
            _req((dv is None and abs(lv - ov) <= 1e-12) if mode == "labels" else (_is_num(dv) and float(dv) >= 0.0 and (abs(lv - ov) <= 1e-12 if lam == 0.0 else abs(lv - ((1.0 - lam) * ov + lam * float(dv))) <= 1e-6 * max(1.0, lv))), f"{rdir}: loss mismatch {st}[{idx}]")
    return info

def _replay_on_index(model: Any, fields: Any, states: Any, labels: Any, idx_tuple: Tuple[Any, ...], first: int, stop: int) -> Tuple[Any, Any]:
    import numpy as np, torch
    member, origin, row, month, valid = idx_tuple
    n_years, n_issues = stop - first, int(len(member))
    _req(fields.shape[0] == 1 and labels.shape[0] == 1 and bool(np.all(member == 0)), "Expected single-member SODA/GODAS")
    f_t, s_t, m_t, o_t = (torch.from_numpy(a) for a in (fields, states, member, origin))
    offsets, preds = torch.tensor([-2, -1, 0], dtype=torch.long), np.empty((n_issues, N_LEADS), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for a in range(0, n_issues, EVAL_BATCH):
            b = min(a + EVAL_BATCH, n_issues)
            m_b, o_b = m_t[a:b], o_t[a:b]
            out = model(f_t[m_b[:, None], o_b[:, None] + offsets[None, :]], o_b, s_t[m_b[:, None], o_b[:, None] + offsets[None, :]])
            _req(tuple(out.shape) == (b - a, N_LEADS), f"Bad replay shape {tuple(out.shape)}")
            preds[a:b] = out.detach().cpu().numpy().astype(np.float32, copy=False)
    _req(bool(np.isfinite(preds).all()), "Non-finite replay predictions")
    ii, jj = np.nonzero(valid)
    yy, mm = row[ii, jj] - first, month[ii, jj]
    _req(bool(np.all((yy >= 0) & (yy < n_years))) and bool(np.all((mm >= 0) & (mm < N_SEASONS))), "Index coordinates out of bounds")
    filled = np.zeros((N_LEADS, N_SEASONS, n_years), dtype=np.int64)
    np.add.at(filled, (jj, mm, yy), 1)
    _req(bool(np.all(filled == 1)), f"Grid cells not filled once (min={filled.min()}, max={filled.max()})")
    grid, truth = np.empty((N_LEADS, N_SEASONS, n_years), dtype=np.float32), np.empty((N_LEADS, N_SEASONS, n_years), dtype=np.float32)
    grid[jj, mm, yy], truth[jj, mm, yy] = preds[ii, jj], labels[0, row[ii, jj], mm]
    exp_truth = np.ascontiguousarray(np.broadcast_to(labels[0, first:stop].T[None, :, :], grid.shape), dtype=np.float32)
    _req(bool(np.array_equal(truth, exp_truth)) and bool(np.isfinite(grid).all()), "Replay truth/finiteness failed")
    return exp_truth, np.ascontiguousarray(grid, dtype=np.float32)

def _verify_npz(npz_path: Path, exp_keys: Sequence[str], split: str, exp_truth: Any, replayed: Mapping[str, Any], atol: float) -> Tuple[Dict[str, float], Dict[str, Any]]:
    import numpy as np
    with np.load(str(npz_path), allow_pickle=False) as z:
        if split == "dev": _req(not any(k.startswith("post") for k in z.files), f"{npz_path}: forbidden post_* key in dev.npz")
        _req(set(z.files) == set(exp_keys), f"{npz_path}: key mismatch")
        arrays = {k: np.array(z[k], copy=True) for k in exp_keys}
    for k, arr in arrays.items(): _req(arr.dtype == np.float32 and arr.shape == exp_truth.shape and bool(np.isfinite(arr).all()), f"{npz_path}[{k!r}]: bad array")
    _req(bool(np.array_equal(arrays["truth"], exp_truth)), f"{npz_path}: truth mismatch vs raw NetCDF")
    errs = {k: float(np.max(np.abs(arrays[k].astype(np.float64) - rep.astype(np.float64)))) for k, rep in replayed.items()}
    for k, err in errs.items(): _req(math.isfinite(err) and err <= atol, f"{npz_path}[{k!r}]: max_abs_err={err:.3e} > atol={atol:.3e}")
    return errs, arrays

def compute_focal_stats(
    adapter_ens: Any, baselines: Mapping[Tuple[str, str], Any], truth: Any, *, draws: int = DEFAULT_DRAWS, boot_seed: int = DEFAULT_BOOT_SEED,
    adapter_by_seed: Optional[Mapping[int, Any]] = None, baselines_by_seed: Optional[Mapping[Tuple[str, str], Mapping[int, Any]]] = None,
) -> Dict[str, Any]:
    """Independent 13-23m focal 4-item RMSE deltas & 3-year circular block bootstrap (direct slicing)."""
    import numpy as np
    _req(_is_int(draws) and draws >= 1 and _is_int(boot_seed) and 0 <= boot_seed < 2 ** 32, "Bad bootstrap params")
    t = np.asarray(truth[FOCAL_SLICE], dtype=np.float64).reshape(-1, truth.shape[-1])
    n_cells, n_years = int(t.shape[0]), int(t.shape[1])
    _req(n_cells == 132 and n_years >= BOOT_BLOCK and bool(np.isfinite(t).all()), f"Bad focal truth ({n_cells}, {n_years})")
    def _sq(arr: Any, label: str) -> Any:
        a = np.asarray(arr[FOCAL_SLICE], dtype=np.float64).reshape(n_cells, n_years)
        _req(bool(np.isfinite(a).all()), f"Non-finite {label} in compute_focal_stats")
        return (a - t) ** 2
    sq_ad, sq_bs = _sq(adapter_ens, "adapter_ens"), {k: _sq(baselines[k], f"{k[0]}:{k[1]}") for k in FOCAL_BASELINES}
    rmse_ad, rmse_bs = float(np.sqrt(sq_ad.mean(axis=-1)).mean()), {k: float(np.sqrt(sq_bs[k].mean(axis=-1)).mean()) for k in FOCAL_BASELINES}
    point = np.array([rmse_ad - rmse_bs[k] for k in FOCAL_BASELINES], dtype=np.float64)
    rng, n_blk = np.random.RandomState([boot_seed, BOOT_BLOCK]), -(-n_years // BOOT_BLOCK)
    idx = ((rng.randint(0, n_years, size=(draws, n_blk))[:, :, None] + np.arange(BOOT_BLOCK)[None, None, :]) % n_years).reshape(draws, n_blk * BOOT_BLOCK)[:, :n_years]
    boot_d = np.empty((draws, len(FOCAL_BASELINES)), dtype=np.float64)
    for a in range(0, draws, BOOT_CHUNK):
        b = min(a + BOOT_CHUNK, draws)
        b_ad = np.sqrt(sq_ad[:, idx[a:b]].mean(axis=-1)).mean(axis=0)
        for j, k in enumerate(FOCAL_BASELINES): boot_d[a:b, j] = b_ad - np.sqrt(sq_bs[k][:, idx[a:b]].mean(axis=-1)).mean(axis=0)
    sim_hw, items = float(np.percentile(np.max(np.abs(boot_d - point[None, :]), axis=1), 95.0)), []
    for j, k in enumerate(FOCAL_BASELINES):
        lo, hi = (float(x) for x in np.percentile(boot_d[:, j], [2.5, 97.5]))
        d0 = float(point[j])
        row: Dict[str, Any] = {"a": "adapter", "a_stage": "post_final", "b": k[0], "b_stage": k[1], "delta": d0,
                               "ci_low": lo, "ci_high": hi, "sim_half_width": sim_hw, "sim_low": d0 - sim_hw, "sim_high": d0 + sim_hw}
        if adapter_by_seed is not None:
            b_seeds = baselines_by_seed.get(k) if baselines_by_seed is not None else None
            for s in SEEDS:
                rb_s = float(np.sqrt(_sq(b_seeds[s], f"{k[0]}:S{s}").mean(axis=-1)).mean()) if b_seeds is not None else rmse_bs[k]
                row[f"seed{s}_delta"] = float(np.sqrt(_sq(adapter_by_seed[s], f"adapter:S{s}").mean(axis=-1)).mean()) - rb_s
        items.append(row)
    return {"band": "13-23", "cells": n_cells, "n_years": n_years, "block_years": BOOT_BLOCK, "draws": draws, "boot_seed": boot_seed,
            "adapter_rmse": rmse_ad, "baseline_rmse": {f"{k[0]}:{k[1]}": rmse_bs[k] for k in FOCAL_BASELINES}, "sim_half_width": sim_hw, "comparisons": items}

def verify_scores_dir(scores_dir: Path, focal: Mapping[str, Any], draws: int, boot_seed: int) -> Dict[str, Any]:
    """Strictly cross-check anchored_score_v1 audit.json and primary.csv (no silent param overrides)."""
    sdir = Path(scores_dir)
    audit_path, csv_path = sdir / "audit.json", sdir / "primary.csv"
    _req(sdir.is_dir() and audit_path.is_file() and csv_path.is_file() and csv_path.stat().st_size > 0, f"Missing audit.json/primary.csv in {sdir}")
    sa = _load_json_strict(audit_path)
    bt = sa.get("bootstrap") if isinstance(sa, dict) else None
    cmeta = sa.get("csv_files", {}).get("primary.csv") if isinstance(sa, dict) and isinstance(sa.get("csv_files"), dict) else None
    _req(isinstance(sa, dict) and sa.get("script_version") == "anchored_score_v1" and isinstance(bt, dict)
         and _is_int(bt.get("block_years")) and bt["block_years"] == BOOT_BLOCK and _is_int(bt.get("draws")) and bt["draws"] == draws
         and _is_int(bt.get("seed")) and bt["seed"] == boot_seed and bt.get("simultaneous_dataset") == "godas_full"
         and bt.get("simultaneous_band") == "13-23" and _is_int(bt.get("simultaneous_family_size")) and bt["simultaneous_family_size"] == 4
         and isinstance(cmeta, dict) and cmeta.get("sha256") == _file_sha256(csv_path), f"{audit_path}: anchored_score_v1 metadata/sha256 mismatch")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _req(tuple(reader.fieldnames or ()) == PRIMARY_HEADER, f"primary.csv header mismatch")
        rows = list(reader)
    _req(len(rows) == 4 and all(None not in r and all(isinstance(v, str) for v in r.values()) for r in rows), f"primary.csv must have 4 complete rows")
    def _num(r: Mapping[str, Any], col: str, is_int: bool = False) -> Any:
        raw = r.get(col)
        _req(isinstance(raw, str) and raw != "" and raw.strip() == raw, f"primary.csv: blank {col!r}")
        if is_int: return int(raw)
        v = float(raw)
        _req(math.isfinite(v), f"primary.csv: non-finite {col!r}")
        return v
    max_dd, max_cd = 0.0, 0.0
    for item in focal["comparisons"]:
        b_alias = SCORE_BASE_ALIAS[(item["b"], item["b_stage"])]
        matched = [r for r in rows if (r["dataset"], r["band"], r["season"], r["metric"], r["a"], r["b"]) == ("godas_full", "13-23", "ALL", "rmse", "adapter_final", b_alias)]
        _req(len(matched) == 1, f"primary.csv: expected 1 row for {b_alias}")
        r = matched[0]
        _req((_num(r, "block_years", True), _num(r, "draws", True), _num(r, "n_years", True), _num(r, "cells", True), _num(r, "sim_family_size", True))
             == (BOOT_BLOCK, draws, int(focal["n_years"]), int(focal["cells"]), 4), f"primary.csv: metadata mismatch for {b_alias}")
        for col, tol in (("delta", DELTA_TOL), ("ci_low", CI_TOL), ("ci_high", CI_TOL), ("sim_half_width", CI_TOL), ("sim_low", CI_TOL), ("sim_high", CI_TOL)):
            d = abs(_num(r, col) - float(item[col]))
            _req(d <= tol, f"primary.csv: {col} diff {d:.3e} > {tol:.1e} for {b_alias}")
            if tol == DELTA_TOL: max_dd = max(max_dd, d)
            else: max_cd = max(max_cd, d)
        for s in SEEDS:
            scol, sv = f"seed{s}_delta", _num(r, f"seed{s}_delta")
            if scol in item:
                sd_diff = abs(sv - float(item[scol]))
                _req(sd_diff <= DELTA_TOL, f"primary.csv: {scol} diff {sd_diff:.3e} > {DELTA_TOL:.1e} for {b_alias}")
                max_dd = max(max_dd, sd_diff)
    return {"status": "PASS", "csv_file": "primary.csv", "boot_seed": boot_seed, "draws": draws, "max_delta_diff": max_dd, "max_ci_diff": max_cd}

def audit_anchored(
    runs_root: Path, horizon_root: Path, data_dir: Path, grid_path: Path, *, scores_dir: Optional[Path] = None,
    skip_scores: bool = False, atol: float = DEFAULT_ATOL, draws: int = DEFAULT_DRAWS, boot_seed: int = DEFAULT_BOOT_SEED,
    load_source_fn: Optional[Callable[..., Any]] = None, issue_index_fn: Optional[Callable[..., Any]] = None,
    build_model_fn: Optional[Callable[..., Any]] = None, horizon_model_cls: Optional[Any] = None, spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    import numpy as np
    _req(_is_num(atol) and float(atol) >= 0.0, f"Invalid atol={atol!r}")
    atol_f, cfg = float(atol), (FORMAL_SPEC if spec is None else spec)
    _configure_cpu_torch()
    if load_source_fn is None or issue_index_fn is None:
        _ensure_repo()
        from scripts.horizon_data import issue_index, load_source
        load_source_fn, issue_index_fn = load_source_fn or load_source, issue_index_fn or issue_index
    if horizon_model_cls is None:
        _ensure_repo()
        from models.horizon import HorizonNet as horizon_model_cls
    soda_f, soda_y, soda_s = load_source_fn(Path(data_dir), "SODA")
    godas_f, godas_y, godas_s = load_source_fn(Path(data_dir), "GODAS")
    (dv0, dv1), (gd0, gd1) = (int(x) for x in cfg["splits"]["soda_dev_val"]), (int(x) for x in cfg["splits"]["godas_eval"])
    dev_idx, godas_idx = issue_index_fn(int(soda_y.shape[0]), int(soda_y.shape[1]), dv0, dv1), issue_index_fn(int(godas_y.shape[0]), int(godas_y.shape[1]), gd0, gd1)
    dev_truth = np.ascontiguousarray(np.broadcast_to(soda_y[0, dv0:dv1].T[None, :, :], (N_LEADS, N_SEASONS, dv1 - dv0)), dtype=np.float32)
    godas_truth = np.ascontiguousarray(np.broadcast_to(godas_y[0, gd0:gd1].T[None, :, :], (N_LEADS, N_SEASONS, gd1 - gd0)), dtype=np.float32)
    xro, xro_pre_max_err = {}, 0.0
    for seed in SEEDS:
        src = check_xro_source(Path(horizon_root), seed)
        pre_sd, pre_model = _load_state_dict(src["pre_path"]), horizon_model_cls(True, True, True)
        pre_model.load_state_dict(pre_sd, strict=True)
        pre_model.eval()
        _req(_count_params(pre_model, False) == PRE_PARAMS, f"xro/S{seed}: pre.pt param count != {PRE_PARAMS}")
        _, rep_pre_g = _replay_on_index(pre_model, godas_f, godas_s, godas_y, godas_idx, gd0, gd1)
        g_errs, g_arr = _verify_npz(src["dir"] / "godas.npz", ("truth", "pre", "post"), "godas", godas_truth, {"pre": rep_pre_g}, atol_f)
        _, d_arr = _verify_npz(src["dir"] / "dev.npz", ("truth", "pre", "dev"), "dev", dev_truth, {}, atol_f)
        xro_pre_max_err = max(xro_pre_max_err, g_errs["pre"])
        xro[seed] = {"pre_sd": pre_sd, "pre_sha": src["pre_sha256"], "run_json_sha": src["run_json_sha256"],
                     "pre_model": pre_model, "godas_pre": g_arr["pre"], "godas_post": g_arr["post"], "dev_dev": d_arr["dev"]}
    task_reports, saved_dev, saved_godas, code_shas, overall_max_err = [], {}, {}, [], xro_pre_max_err
    for mode, seed in TASKS:
        rdir = Path(runs_root) / mode / f"S{seed}"
        info = check_anchored_manifest(rdir, mode, seed, xro[seed]["pre_sha"], xro[seed]["run_json_sha"], spec=cfg)
        code_shas.append(dict(info["sha256"]["code"]))
        ref_m, frozen_n, buf_n = verify_reference_model(mode, xro[seed]["pre_sd"], xro[seed]["pre_model"], seed, build_model_fn)
        ckpts = {fn[:-3]: load_and_verify_checkpoint(rdir / fn, mode, xro[seed]["pre_sd"], ref_m.state_dict(), frozen_n, buf_n, seed, build_model_fn) for fn in WEIGHT_FILES}
        dev_rep = {k: _replay_on_index(ckpts[k][0], soda_f, soda_s, soda_y, dev_idx, dv0, dv1)[1] for k in ("dev_early", "dev_final")}
        god_rep = {k: _replay_on_index(ckpts[k][0], godas_f, godas_s, godas_y, godas_idx, gd0, gd1)[1] for k in ("dev_early", "dev_final", "post_early", "post_final")}
        if mode == "full":
            for st in ("dev", "post"):
                mid_m = horizon_model_cls(True, True, True)
                mid_m.load_state_dict(independent_midpoint(xro[seed]["pre_sd"], ckpts[f"{st}_final"][1]), strict=True)
                mid_m.eval()
                if st == "dev": dev_rep["dev_mid"] = _replay_on_index(mid_m, soda_f, soda_s, soda_y, dev_idx, dv0, dv1)[1]
                god_rep[f"{st}_mid"] = _replay_on_index(mid_m, godas_f, godas_s, godas_y, godas_idx, gd0, gd1)[1]
        d_errs, d_arr = _verify_npz(rdir / "dev.npz", expected_npz_keys(mode, "dev"), "dev", dev_truth, dev_rep, atol_f)
        g_errs, g_arr = _verify_npz(rdir / "godas.npz", expected_npz_keys(mode, "godas"), "godas", godas_truth, god_rep, atol_f)
        overall_max_err = max(overall_max_err, max(d_errs.values()), max(g_errs.values()))
        if mode == "full": saved_dev[seed], saved_godas.setdefault("full", {})[seed] = d_arr["dev_final"], g_arr["post_final"]
        elif mode == "adapter": saved_godas.setdefault("adapter", {})[seed] = g_arr["post_final"]
        task_reports.append({"mode": mode, "seed": seed, "total_params": MODE_PARAMS[mode][0], "trainable_params": MODE_PARAMS[mode][1],
                             "dev_max_err": d_errs, "godas_max_err": g_errs, "frozen_invariance": True})
    _req(all(c == code_shas[0] for c in code_shas), "sha256.code differs across anchored tasks")
    full_vs_xro_dev, full_vs_xro_post = 0.0, 0.0
    for seed in SEEDS:
        dd = float(np.max(np.abs(saved_dev[seed].astype(np.float64) - xro[seed]["dev_dev"].astype(np.float64))))
        dp = float(np.max(np.abs(saved_godas["full"][seed].astype(np.float64) - xro[seed]["godas_post"].astype(np.float64))))
        _req(dd <= atol_f and dp <= atol_f, f"full/S{seed} vs xro mismatch (dev={dd:.3e}, post={dp:.3e})")
        full_vs_xro_dev, full_vs_xro_post = max(full_vs_xro_dev, dd), max(full_vs_xro_post, dp)
    gp = Path(grid_path)
    _req(gp.is_file() and gp.stat().st_size > 0, f"Missing/empty grid.npz: {gp}")
    with np.load(str(gp), allow_pickle=False) as gz:
        _req({"truth", "post", "ham"}.issubset(gz.files) and all(bool(np.issubdtype(gz[k].dtype, np.floating)) for k in ("truth", "post", "ham")), "Bad grid.npz keys/dtypes")
        g_truth, old_post, ham_ref = (np.asarray(gz[k][1:], dtype=np.float64) for k in ("truth", "post", "ham"))
    _req(g_truth.shape == godas_truth.shape and old_post.shape == godas_truth.shape and ham_ref.shape == godas_truth.shape
         and all(bool(np.isfinite(a).all()) for a in (g_truth, old_post, ham_ref)), "grid.npz shape/finiteness mismatch")
    grid_truth_diff = float(np.max(np.abs(g_truth - godas_truth.astype(np.float64))))
    _req(grid_truth_diff <= TRUTH_GRID_TOL, f"grid.npz truth mismatch: {grid_truth_diff:.3e}")
    ad_ens = np.mean([saved_godas["adapter"][s].astype(np.float64) for s in SEEDS], axis=0, dtype=np.float64)
    baselines = {("full", "post_final"): np.mean([saved_godas["full"][s].astype(np.float64) for s in SEEDS], axis=0, dtype=np.float64),
                 ("xro", "pre"): np.mean([xro[s]["godas_pre"].astype(np.float64) for s in SEEDS], axis=0, dtype=np.float64),
                 ("old", "post"): old_post, ("ham", "ref"): ham_ref}
    focal = compute_focal_stats(ad_ens, baselines, godas_truth, draws=draws, boot_seed=boot_seed, adapter_by_seed=saved_godas["adapter"],
                                baselines_by_seed={("full", "post_final"): saved_godas["full"], ("xro", "pre"): {s: xro[s]["godas_pre"] for s in SEEDS}})
    scores_check: Dict[str, Any] = {"status": "SKIPPED"}
    if not skip_scores:
        _req(scores_dir is not None, "scores_dir is required unless --skip-scores is set")
        scores_check = verify_scores_dir(Path(scores_dir), focal, draws, boot_seed)
    return {"schema_version": AUDIT_SCHEMA_VERSION, "status": "PASS", "atol": atol_f,
            "totals": {"xro_sources_verified": len(SEEDS), "tasks_verified": len(task_reports),
                       "checkpoints_verified": len(task_reports) * len(WEIGHT_FILES), "midpoints_verified": 2 * len(SEEDS)},
            "max_errors": {"xro_pre_godas": xro_pre_max_err, "overall_replay": overall_max_err, "grid_truth_diff": grid_truth_diff},
            "full_vs_xro": {"dev_final_max_diff": full_vs_xro_dev, "post_final_max_diff": full_vs_xro_post},
            "focal_13_23": focal, "scores_check": scores_check, "tasks": task_reports}

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent replay and statistical audit for anchored fine-tuning runs.")
    for flag, kw in (("--runs-root", {"type": Path, "default": Path("runs/anchored-v1")}), ("--horizon", {"type": Path, "default": Path("runs/horizon-v1")}),
                     ("--data", {"type": Path, "default": Path("data")}), ("--scores", {"type": Path, "default": Path("runs/anchored-scores-v1")}),
                     ("--out", {"type": Path, "default": Path("runs/anchored-audit-v1")}), ("--grid", {"type": Path, "default": Path("runs/lead-scores-v1/grid.npz")}),
                     ("--atol", {"type": float, "default": DEFAULT_ATOL}), ("--draws", {"type": int, "default": DEFAULT_DRAWS}),
                     ("--boot-seed", {"type": int, "default": DEFAULT_BOOT_SEED}), ("--skip-scores", {"action": "store_true", "default": False})):
        p.add_argument(flag, **kw)
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        out_path = ensure_safe_out_path(args.out)
        if out_path.exists() or out_path.is_symlink(): raise FileExistsError(f"Output already exists: {out_path}")
        report = audit_anchored(args.runs_root, args.horizon, args.data, args.grid, scores_dir=args.scores,
                                skip_scores=args.skip_scores, atol=args.atol, draws=args.draws, boot_seed=args.boot_seed)
        write_json_exclusive(out_path, report)
        print(f"PASS: verified {report['totals']['tasks_verified']} tasks (max_err={report['max_errors']['overall_replay']:.3e}, scores={report['scores_check']['status']}) -> {out_path}")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
