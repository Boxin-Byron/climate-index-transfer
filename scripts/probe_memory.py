"""Linear ocean-memory probes and readouts on frozen FNO+Transformer runs.

Tests whether current ocean memory (T, H, dT, dH) remains linearly decodable
from per-cell frozen FNO+Transformer spatial representations to the temporal
readout, and evaluates linear Nino3.4 forecast readouts across SODA-dev and
GODAS. Scope: linearly decodable / linearly retrievable cross-period
information only; never infers total or nonlinear information loss.
"""

import argparse, csv, json, math, platform, re, sys
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.factorial import SeasonalForecaster, count_parameters  # noqa: E402
from scripts import horizon_data, train_grid  # noqa: E402

SCHEMA_VERSION = "probe_memory_v1"
SCOPE_NOTE = (
    "Measures linearly decodable / linearly retrievable cross-period ocean "
    "memory information in frozen FNO+Transformer representations via ridge "
    "probes and linear readouts; does not infer total or nonlinear information loss."
)
LEADS, MONTHS, SEEDS = tuple(range(2, 24)), tuple(range(1, 13)), (42, 43, 44)
SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
GODAS_YEARS = tuple(range(1984, 2018))
PRED_HEADER = ["year", "truth", "pre", "post", "scratch"]
CODE_KEYS = frozenset(("factorial.py", "train_djf.py", "train_grid.py", "climate_indices.py"))
DECODE_REPS = ("spatial32", "spatial96_ref", "temporal32")
DECODE_TARGETS = ("T", "H", "dT", "dH")
FORECAST_FEATS = ("raw4", "temporal32", "temporal32_raw4", "temporal32_raw4_roll1")
REGIMES: Tuple[Tuple[str, str, str, int], ...] = (
    ("soda_dev_pre", "soda_dev", "pre", 23), ("godas_pre", "godas_eval", "pre", 34),
    ("godas_post", "godas_eval", "post", 34),
)
LEAD_BANDS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("2-6", tuple(range(2, 7))), ("7-12", tuple(range(7, 13))),
    ("13-18", tuple(range(13, 19))), ("19-23", tuple(range(19, 24))),
    ("13-23", tuple(range(13, 24))), ("2-23", tuple(range(2, 24))),
)
RIDGE_ALPHA, CONST_STD_TOL, TRUTH_ATOL, REPLAY_ATOL = 0.1, 1e-12, 1e-6, 1e-5
N_PARAMS, BATCH_SIZE, SODA_TRAIN_END, SODA_EVAL_START = 75155, 20, 74, 77
_PART_RE, _HEX = re.compile(r"^part_(\d{2})_of_(\d{2})\.json$"), frozenset("0123456789abcdef")


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)
def _jd(val: Any) -> str:
    return json.dumps(val, sort_keys=True)
def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()
def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in _HEX for c in val)
def _loads_strict(path: Path) -> Dict[str, Any]:
    def _bad(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant {tok!r} in {path.name}")
    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)
    _req(isinstance(obj, dict), f"{path.name} must contain a JSON object")
    return obj
def _expected_cfg() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION, "months": list(MONTHS), "seeds": list(SEEDS),
        "ridge_alpha": RIDGE_ALPHA, "const_std_tol": CONST_STD_TOL, "decode_reps": list(DECODE_REPS),
        "decode_targets": list(DECODE_TARGETS), "forecast_feature_sets": list(FORECAST_FEATS),
        "regimes": [{"name": r, "period": p, "stage": st, "n_eval_years": n} for r, p, st, n in REGIMES],
    }

def configure_cpu_runtime() -> None:
    """Configure deterministic single-threaded CPU PyTorch execution."""
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    torch.use_deterministic_algorithms(True)


def fit_predict_ridge(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float = RIDGE_ALPHA
) -> np.ndarray:
    """Exact ridge (MSE + alpha*||w||_2^2, unpenalized b0) standardized strictly on train."""
    x_tr, y_tr, x_te = np.asarray(x_train, dtype=np.float64), np.asarray(y_train, dtype=np.float64), np.asarray(x_test, dtype=np.float64)
    _req(x_tr.ndim == 2 and x_te.ndim == 2 and (y_tr.ndim == 1 or (y_tr.ndim == 2 and y_tr.shape[1] >= 1)), "Invalid ridge dimensions")
    n_tr, p = x_tr.shape
    _req(n_tr >= 2 and p >= 1 and x_te.shape[0] >= 1 and x_te.shape[1] == p, "Invalid ridge shapes")
    _req(y_tr.shape[0] == n_tr and not isinstance(alpha, bool) and isinstance(alpha, (int, float)) and math.isfinite(alpha) and alpha > 0.0, "Invalid ridge target/alpha")
    _req(bool(np.isfinite(x_tr).all() and np.isfinite(y_tr).all() and np.isfinite(x_te).all()), "Non-finite ridge input")
    mu, sd = np.mean(x_tr, axis=0, dtype=np.float64), np.std(x_tr, axis=0, ddof=0, dtype=np.float64)
    active = sd > CONST_STD_TOL
    x_tr_s, x_te_s = np.zeros((n_tr, p), dtype=np.float64), np.zeros((x_te.shape[0], p), dtype=np.float64)
    if np.any(active):
        x_tr_s[:, active] = (x_tr[:, active] - mu[active]) / sd[active]
        x_te_s[:, active] = (x_te[:, active] - mu[active]) / sd[active]
    b0 = np.mean(y_tr, axis=0, dtype=np.float64)
    w = np.linalg.solve((x_tr_s.T @ x_tr_s) / float(n_tr) + float(alpha) * np.eye(p, dtype=np.float64),
                        (x_tr_s.T @ (y_tr - b0)) / float(n_tr))
    pred = b0 + x_te_s @ w
    _req(bool(np.isfinite(w).all() and np.isfinite(pred).all()), "Non-finite ridge solution")
    return np.asarray(pred, dtype=np.float64)


def cell_dataset(
    fields: np.ndarray, labels: np.ndarray, states: np.ndarray,
    issue_tbl: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    first: int, stop: int, lead: int, month: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned (x_frames [n,3,2,24,72], y_label [n], raw4 [n,4]) for one (L, month)."""
    member, origin, row_tbl, month_tbl, valid = issue_tbl
    k, j = month - 1, lead - 2
    mask = valid[:, j] & (month_tbl[:, j] == k)
    origins, rows = origin[mask], row_tbl[mask, j]
    s0, s1 = train_grid.window_spec(lead, month)["input_slice"]
    _req(s1 - s0 == 3 and bool(np.all(member[mask] == 0)), "Invalid issue_index member or slice")
    _req(np.array_equal(rows, np.arange(first, stop, dtype=np.int64)), f"Row mismatch L={lead} M={month}")
    _req(np.array_equal(origins, 12 * rows + (s1 - 1)), f"Origin mismatch L={lead} M={month}")
    x = np.ascontiguousarray(fields[0, origins[:, None] + np.array([-2, -1, 0], dtype=np.int64)], dtype=np.float32)
    y = np.asarray(labels[0, rows, k], dtype=np.float64)  # archived 3mv Nino3.4 label, NOT precipitation
    st_last, st_first = states[0, origins, :2].astype(np.float64), states[0, origins - 2, :2].astype(np.float64)
    raw4 = np.column_stack((st_last[:, 0], st_last[:, 1], st_last[:, 0] - st_first[:, 0], st_last[:, 1] - st_first[:, 1]))
    _req(bool(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(raw4).all()), f"Non-finite data L={lead} M={month}")
    return x, y, raw4


def _read_predictions_csv(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    _req(rows[:1] == [PRED_HEADER] and len(rows) == len(GODAS_YEARS) + 1, "Bad predictions.csv shape")
    cols: Dict[str, List[float]] = {k: [] for k in PRED_HEADER[1:]}
    for i, row in enumerate(rows[1:]):
        _req(len(row) == 5 and row[0].isascii() and row[0].isdigit() and int(row[0]) == GODAS_YEARS[i],
             f"Bad predictions.csv year at row {i + 2}")
        for key, raw in zip(PRED_HEADER[1:], row[1:]):
            val = float(raw)
            _req(math.isfinite(val), f"Non-finite {key} in predictions.csv")
            cols[key].append(val)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def verify_run_dir(
    run_dir: Path, lead: int, month: int, seed: int, y_godas: np.ndarray,
    expected_code_sha: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, np.ndarray], float]:
    """Verify frozen checkpoint manifest, required files, and GODAS truth alignment."""
    _req(not (run_dir / "failed.json").exists(), f"failed.json present in {run_dir.name}")
    for fname in ("run.json", "predictions.csv", "pre.pt", "post.pt"):
        fp = run_dir / fname
        _req(fp.is_file() and fp.stat().st_size > 0, f"Missing or empty {fname} in {run_dir.name}")
    info, spec = _loads_strict(run_dir / "run.json"), train_grid.window_spec(lead, month)
    expected: Dict[str, Any] = {
        "schema_version": "grid_v1", "status": "completed", "smoke": False, "spatial": "fno",
        "temporal": "transformer", "months": 3, "lead": lead, "month": month, "seed": seed,
        "task_id": train_grid.encode_task(lead, month, seed), "input_slice": list(spec["input_slice"]),
        "target_months": spec["target_months"], "label_kind": "3mv", "cross_year": False,
        "n_train": {"CMIP5": 2961, "SODA": 100}, "n_eval": 34, "pre_epochs": 24, "ft_epochs": 10,
        "parameters": N_PARAMS, "weights_saved_before_eval": True,
    }
    for key, want in expected.items():
        _req(key in info and _jd(info[key]) == _jd(want), f"{run_dir.name}: run.json {key} mismatch")
    _req(info.get("synthetic", False) is False and info.get("error", None) is None, f"{run_dir.name}: synthetic/error invalid")
    w, csha = info.get("weights"), info.get("code_sha256")
    _req(isinstance(w, dict) and w.get("pre") == "pre.pt" and w.get("post") == "post.pt", f"{run_dir.name}: invalid weights")
    _req(isinstance(csha, dict) and set(csha) == CODE_KEYS and all(_is_hex64(v) for v in csha.values()),
         f"{run_dir.name}: invalid code_sha256")
    if expected_code_sha is not None:
        _req(_jd(csha) == _jd(expected_code_sha), f"{run_dir.name}: inconsistent code_sha256")
    preds = _read_predictions_csv(run_dir / "predictions.csv")
    truth_err = float(np.max(np.abs(preds["truth"] - y_godas)))
    _req(truth_err <= TRUTH_ATOL, f"{run_dir.name}: GODAS truth mismatch {truth_err:.3e}")
    return dict(csha), preds, truth_err


def _extract_model_features(model: SeasonalForecaster, x_np: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    n, bufs = int(x_t.shape[0]), ([], [], [], [])
    with torch.inference_mode():
        for a in range(0, n, BATCH_SIZE):
            xb = x_t[a : a + BATCH_SIZE]
            bs = int(xb.shape[0])
            sp = model.encoder(xb.reshape(bs * 3, 2, 24, 72)).reshape(bs, 3, 32)
            t32 = model.temporal_module(sp)
            for dst, ten in zip(bufs, (sp[:, -1, :], sp.reshape(bs, 96), t32, model.head(t32).squeeze(-1))):
                dst.append(ten.numpy().astype(np.float64))
    s32, s96, t32_arr, pred = (np.concatenate(b, axis=0) for b in bufs)
    feats = {"spatial32": s32, "spatial96_ref": s96, "temporal32": t32_arr}
    _req(s32.shape == (n, 32) and s96.shape == (n, 96) and t32_arr.shape == (n, 32) and pred.shape == (n,), "Bad feature shapes")
    _req(bool(all(np.isfinite(a).all() for a in (s32, s96, t32_arr, pred))), "Non-finite replay/features")
    return feats, pred


def extract_stage_features(
    pt_path: Path, x_soda: np.ndarray, x_godas: np.ndarray, csv_stage_pred: np.ndarray
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
    """Load frozen checkpoint, verify GODAS replay, and return SODA/GODAS features."""
    model = SeasonalForecaster("fno", "transformer", months=3)
    _req(count_parameters(model, real_equivalent=True) == N_PARAMS, "Unexpected parameter count")
    model.load_state_dict(torch.load(str(pt_path), map_location="cpu", weights_only=True), strict=True)
    model.eval()
    godas_feats, godas_pred = _extract_model_features(model, x_godas)
    replay_err = float(np.max(np.abs(godas_pred - csv_stage_pred)))
    _req(replay_err <= REPLAY_ATOL, f"{pt_path.name}: GODAS replay error {replay_err:.3e}")
    soda_feats, _ = _extract_model_features(model, x_soda)
    return soda_feats, godas_feats, replay_err


def _fit_regime_probes(
    f_tr: Dict[str, np.ndarray], f_ev: Dict[str, np.ndarray],
    r4_tr: np.ndarray, r4_ev: np.ndarray, y_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 3x4 decode probes and 4 forecast linear readouts for one (cell, seed, regime)."""
    dec = np.empty((len(DECODE_REPS), len(DECODE_TARGETS), r4_ev.shape[0]), dtype=np.float64)
    for r_i, rep in enumerate(DECODE_REPS):
        dec[r_i] = fit_predict_ridge(f_tr[rep], r4_tr, f_ev[rep]).T
    t_tr, t_ev = f_tr["temporal32"], f_ev["temporal32"]
    r4_roll = np.roll(r4_tr, shift=1, axis=0)  # training-fold-only circular shift control
    pairs = ((r4_tr, r4_ev), (t_tr, t_ev),
             (np.concatenate((t_tr, r4_tr), axis=1), np.concatenate((t_ev, r4_ev), axis=1)),
             (np.concatenate((t_tr, r4_roll), axis=1), np.concatenate((t_ev, r4_ev), axis=1)))
    fc = np.empty((len(FORECAST_FEATS), r4_ev.shape[0]), dtype=np.float64)
    for f_i, (x_tr, x_ev) in enumerate(pairs):
        fc[f_i] = fit_predict_ridge(x_tr, y_tr, x_ev)
    return dec, fc


def run_shard(
    data_dir: Path, runs_root: Path, out_dir: Path, part: int = 0, parts: int = 1
) -> Dict[str, Any]:
    """Run one shard of memory probes and write part_XX_of_YY.{npz,json} without overwrite."""
    _req(not isinstance(part, bool) and isinstance(part, int) and not isinstance(parts, bool) and isinstance(parts, int),
         "part and parts must be plain ints")
    _req(1 <= parts <= len(LEADS) and 0 <= part < parts, f"Invalid shard part={part}, parts={parts}")
    leads = [L for L in LEADS if (L - 2) % parts == part]
    out_path = Path(out_dir)
    _req(not out_path.exists() or out_path.is_dir(), "out_dir exists and is not a directory")
    npz_name, json_name = f"part_{part:02d}_of_{parts:02d}.npz", f"part_{part:02d}_of_{parts:02d}.json"
    npz_path, json_path = out_path / npz_name, out_path / json_name
    if npz_path.exists() or json_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing shard outputs: {npz_name}")

    configure_cpu_runtime()
    soda_f, soda_l, soda_s = horizon_data.load_source(Path(data_dir), "SODA")
    godas_f, godas_l, godas_s = horizon_data.load_source(Path(data_dir), "GODAS")
    _req(soda_f.shape == (1, 1224, 2, 24, 72) and soda_l.shape == (1, 100, 12) and soda_s.shape == (1, 1224, 10), "Bad SODA shapes")
    _req(godas_f.shape == (1, 456, 2, 24, 72) and godas_l.shape == (1, 36, 12) and godas_s.shape == (1, 456, 10), "Bad GODAS shapes")
    soda_idx, godas_idx = horizon_data.issue_index(1, 100, 0, 100), horizon_data.issue_index(1, 36, 2, 36)

    nl, nm, ns = len(leads), len(MONTHS), len(SEEDS)
    arrays: Dict[str, np.ndarray] = {
        "leads": np.asarray(leads, dtype=np.int64), "months": np.asarray(MONTHS, dtype=np.int64),
        "seeds": np.asarray(SEEDS, dtype=np.int64),
    }
    for pname, nev in (("soda_dev", 23), ("godas_eval", 34)):
        arrays[f"truth_{pname}_decode"] = np.empty((nl, nm, 4, nev), dtype=np.float64)
        arrays[f"truth_{pname}_forecast"] = np.empty((nl, nm, nev), dtype=np.float64)
    for rname, _, _, nev in REGIMES:
        arrays[f"pred_{rname}_decode"] = np.empty((nl, nm, ns, 3, 4, nev), dtype=np.float64)
        arrays[f"pred_{rname}_forecast"] = np.empty((nl, nm, ns, 4, nev), dtype=np.float64)

    code_sha, max_replay_err, max_truth_err = None, 0.0, 0.0
    for li, lead in enumerate(leads):
        for mi, month in enumerate(MONTHS):
            x_s, y_s, r4_s = cell_dataset(soda_f, soda_l, soda_s, soda_idx, 0, 100, lead, month)
            x_g, y_g, r4_g = cell_dataset(godas_f, godas_l, godas_s, godas_idx, 2, 36, lead, month)
            arrays["truth_soda_dev_decode"][li, mi], arrays["truth_soda_dev_forecast"][li, mi] = r4_s[SODA_EVAL_START:100].T, y_s[SODA_EVAL_START:100]
            arrays["truth_godas_eval_decode"][li, mi], arrays["truth_godas_eval_forecast"][li, mi] = r4_g.T, y_g
            for si, seed in enumerate(SEEDS):
                rd = Path(runs_root) / f"L{lead:02d}-M{month:02d}-S{seed}"
                code_sha, csv_preds, t_err = verify_run_dir(rd, lead, month, seed, y_g, code_sha)
                max_truth_err = max(max_truth_err, t_err)
                for stage in ("pre", "post"):
                    sf, gf, r_err = extract_stage_features(rd / f"{stage}.pt", x_s, x_g, csv_preds[stage])
                    max_replay_err = max(max_replay_err, r_err)
                    if stage == "pre":
                        d_sd, f_sd = _fit_regime_probes(
                            {k: v[:SODA_TRAIN_END] for k, v in sf.items()}, {k: v[SODA_EVAL_START:100] for k, v in sf.items()},
                            r4_s[:SODA_TRAIN_END], r4_s[SODA_EVAL_START:100], y_s[:SODA_TRAIN_END])
                        arrays["pred_soda_dev_pre_decode"][li, mi, si], arrays["pred_soda_dev_pre_forecast"][li, mi, si] = d_sd, f_sd
                    d_g, f_g = _fit_regime_probes(sf, gf, r4_s, r4_g, y_s)
                    arrays[f"pred_godas_{stage}_decode"][li, mi, si], arrays[f"pred_godas_{stage}_forecast"][li, mi, si] = d_g, f_g

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with npz_path.open("xb") as fh:
        np.savez_compressed(fh, **arrays)
    manifest: Dict[str, Any] = dict(_expected_cfg(), part=part, parts=parts, leads=leads, npz_file=npz_name,
        npz_sha256=_sha256_file(npz_path), script_sha256=_sha256_file(Path(__file__).resolve()),
        horizon_data_sha256=_sha256_file(_REPO_ROOT / "scripts" / "horizon_data.py"),
        factorial_sha256=_sha256_file(_REPO_ROOT / "models" / "factorial.py"), run_code_sha256=code_sha,
        versions={"python": platform.python_version(), "numpy": np.__version__,
                  "scipy": scipy.__version__, "torch": torch.__version__},
        max_godas_replay_err=max_replay_err, max_godas_truth_err=max_truth_err,
        n_runs_verified=nl * nm * ns, scope_note=SCOPE_NOTE)
    with json_path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return manifest


def score_cell(pred: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    """Per-season Pearson r (ddof=0; NaN if pred sd <= 1e-12; raises on zero-var truth) and RMSE."""
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    _req(p.ndim == 1 and p.shape == t.shape and p.size >= 2, "Invalid score_cell shapes")
    _req(bool(np.isfinite(p).all() and np.isfinite(t).all()), "Non-finite values in score_cell")
    rmse = math.sqrt(float(np.mean((p - t) ** 2)))
    pd, td = p - float(np.mean(p)), t - float(np.mean(t))
    sp, st = math.sqrt(float(np.mean(pd * pd))), math.sqrt(float(np.mean(td * td)))
    _req(st > CONST_STD_TOL, "Zero-variance truth encountered")
    return (float(np.mean(pd * td)) / (sp * st) if sp > CONST_STD_TOL else float("nan")), rmse


def summarize_probes(root_dir: Path, out_dir: Path) -> Dict[str, Path]:
    """Verify all probe shards in root_dir and write ONLY summary CSVs to out_dir."""
    root_dir, out_dir = Path(root_dir), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError("Summarize output directory already exists")
    _req(root_dir.is_dir(), "Probe root directory does not exist")
    json_paths = sorted(root_dir.glob("part_*_of_*.json"))
    _req(len(json_paths) >= 1, "No part_*_of_*.json manifests found")

    expected_cfg = _expected_cfg()
    hash_keys = ("script_sha256", "horizon_data_sha256", "factorial_sha256", "run_code_sha256")
    parts_count: Optional[int] = None
    ref_hashes: Optional[Dict[str, Any]] = None
    seen: Dict[int, Tuple[Dict[str, Any], Path]] = {}
    for jp in json_paths:
        m = _PART_RE.match(jp.name)
        _req(m is not None, f"Unexpected shard filename: {jp.name}")
        p_idx, p_cnt = int(m.group(1)), int(m.group(2))
        info = _loads_strict(jp)
        _req(_jd({k: info.get(k) for k in expected_cfg}) == _jd(expected_cfg), f"{jp.name}: config mismatch")
        _req(_jd(info.get("part")) == _jd(p_idx) and _jd(info.get("parts")) == _jd(p_cnt), f"{jp.name}: part/parts mismatch")
        _req(1 <= p_cnt <= len(LEADS) and 0 <= p_idx < p_cnt, f"{jp.name}: invalid part range")
        parts_count = p_cnt if parts_count is None else parts_count
        _req(p_cnt == parts_count and p_idx not in seen, f"{jp.name}: duplicate or mixed parts")
        _req(_jd(info.get("leads")) == _jd([L for L in LEADS if (L - 2) % p_cnt == p_idx]), f"{jp.name}: leads mismatch")
        npz_name = f"part_{p_idx:02d}_of_{p_cnt:02d}.npz"
        npz_path = root_dir / npz_name
        _req(info.get("npz_file") == npz_name and npz_path.is_file()
             and _is_hex64(info.get("npz_sha256")) and _sha256_file(npz_path) == info["npz_sha256"],
             f"{jp.name}: npz missing or sha256 mismatch")
        cur_hashes = {k: info.get(k) for k in hash_keys}
        if ref_hashes is None:
            ref_hashes = cur_hashes
            _req(all(_is_hex64(cur_hashes[k]) for k in hash_keys[:3])
                 and isinstance(cur_hashes["run_code_sha256"], dict) and set(cur_hashes["run_code_sha256"]) == CODE_KEYS
                 and all(_is_hex64(v) for v in cur_hashes["run_code_sha256"].values()), f"{jp.name}: invalid hashes")
        else:
            _req(_jd(cur_hashes) == _jd(ref_hashes), f"{jp.name}: inconsistent shard hashes")
        seen[p_idx] = (info, npz_path)

    assert parts_count is not None
    _req(set(seen) == set(range(parts_count)), "Incomplete shard set")
    _req({p.name for p in root_dir.glob("part_*_of_*.npz")} == {f"part_{i:02d}_of_{parts_count:02d}.npz" for i in range(parts_count)}, "Stray or orphan shard npz found")

    specs = ([("decode", rep, tgt, ri, ti) for ri, rep in enumerate(DECODE_REPS) for ti, tgt in enumerate(DECODE_TARGETS)]
             + [("forecast", feat, "nino34", fi, 0) for fi, feat in enumerate(FORECAST_FEATS)])
    scores: Dict[Tuple[str, str, str, str, str, int, int, int], Tuple[float, float]] = {}
    covered: List[int] = []
    for p_idx in range(parts_count):
        info, npz_path = seen[p_idx]
        with np.load(str(npz_path), allow_pickle=False) as z:
            _req(z["leads"].dtype == np.int64 and z["leads"].tolist() == info["leads"]
                 and z["months"].tolist() == list(MONTHS) and z["seeds"].tolist() == list(SEEDS), f"{npz_path.name}: axis mismatch")
            s_leads, nl = info["leads"], len(info["leads"])
            for lead in s_leads:
                _req(lead not in covered, f"Duplicate lead {lead}")
                covered.append(lead)
            for rname, period, stage, nev in REGIMES:
                pd_arr, pf_arr = z[f"pred_{rname}_decode"], z[f"pred_{rname}_forecast"]
                td_arr, tf_arr = z[f"truth_{period}_decode"], z[f"truth_{period}_forecast"]
                _req(pd_arr.shape == (nl, 12, 3, 3, 4, nev) and pf_arr.shape == (nl, 12, 3, 4, nev)
                     and td_arr.shape == (nl, 12, 4, nev) and tf_arr.shape == (nl, 12, nev)
                     and all(bool(np.isfinite(a).all()) for a in (pd_arr, pf_arr, td_arr, tf_arr)), "Bad NPZ data")
                ens_d, ens_f = np.mean(pd_arr, axis=2, dtype=np.float64), np.mean(pf_arr, axis=2, dtype=np.float64)
                for li, lead in enumerate(s_leads):
                    for mi, month in enumerate(MONTHS):
                        for task, feat, tgt, i0, i1 in specs:
                            scores[(period, stage, task, feat, tgt, nev, lead, month)] = score_cell(
                                ens_d[li, mi, i0, i1] if task == "decode" else ens_f[li, mi, i0],
                                td_arr[li, mi, i1] if task == "decode" else tf_arr[li, mi])
    _req(sorted(covered) == list(LEADS), "Lead coverage does not match 2..23")

    fmt = lambda v: "" if math.isnan(v) else repr(float(v))  # noqa: E731
    cell_rows, lead_rows, band_rows = [], [], []
    for _, period, stage, nev in REGIMES:
        for task, feat, tgt, _, _ in specs:
            for lead in LEADS:
                pts = [scores[(period, stage, task, feat, tgt, nev, lead, m)] for m in MONTHS]
                for month, (rv, rmsev) in zip(MONTHS, pts):
                    cell_rows.append([period, stage, task, feat, tgt, lead, month, SEASONS[month - 1], nev, fmt(rv), fmt(rmsev)])
                lead_rows.append([period, stage, task, feat, tgt, lead, 12, nev,
                                  fmt(float(np.mean([p[0] for p in pts]))), fmt(float(np.mean([p[1] for p in pts])))])
            for bname, bleads in LEAD_BANDS:
                pts = [scores[(period, stage, task, feat, tgt, nev, L, m)] for L in bleads for m in MONTHS]
                band_rows.append([period, stage, task, feat, tgt, bname, len(bleads), len(bleads) * 12, nev,
                                  fmt(float(np.mean([p[0] for p in pts]))), fmt(float(np.mean([p[1] for p in pts])))])

    out_dir.mkdir(parents=True, exist_ok=False)
    base = ["period", "stage", "task", "feature_set", "target"]
    tables = {
        "band_summary.csv": (base + ["lead_band", "n_leads", "n_cells", "n_eval_years", "r", "rmse"], band_rows),
        "lead_summary.csv": (base + ["lead", "n_seasons", "n_eval_years", "r", "rmse"], lead_rows),
        "cell_summary.csv": (base + ["lead", "month", "season", "n_eval_years", "r", "rmse"], cell_rows),
    }
    written: Dict[str, Path] = {}
    for fname, (header, rows) in tables.items():
        fp = out_dir / fname
        with fp.open("x", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        written[fname] = fp
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Linear ocean-memory probes on frozen FNO+Transformer runs.")
    p.add_argument("--summarize", action="store_true", help="Aggregate completed shards into summary CSVs.")
    for flag in ("--data", "--runs-root", "--root"):
        p.add_argument(flag, type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", type=int, default=None)
    p.add_argument("--parts", type=int, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.summarize:
        if any(v is not None for v in (args.data, args.runs_root, args.part, args.parts)) or args.root is None:
            parser.error("--summarize requires --root and forbids --data/--runs-root/--part/--parts")
        summarize_probes(args.root, args.out)
    else:
        if args.data is None or args.runs_root is None or args.root is not None:
            parser.error("Run mode requires --data and --runs-root and forbids --root")
        run_shard(args.data, args.runs_root, args.out, part=0 if args.part is None else args.part, parts=1 if args.parts is None else args.parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
