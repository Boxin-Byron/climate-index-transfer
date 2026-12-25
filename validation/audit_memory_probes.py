"""Independent verification and exploratory paired bootstrap for memory probes.

Audits monthly 3-month-mean (3mv) Nino3.4 ocean-memory probe shards, summary
CSVs, and GODAS grid alignment, then computes exploratory paired circular block
bootstrap intervals (pointwise and simultaneous max-absolute-deviation).
The target is a three-month Niño3.4 average. Evaluation periods and stages are
kept separate; GODAS `raw4` is shared identically across `pre` and `post`
stages and must NOT be treated as independent evidence. Stdlib + NumPy only.
"""

import argparse, csv, hashlib, io, json, math, os, re, shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

SCHEMA_VERSION, RIDGE_ALPHA, CONST_STD_TOL = "probe_memory_v1", 0.1, 1e-12
LEADS, MONTHS, SEEDS = tuple(range(2, 24)), tuple(range(1, 13)), (42, 43, 44)
SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
GODAS_YEARS, CODE_KEYS = tuple(range(1984, 2018)), frozenset(("factorial.py", "train_djf.py", "train_grid.py", "climate_indices.py"))
DECODE_REPS, DECODE_TARGETS = ("spatial32", "spatial96_ref", "temporal32"), ("T", "H", "dT", "dH")
FORECAST_FEATS, PERIODS = ("raw4", "temporal32", "temporal32_raw4", "temporal32_raw4_roll1"), (("soda_dev", 23), ("godas_eval", 34))
REGIMES: Tuple[Tuple[str, str, str, int], ...] = (("soda_dev_pre", "soda_dev", "pre", 23), ("godas_pre", "godas_eval", "pre", 34), ("godas_post", "godas_eval", "post", 34))
SUMMARY_BANDS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (("2-6", tuple(range(2, 7))), ("7-12", tuple(range(7, 13))), ("13-18", tuple(range(13, 19))),
                                                          ("19-23", tuple(range(19, 24))), ("13-23", tuple(range(13, 24))), ("2-23", tuple(range(2, 24))))
PAIR_BANDS, DISJOINT_N_CELLS = SUMMARY_BANDS[:5], (60.0, 72.0, 72.0, 60.0)
LEAD_TO_DISJOINT = tuple(0 if L <= 6 else (1 if L <= 12 else (2 if L <= 18 else 3)) for L in LEADS)
DEFAULT_DRAWS, DEFAULT_SEED, DEFAULT_BLOCK, DEFAULT_CHUNK, DEFAULT_METRIC_ATOL, DEFAULT_TRUTH_ATOL = 10000, 20261225, 3, 500, 1e-11, 1e-6
TIME_SCALE = "monthly_three_month_target"
SCOPE_NOTE = "exploratory_periods_separated_godas_raw4_shared_across_pre_post_not_independent"
EVIDENCE_SHARED_RAW4, EVIDENCE_EXPLORATORY = "raw4_shared_across_godas_pre_post_not_independent", "period_specific_exploratory"
_PART_RE, _HEX, _PATHLIKE = re.compile(r"^part_(\d{2})_of_(\d{2})\.json$"), frozenset("0123456789abcdef"), re.compile(r"[A-Za-z]:[\\/]|[\\/]")
_STAT = ["metric", "unit", "value_a", "value_b", "delta", "ci_low", "ci_high", "sim_family",
         "sim_family_size", "sim_half_width", "sim_low", "sim_high", "block_years", "draws", "exploratory", "time_scale"]
DECODE_PAIRS_HEADER = ["period", "stage", "lead_band", "n_leads", "n_cells", "n_eval_years", "target", "a", "b"] + _STAT
DECODE_H_HEADER = ["period", "stage", "target", "band_a", "band_b", "n_cells_a", "n_cells_b", "n_eval_years", "contrast"] + _STAT
FORECAST_PAIRS_HEADER = DECODE_PAIRS_HEADER + ["evidence_note"]
AUDIT_HEADER = ["n_shards", "n_cells_verified", "n_leads_verified", "n_bands_verified", "max_cell_r_err", "max_cell_rmse_err",
                "max_lead_r_err", "max_lead_rmse_err", "max_band_r_err", "max_band_rmse_err", "max_grid_truth_err",
                "max_godas_raw4_stage_err", "block_years", "draws", "seed", "exploratory", "time_scale", "scope_note"]


def _req(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _jd(v: Any) -> str: return json.dumps(v, sort_keys=True)
def _hex64(v: Any) -> bool: return isinstance(v, str) and len(v) == 64 and all(c in _HEX for c in v)
def _pos_int(s: str, label: str) -> int:
    _req(s.isascii() and s.isdigit() and str(int(s)) == s and int(s) >= 1, f"Invalid integer {s!r} for {label}")
    return int(s)
def _f64(a: np.ndarray, shape: Tuple[int, ...], label: str) -> np.ndarray:
    _req(a.dtype == np.float64 and a.shape == shape and bool(np.isfinite(a).all()), f"Invalid array {label}")
    return a
def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        _req(math.isnan(fv) or math.isfinite(fv), "Non-finite float in CSV output")
        return "" if math.isnan(fv) else repr(0.0 if fv == 0.0 else fv)
    return str(v)
def _loads_strict(path: Path) -> Dict[str, Any]:
    def _bad(tok: str) -> None: raise ValueError(f"Non-finite JSON constant {tok!r} in {path.name}")
    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)
    _req(isinstance(obj, dict), f"{path.name} must contain a JSON object")
    return obj
def _csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows([_fmt(v) for v in row] for row in rows)
    text = buf.getvalue()
    _req(_PATHLIKE.search(text) is None, "Path-like text detected in CSV output")
    return text


def load_and_verify_shards(root: Path) -> Tuple[int, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
    """Verify probe shards and SHA-256 digests; return 3-seed averaged predictions and truths."""
    root = Path(root)
    _req(root.is_dir(), "Probe root directory does not exist")
    json_paths = sorted(p for p in root.iterdir() if p.name.endswith(".json"))
    npz_paths = sorted(p for p in root.iterdir() if p.name.endswith(".npz"))
    _req(len(json_paths) >= 1, "No shard manifest JSON files found")
    cfg = {"schema_version": SCHEMA_VERSION, "months": list(MONTHS), "seeds": list(SEEDS), "ridge_alpha": RIDGE_ALPHA,
           "const_std_tol": CONST_STD_TOL, "decode_reps": list(DECODE_REPS), "decode_targets": list(DECODE_TARGETS),
           "forecast_feature_sets": list(FORECAST_FEATS), "regimes": [{"name": r, "period": p, "stage": s, "n_eval_years": n} for r, p, s, n in REGIMES]}
    hkeys = ("script_sha256", "horizon_data_sha256", "factorial_sha256", "run_code_sha256")
    parts_count, ref_h, seen = None, None, {}
    for jp in json_paths:
        m = _PART_RE.match(jp.name) if jp.is_file() else None
        if m is None:
            raise ValueError(f"Unexpected or malformed JSON entry: {jp.name}")
        p_idx, p_cnt, info = int(m.group(1)), int(m.group(2)), _loads_strict(jp)
        _req(_jd({k: info.get(k) for k in cfg}) == _jd(cfg), f"{jp.name}: config mismatch")
        _req(type(info.get("part")) is int and type(info.get("parts")) is int and info["part"] == p_idx
             and info["parts"] == p_cnt and 1 <= p_cnt <= len(LEADS) and 0 <= p_idx < p_cnt, f"{jp.name}: invalid part/parts")
        parts_count = p_cnt if parts_count is None else parts_count
        gl = info.get("leads")
        _req(p_cnt == parts_count and p_idx not in seen and isinstance(gl, list) and all(type(x) is int for x in gl)
             and gl == [L for L in LEADS if (L - 2) % p_cnt == p_idx], f"{jp.name}: parts or leads mismatch")
        npz_name, npz_path = f"part_{p_idx:02d}_of_{p_cnt:02d}.npz", root / f"part_{p_idx:02d}_of_{p_cnt:02d}.npz"
        _req(info.get("npz_file") == npz_name and npz_path.is_file() and _hex64(info.get("npz_sha256"))
             and hashlib.sha256(npz_path.read_bytes()).hexdigest() == info["npz_sha256"], f"{jp.name}: npz/sha256 mismatch")
        cur_h = {k: info.get(k) for k in hkeys}
        if ref_h is None:
            ref_h, rc = cur_h, cur_h["run_code_sha256"]
            _req(all(_hex64(cur_h[k]) for k in hkeys[:3]) and isinstance(rc, dict) and set(rc) == CODE_KEYS
                 and all(_hex64(v) for v in rc.values()), f"{jp.name}: invalid hashes")
        else:
            _req(_jd(cur_h) == _jd(ref_h), f"{jp.name}: inconsistent hashes across shards")
        seen[p_idx] = (info, npz_path)
    if parts_count is None or set(seen) != set(range(parts_count)):
        raise ValueError("Incomplete shard set")
    _req(all(p.is_file() for p in npz_paths)
         and {p.name for p in npz_paths} == {f"part_{i:02d}_of_{parts_count:02d}.npz" for i in range(parts_count)}, "Stray or missing NPZ file")
    req_keys = ({"leads", "months", "seeds"} | {f"truth_{p}_{k}" for p, _ in PERIODS for k in ("decode", "forecast")}
                | {f"pred_{r}_{k}" for r, _, _, _ in REGIMES for k in ("decode", "forecast")})
    ens_dec, ens_fc = {r: np.empty((22, 12, 3, 4, n), dtype=np.float64) for r, _, _, n in REGIMES}, {r: np.empty((22, 12, 4, n), dtype=np.float64) for r, _, _, n in REGIMES}
    truth_dec, truth_fc = {p: np.empty((22, 12, 4, n), dtype=np.float64) for p, n in PERIODS}, {p: np.empty((22, 12, n), dtype=np.float64) for p, n in PERIODS}
    covered, max_raw4_err = [], 0.0
    for p_idx in range(parts_count):
        info, npz_path = seen[p_idx]
        with np.load(str(npz_path), allow_pickle=False) as z:
            _req(hasattr(z, "files") and set(z.files) == req_keys, f"{npz_path.name}: unexpected or missing NPZ keys")
            for k, want in (("leads", info["leads"]), ("months", list(MONTHS)), ("seeds", list(SEEDS))):
                _req(np.issubdtype(z[k].dtype, np.integer) and z[k].ndim == 1 and z[k].tolist() == want, f"{npz_path.name}: {k} mismatch")
            s_leads = info["leads"]
            nl, li = len(s_leads), [L - 2 for L in s_leads]
            _req(not any(L in covered for L in s_leads), "Duplicate lead across shards")
            covered.extend(s_leads)
            for p, nev in PERIODS:
                truth_dec[p][li] = _f64(z[f"truth_{p}_decode"], (nl, 12, 4, nev), f"truth_{p}_decode")
                truth_fc[p][li] = _f64(z[f"truth_{p}_forecast"], (nl, 12, nev), f"truth_{p}_forecast")
            pf_raw: Dict[str, np.ndarray] = {}
            for rn, _, _, nev in REGIMES:
                ens_dec[rn][li] = np.mean(_f64(z[f"pred_{rn}_decode"], (nl, 12, 3, 3, 4, nev), f"pred_{rn}_decode"), axis=2, dtype=np.float64)
                pf_raw[rn] = _f64(z[f"pred_{rn}_forecast"], (nl, 12, 3, 4, nev), f"pred_{rn}_forecast")
                ens_fc[rn][li] = np.mean(pf_raw[rn], axis=2, dtype=np.float64)
            max_raw4_err = max(max_raw4_err, float(np.max(np.abs(pf_raw["godas_pre"][:, :, :, 0, :] - pf_raw["godas_post"][:, :, :, 0, :]))))
    _req(sorted(covered) == list(LEADS), "Shard leads do not cover 2..23 exactly")
    _req(all(bool((np.std(a, axis=-1, ddof=0) > CONST_STD_TOL).all()) for a in list(truth_dec.values()) + list(truth_fc.values())), "Zero-variance truth")
    _req(max_raw4_err <= CONST_STD_TOL, f"GODAS raw4 differs across pre/post stages: {max_raw4_err:.3e}")
    return parts_count, ens_dec, ens_fc, truth_dec, truth_fc, max_raw4_err

def load_and_verify_grid(grid_path: Path, truth_godas_fc: np.ndarray, truth_atol: float) -> Tuple[np.ndarray, float]:
    """Verify grid.npz schema and leads 2..23 truth alignment; return grid['post'][1:]."""
    grid_path = Path(grid_path)
    _req(grid_path.is_file(), "grid.npz does not exist")
    with np.load(str(grid_path), allow_pickle=False) as z:
        _req(hasattr(z, "files") and "truth" in z.files and "post" in z.files, "grid.npz missing truth or post")
        gt, gp = _f64(z["truth"], (23, 12, 34), "grid.npz truth"), _f64(z["post"], (23, 12, 34), "grid.npz post")
        if "years" in z.files:
            _req(np.issubdtype(z["years"].dtype, np.integer) and z["years"].shape == (34,) and z["years"].tolist() == list(GODAS_YEARS), "grid.npz years mismatch")
        for opt in ("pre", "scratch", "ham", "persistence"):
            if opt in z.files:
                _req(np.issubdtype(z[opt].dtype, np.floating) and z[opt].shape == (23, 12, 34) and bool(np.isfinite(z[opt]).all()), f"grid.npz {opt} invalid")
        gt_2_23, gp_2_23 = np.array(gt[1:], dtype=np.float64), np.array(gp[1:], dtype=np.float64)
    _req(bool((np.std(gt_2_23, axis=-1, ddof=0) > CONST_STD_TOL).all()), "Zero-variance truth in grid.npz")
    max_err = float(np.max(np.abs(gt_2_23 - truth_godas_fc)))
    _req(max_err <= truth_atol, f"grid.npz truth mismatch vs probe GODAS truth: {max_err:.3e}")
    return gp_2_23, max_err


def cell_metrics(pred: np.ndarray, truth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ddof=0 Pearson r (NaN if pred sd <= 1e-12; raises on zero-var truth) and RMSE."""
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    pd, td = p - np.mean(p, axis=-1, keepdims=True), t - np.mean(t, axis=-1, keepdims=True)
    sp, st = np.sqrt(np.mean(pd * pd, axis=-1)), np.sqrt(np.mean(td * td, axis=-1))
    _req(bool((st > CONST_STD_TOL).all()), "Zero-variance truth encountered")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sp > CONST_STD_TOL, np.mean(pd * td, axis=-1) / (sp * st), np.nan), np.sqrt(np.mean((p - t) ** 2, axis=-1))


def verify_summaries(summaries_dir: Path, ens_dec: Dict[str, np.ndarray], ens_fc: Dict[str, np.ndarray],
                     truth_dec: Dict[str, np.ndarray], truth_fc: Dict[str, np.ndarray], metric_atol: float) -> Dict[str, Any]:
    """Recompute all 12,672 cell, 1,056 lead, and 288 band summaries and verify CSVs."""
    summaries_dir = Path(summaries_dir)
    _req(summaries_dir.is_dir(), "Summaries directory does not exist")
    specs = ([("decode", rep, tgt, ri, ti) for ri, rep in enumerate(DECODE_REPS) for ti, tgt in enumerate(DECODE_TARGETS)]
             + [("forecast", feat, "nino34", fi, 0) for fi, feat in enumerate(FORECAST_FEATS)])
    c_exp, l_exp, b_exp = {}, {}, {}
    for rn, period, stage, nev in REGIMES:
        for task, feat, tgt, i0, i1 in specs:
            r_mat, m_mat = cell_metrics(ens_dec[rn][:, :, i0, i1] if task == "decode" else ens_fc[rn][:, :, i0],
                                        truth_dec[period][:, :, i1] if task == "decode" else truth_fc[period])
            for li, L in enumerate(LEADS):
                for mi, M in enumerate(MONTHS):
                    c_exp[(period, stage, task, feat, tgt, L, M)] = ((SEASONS[mi], nev), float(r_mat[li, mi]), float(m_mat[li, mi]))
                l_exp[(period, stage, task, feat, tgt, L)] = ((12, nev), float(np.mean(r_mat[li])), float(np.mean(m_mat[li])))
            for bname, bleads in SUMMARY_BANDS:
                sl = [L - 2 for L in bleads]
                b_exp[(period, stage, task, feat, tgt, bname)] = ((len(bleads), len(bleads) * 12, nev), float(np.mean(r_mat[sl, :])), float(np.mean(m_mat[sl, :])))
    base = ["period", "stage", "task", "feature_set", "target"]
    tables = (
        ("cell_summary.csv", base + ["lead", "month", "season", "n_eval_years", "r", "rmse"], c_exp,
         lambda r: (*r[:5], _pos_int(r[5], "lead"), _pos_int(r[6], "month")), lambda r: (r[7], _pos_int(r[8], "n_eval_years"))),
        ("lead_summary.csv", base + ["lead", "n_seasons", "n_eval_years", "r", "rmse"], l_exp,
         lambda r: (*r[:5], _pos_int(r[5], "lead")), lambda r: (_pos_int(r[6], "n_seasons"), _pos_int(r[7], "n_eval_years"))),
        ("band_summary.csv", base + ["lead_band", "n_leads", "n_cells", "n_eval_years", "r", "rmse"], b_exp,
         lambda r: tuple(r[:6]), lambda r: (_pos_int(r[6], "n_leads"), _pos_int(r[7], "n_cells"), _pos_int(r[8], "n_eval_years"))),
    )
    def _chk(raw: str, target: float, allow_blank: bool, fname: str) -> float:
        if math.isnan(target):
            _req(allow_blank and raw == "", f"{fname}: expected blank for NaN r")
            return 0.0
        _req(raw != "" and raw == raw.strip(), f"{fname}: invalid metric")
        val = float(raw)
        _req(math.isfinite(val) and abs(val - target) <= metric_atol, f"{fname}: metric mismatch")
        return abs(val - target)
    errs: List[float] = []
    for fname, hdr, exp_map, key_fn, meta_fn in tables:
        fp = summaries_dir / fname
        _req(fp.is_file(), f"Missing summary CSV: {fname}")
        with fp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        _req(rows[:1] == [hdr], f"{fname}: header mismatch")
        seen, max_r, max_m = set(), 0.0, 0.0
        for row in rows[1:]:
            key = key_fn(row) if len(row) == len(hdr) else None
            _req(key in exp_map and key not in seen, f"{fname}: bad row or duplicate key")
            seen.add(key)
            meta_exp, er, em = exp_map[key]
            _req(meta_fn(row) == meta_exp, f"{fname}: metadata mismatch")
            max_r, max_m = max(max_r, _chk(row[-2], er, True, fname)), max(max_m, _chk(row[-1], em, False, fname))
        _req(len(seen) == len(exp_map), f"{fname}: incomplete rows")
        errs.extend((max_r, max_m))
    return dict(zip(("n_cells_verified", "n_leads_verified", "n_bands_verified", "max_cell_r_err", "max_cell_rmse_err",
                     "max_lead_r_err", "max_lead_rmse_err", "max_band_r_err", "max_band_rmse_err"), [12672, 1056, 288] + errs))

def circular_block_indices(n: int, block_years: int, draws: int, seed: int) -> np.ndarray:
    """Circular block bootstrap year indices [draws, n] matching score_grid convention."""
    starts = np.random.RandomState([seed, block_years]).randint(0, n, size=(draws, -(-n // block_years)))
    return ((starts[:, :, None] + np.arange(block_years)[None, None, :]) % n).reshape(draws, -1)[:, :n].astype(np.intp)

def bootstrap_band_scores(preds: Dict[Any, np.ndarray], truth: np.ndarray, idx: np.ndarray, chunk: int
                          ) -> Tuple[Dict[str, Dict[Any, np.ndarray]], Dict[str, Dict[Any, np.ndarray]]]:
    """Compute cell-first-then-band-average point [5] and bootstrap [5, draws] for r and rmse."""
    names, draws = list(preds.keys()), idx.shape[0]
    pt: Dict[str, Dict[Any, np.ndarray]] = {"r": {}, "rmse": {}}
    for k in names:
        rm, mm = cell_metrics(preds[k], truth)
        pt["r"][k] = np.asarray([float(np.mean(rm[[L - 2 for L in bl], :])) for _, bl in PAIR_BANDS], dtype=np.float64)
        pt["rmse"][k] = np.asarray([float(np.mean(mm[[L - 2 for L in bl], :])) for _, bl in PAIR_BANDS], dtype=np.float64)
    sum_r, sum_m = {k: np.zeros((4, draws), dtype=np.float64) for k in names}, {k: np.zeros((4, draws), dtype=np.float64) for k in names}
    for li in range(len(LEADS)):
        b_idx, t_li = LEAD_TO_DISJOINT[li], truth[li]
        for a in range(0, draws, chunk):
            t = t_li[:, idx[a : a + chunk]]
            td = t - np.mean(t, axis=-1, keepdims=True)
            st = np.sqrt(np.mean(td * td, axis=-1))
            _req(bool((st > CONST_STD_TOL).all()), "Zero-variance truth in bootstrap resample")
            for k in names:
                p = preds[k][li][:, idx[a : a + chunk]]
                sum_m[k][b_idx, a : a + chunk] += np.sqrt(np.mean((p - t) ** 2, axis=-1)).sum(axis=0)
                pd = p - np.mean(p, axis=-1, keepdims=True)
                sp = np.sqrt(np.mean(pd * pd, axis=-1))
                with np.errstate(invalid="ignore", divide="ignore"):
                    sum_r[k][b_idx, a : a + chunk] += np.where(sp > CONST_STD_TOL, np.mean(pd * td, axis=-1) / (sp * st), np.nan).sum(axis=0)
    to_b = lambda acc: np.vstack([acc[bi] / DISJOINT_N_CELLS[bi] for bi in range(4)] + [(acc[2] + acc[3]) / 132.0])  # noqa: E731
    return pt, {"r": {k: to_b(sum_r[k]) for k in names}, "rmse": {k: to_b(sum_m[k]) for k in names}}

def _summarize_family(sim_family: str, metric: str,
                      items: Sequence[Tuple[List[Any], float, float, np.ndarray, List[Any]]]) -> List[List[Any]]:
    """Compute pointwise and max-abs-deviation simultaneous 95% CIs for one metric family."""
    deltas, boot_mat = np.asarray([va - vb for _, va, vb, _, _ in items], dtype=np.float64), np.column_stack([bd for _, _, _, bd, _ in items])
    if metric == "rmse":
        _req(all(math.isfinite(va) and math.isfinite(vb) for _, va, vb, _, _ in items)
             and bool(np.isfinite(deltas).all()) and bool(np.isfinite(boot_mat).all()), f"Non-finite RMSE in {sim_family}")
    else:
        _req(all(not math.isinf(va) and not math.isinf(vb) for _, va, vb, _, _ in items)
             and not bool(np.isinf(deltas).any()) and not bool(np.isinf(boot_mat).any()), f"Infinite r in {sim_family}")
    sim_ok = bool(np.isfinite(deltas).all() and np.isfinite(boot_mat).all())
    sim_hw = float(np.percentile(np.max(np.abs(boot_mat - deltas[None, :]), axis=1), 95.0)) if sim_ok else float("nan")
    rows: List[List[Any]] = []
    for i, (prefix, va, vb, bd, suffix) in enumerate(items):
        d = float(deltas[i])
        ci_lo, ci_hi = (float(x) for x in np.percentile(bd, [2.5, 97.5])) if (math.isfinite(d) and bool(np.isfinite(bd).all())) else (float("nan"), float("nan"))
        rows.append(prefix + [va, vb, d, ci_lo, ci_hi, sim_family, len(items), sim_hw,
                              d - sim_hw if sim_ok else float("nan"), d + sim_hw if sim_ok else float("nan")] + suffix)
    return rows

def build_paired_tables(ens_dec: Dict[str, np.ndarray], ens_fc: Dict[str, np.ndarray], truth_dec: Dict[str, np.ndarray],
                        truth_fc: Dict[str, np.ndarray], grid_post: np.ndarray, draws: int, seed: int, block_years: int,
                        chunk: int) -> Tuple[List[List[Any]], List[List[Any]], List[List[Any]]]:
    """Compute decode_pairs (A1), decode_h_lead_contrast (A2), and forecast_pairs (B)."""
    idx_sd, idx_gd = circular_block_indices(23, block_years, draws, seed), circular_block_indices(34, block_years, draws, seed)
    pt: Dict[str, Dict[Any, np.ndarray]] = {"r": {}, "rmse": {}}
    bt: Dict[str, Dict[Any, np.ndarray]] = {"r": {}, "rmse": {}}
    def _collect(preds: Dict[Any, np.ndarray], tr: np.ndarray, idx: np.ndarray) -> None:
        p, b = bootstrap_band_scores(preds, tr, idx, chunk)
        for m in ("r", "rmse"):
            pt[m].update(p[m])
            bt[m].update(b[m])
    for ti, tgt in enumerate(DECODE_TARGETS):
        _collect({("d", "soda_dev_pre", tgt, rep): ens_dec["soda_dev_pre"][:, :, ri, ti] for ri, rep in enumerate(DECODE_REPS)}, truth_dec["soda_dev"][:, :, ti], idx_sd)
        _collect({("d", rn, tgt, rep): ens_dec[rn][:, :, ri, ti] for rn in ("godas_pre", "godas_post") for ri, rep in enumerate(DECODE_REPS)}, truth_dec["godas_eval"][:, :, ti], idx_gd)
    _collect({("f", "soda_dev_pre", ft): ens_fc["soda_dev_pre"][:, :, fi] for fi, ft in enumerate(FORECAST_FEATS)}, truth_fc["soda_dev"], idx_sd)
    _collect({**{("f", rn, ft): ens_fc[rn][:, :, fi] for rn in ("godas_pre", "godas_post") for fi, ft in enumerate(FORECAST_FEATS)}, ("f", "godas_post", "grid_post"): grid_post}, truth_fc["godas_eval"], idx_gd)

    dec_rows, h_rows, fc_rows = [], [], []
    tail, m_units = [block_years, draws, "true", TIME_SCALE], (("r", "dimensionless"), ("rmse", "degC"))
    for rn, period, stage, nev in REGIMES:
        fc_c = (("temporal32_raw4", "temporal32"), ("temporal32_raw4", "temporal32_raw4_roll1"), ("raw4", "temporal32")) + ((("raw4", "grid_post"),) if rn == "godas_post" else ())
        for bi, (bname, bleads) in enumerate(PAIR_BANDS):
            nl, nc = len(bleads), len(bleads) * 12
            for metric, unit in m_units:
                pm, bm = pt[metric], bt[metric]
                dec_rows.extend(_summarize_family(f"decode_{period}_{stage}_{bname}_{metric}", metric, [
                    ([period, stage, bname, nl, nc, nev, tgt, a_k, b_k, metric, unit], float(pm[("d", rn, tgt, a_k)][bi]),
                     float(pm[("d", rn, tgt, b_k)][bi]), bm[("d", rn, tgt, a_k)][bi] - bm[("d", rn, tgt, b_k)][bi], tail)
                    for tgt in DECODE_TARGETS for a_k, b_k in (("temporal32", "spatial32"), ("temporal32", "spatial96_ref"))]))
                fc_rows.extend(_summarize_family(f"forecast_{period}_{stage}_{bname}_{metric}", metric, [
                    ([period, stage, bname, nl, nc, nev, "nino34", a_k, b_k, metric, unit], float(pm[("f", rn, a_k)][bi]),
                     float(pm[("f", rn, b_k)][bi]), bm[("f", rn, a_k)][bi] - bm[("f", rn, b_k)][bi],
                     tail + [EVIDENCE_SHARED_RAW4 if (period == "godas_eval" and "raw4" in (a_k, b_k)) else EVIDENCE_EXPLORATORY])
                    for a_k, b_k in fc_c]))
        for metric, unit in m_units:
            pm, bm = pt[metric], bt[metric]
            tp, sp, rp = pm[("d", rn, "H", "temporal32")], pm[("d", rn, "H", "spatial32")], pm[("d", rn, "H", "spatial96_ref")]
            tb, sb, rb = bm[("d", rn, "H", "temporal32")], bm[("d", rn, "H", "spatial32")], bm[("d", rn, "H", "spatial96_ref")]
            h_specs = (("temporal32_level", float(tp[0]), float(tp[3]), tb[0] - tb[3]),
                       ("temporal32_minus_spatial32_did", float(tp[0] - sp[0]), float(tp[3] - sp[3]), (tb[0] - sb[0]) - (tb[3] - sb[3])),
                       ("temporal32_minus_spatial96_ref_did", float(tp[0] - rp[0]), float(tp[3] - rp[3]), (tb[0] - rb[0]) - (tb[3] - rb[3])))
            h_rows.extend(_summarize_family(f"decode_h_lead_{period}_{stage}_{metric}", metric,
                [([period, stage, "H", "2-6", "19-23", 60, 60, nev, cn, metric, unit], va, vb, bd, tail) for cn, va, vb, bd in h_specs]))
    return dec_rows, h_rows, fc_rows

def run_audit(root: Path, summaries: Path, grid: Path, out: Path, draws: int = DEFAULT_DRAWS, seed: int = DEFAULT_SEED,
              block_years: int = DEFAULT_BLOCK, chunk: int = DEFAULT_CHUNK, metric_atol: float = DEFAULT_METRIC_ATOL,
              truth_atol: float = DEFAULT_TRUTH_ATOL) -> Path:
    """Verify probe shards/summaries/grid and atomically write paired audit CSVs to out."""
    _req(type(draws) is int and draws >= 1 and type(block_years) is int and 1 <= block_years <= 23
         and type(chunk) is int and chunk >= 1 and type(seed) is int and 0 <= seed < 2 ** 32
         and all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0
                 for v in (metric_atol, truth_atol)), "Invalid audit CLI/bootstrap parameters")
    out_path = Path(out)
    _req(bool(out_path.name), "Invalid output directory path")
    partial = out_path.with_name(out_path.name + ".partial")
    if out_path.exists() or out_path.is_symlink() or partial.exists() or partial.is_symlink():
        raise FileExistsError("Output directory or stale .partial already exists; refusing to overwrite")
    n_shards, ens_dec, ens_fc, truth_dec, truth_fc, max_raw4_err = load_and_verify_shards(Path(root))
    grid_post, max_grid_truth_err = load_and_verify_grid(Path(grid), truth_fc["godas_eval"], float(truth_atol))
    st = verify_summaries(Path(summaries), ens_dec, ens_fc, truth_dec, truth_fc, float(metric_atol))
    dec_rows, h_rows, fc_rows = build_paired_tables(ens_dec, ens_fc, truth_dec, truth_fc, grid_post, draws, seed, block_years, chunk)
    audit_row = [n_shards] + [st[k] for k in AUDIT_HEADER[1:10]] + [max_grid_truth_err, max_raw4_err, block_years, draws, seed, "true", TIME_SCALE, SCOPE_NOTE]
    files = {"decode_pairs.csv": _csv_text(DECODE_PAIRS_HEADER, dec_rows), "decode_h_lead_contrast.csv": _csv_text(DECODE_H_HEADER, h_rows),
             "forecast_pairs.csv": _csv_text(FORECAST_PAIRS_HEADER, fc_rows), "audit_summary.csv": _csv_text(AUDIT_HEADER, [audit_row])}
    partial.mkdir(parents=True, exist_ok=False)
    try:
        for fname, text in files.items():
            with (partial / fname).open("x", encoding="utf-8", newline="") as fh:
                fh.write(text)
        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError("Output directory appeared during audit")
        os.rename(str(partial), str(out_path))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return out_path

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent memory-probe audit and paired bootstrap.")
    for flag in ("--root", "--summaries", "--grid", "--out"):
        p.add_argument(flag, type=Path, required=True)
    for flag, typ, dflt in (("--draws", int, DEFAULT_DRAWS), ("--seed", int, DEFAULT_SEED), ("--block-years", int, DEFAULT_BLOCK),
                            ("--chunk", int, DEFAULT_CHUNK), ("--metric-atol", float, DEFAULT_METRIC_ATOL), ("--truth-atol", float, DEFAULT_TRUTH_ATOL)):
        p.add_argument(flag, type=typ, default=dflt)
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    run_audit(a.root, a.summaries, a.grid, a.out, a.draws, a.seed, a.block_years, a.chunk, a.metric_atol, a.truth_atol)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
