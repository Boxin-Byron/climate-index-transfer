"""Independent physics/counterfactual/analog/bootstrap verifier (no ocean.*).
Usage: python -B -m ocean.check_physics --root RUN [--n-boot 10000] [--seed 20261226]
Read-only over RUN; writes only RUN/review/physics.json (no paths/yearly records)."""
from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m ocean.check_physics --root RUN")
import argparse, csv, hashlib, json, math, os, re, sys, tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import numpy as np

N_YEARS, N_SEASONS, N_LEADS, LEAD_START, CUBE_SHAPE = 34, 12, 22, 2, (34, 12, 22)
BASE_NEURAL, SEEDS = ("A", "B", "C", "Hu"), (42, 43, 44, 45, 46)
ANALOG_SUBSETS = ("all", "warm", "cold")
PHYS_KEYS = ("truth", "base", "S0", "H", "heat_plus", "heat_minus",
             "tilt_plus", "tilt_minus", "indian", "atlantic")
ENS_KEYS, HAM_METRICS = PHYS_KEYS[1:2] + PHYS_KEYS[4:], ("partial_obs", "partial_pred")
DIAG_METRICS = ("partial_obs", "partial_pred", "heat_gain", "tilt_gain",
                "indian_dr", "indian_drmse", "atlantic_dr", "atlantic_drmse")
DIAG_BANDS = (("2-23", 0, 22), ("2-6", 0, 5), ("7-12", 5, 11),
              ("13-18", 11, 17), ("19-23", 17, 22), ("13-23", 11, 22))
ANALOG_BANDS = (("2-6", 2, 6), ("7-12", 7, 12), ("13-18", 13, 18),
                ("19-23", 19, 23), ("13-23", 13, 23), ("2-23", 2, 23))
BOX_SPEC = {"S0": ([-5.0, 5.0], [190.0, 240.0]), "H": ([-5.0, 5.0], [120.0, 280.0]),
            "indian": ([-20.0, 20.0], [40.0, 110.0]), "atlantic": ([-20.0, 20.0], [305.0, 345.0])}
SECTIONS = ("metadata", "physical_artifacts", "consistency", "diagnostics_cells",
            "diagnostics_bands", "primary_bootstrap_ci", "analogs_band_summary")
_CK_SPEC = (("donor_year_shift", 17), ("donor_calendar_phase_exact", True),
            ("donor_no_self_pairs", True), ("ssta_unchanged_in_heat_tilt", True),
            ("dry_unchanged_in_heat_tilt", True))
DEFAULT_N_BOOT, DEFAULT_SEED, DEFAULT_TOL, DEFAULT_BASE_TOL = 10000, 20261226, 1e-6, 1e-4
_HEX64, _UINT_RE = re.compile(r"^[0-9a-fA-F]{64}$"), re.compile(r"^[0-9]+$")
_is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)
_is_str = lambda v: isinstance(v, str)
_is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
_teq = lambda a, b: type(a) is type(b) and a == b
_ieq = lambda a, b: _is_int(a) and _is_int(b) and a == b
_heq = lambda d, k, e: (isinstance(d.get(k), str) and bool(_HEX64.fullmatch(d[k]))
                        and d[k].lower() == e)
_leq = lambda v, exp, fn: isinstance(v, list) and all(fn(x) for x in v) and v == list(exp)
_dmap = lambda d, ks: (isinstance(d, dict) and set(d) == set(ks)
                       and all(isinstance(d[k], dict) for k in ks))
_stag = lambda v, ok: v if v in ok else "invalid"


class _Tracker:
    def __init__(self, cap: int = 25) -> None:
        self._cap = cap
        self.sec: Dict[str, Dict[str, Any]] = {
            n: {"checked": 0, "passed": 0, "failed": 0, "max_abs_err": 0.0,
                "nonfinite_error": False, "failures": []} for n in SECTIONS}

    def chk(self, s: str, ok: bool, rsn: str, err: float = 0.0, **m: Any) -> None:
        d = self.sec[s]
        d["checked"] += 1
        d["passed" if ok else "failed"] += 1
        if not math.isfinite(err): d["nonfinite_error"] = True
        elif err > d["max_abs_err"]: d["max_abs_err"] = float(err)
        if not ok and len(d["failures"]) < self._cap:
            clean = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                     for k, v in m.items()}
            d["failures"].append({"reason": rsn, **clean})
    def ok(self, s: str, err: float = 0.0) -> None: self.chk(s, True, "", err)
    def fail(self, s: str, rsn: str, err: float = 0.0, **m: Any) -> None:
        self.chk(s, False, rsn, err, **m)
    def done(self) -> Tuple[bool, Dict[str, int], Optional[float], bool, Dict[str, Any]]:
        vs = list(self.sec.values())
        nf, bad = any(d["nonfinite_error"] for d in vs), sum(d["failed"] for d in vs)
        mx = None if nf else max((d["max_abs_err"] for d in vs), default=0.0)
        out = {n: {**d, "pass": d["failed"] == 0,
                   "max_abs_err": None if d["nonfinite_error"] else d["max_abs_err"]}
               for n, d in self.sec.items()}
        cnt = {"total": sum(d["checked"] for d in vs),
               "passed": sum(d["passed"] for d in vs), "failed": bad}
        return bad == 0, cnt, mx, nf, out

def _reg(p: Path) -> None:
    if p.is_symlink() or not p.is_file(): raise FileNotFoundError("missing_file")
def _dir_ents(p: Path) -> List[Path]:
    if p.is_symlink() or not p.is_dir(): raise FileNotFoundError("missing_file")
    return list(p.iterdir())
def _serr(e: BaseException) -> str:
    if isinstance(e, FileNotFoundError): return "missing_file"
    if isinstance(e, OSError): return "io_error"
    msg = "invalid_json" if isinstance(e, json.JSONDecodeError) else str(e)
    return type(e).__name__ if (not msg or any(c in msg for c in "/\\:")) else msg[:48]
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""): h.update(ch)
    return h.hexdigest().lower()
def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out: raise ValueError("duplicate_json_key")
        out[k] = v
    return out
def _bad_const(_t: str) -> Any: raise ValueError("non_finite_json")
def _read_json(p: Path) -> Dict[str, Any]:
    _reg(p)
    obj = json.loads(p.read_text("utf-8"), parse_constant=_bad_const, object_pairs_hook=_no_dup)
    if not isinstance(obj, dict): raise ValueError("json_root_not_object")
    return obj
def _try_json(p: Path, tr: _Tracker, pfx: str,
              sha: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try: return _read_json(p), (_sha256(p) if sha else None)
    except (OSError, ValueError) as exc:
        tr.fail("metadata", f"{pfx}_{_serr(exc)}")
        return None, None
def _load_csv(p: Path, hdr: Tuple[str, ...], tr: _Tracker,
              secs: Sequence[str]) -> Optional[List[Dict[str, str]]]:
    try:
        _reg(p)
        with p.open("r", encoding="utf-8", newline="") as fh: rows = list(csv.reader(fh))
        if not rows or tuple(rows[0]) != hdr: raise ValueError("header_mismatch")
        if any(len(r) != len(hdr) for r in rows[1:]): raise ValueError("csv_row_width_mismatch")
        return [dict(zip(hdr, r)) for r in rows[1:]]
    except (OSError, ValueError) as exc:
        for i, s in enumerate(secs): tr.fail(s, _serr(exc) if i == 0 else "table_unavailable")
        return None
def _pf(raw: str) -> Optional[float]:
    if raw == "": return None
    if raw != raw.strip() or not math.isfinite(float(raw)): raise ValueError("invalid_float")
    return float(raw)
def _pu(raw: str) -> int:
    if not _UINT_RE.fullmatch(raw): raise ValueError("invalid_uint")
    return int(raw)
def _check_opt_float(tr: _Tracker, sec: str, raw: str, exp: float, tol: float, **m: Any) -> None:
    try: got = _pf(raw)
    except ValueError as exc:
        tr.fail(sec, _serr(exc), **m)
        return
    if math.isinf(exp): tr.fail(sec, "non_finite_expected", err=float("inf"), **m)
    elif got is None and math.isnan(exp): tr.ok(sec)
    elif got is None or math.isnan(exp): tr.fail(sec, "finite_vs_empty_mismatch", **m)
    else:
        err = abs(got - exp)
        rsn = "diff_overflow" if not math.isfinite(err) else "value_exceeds_tol"
        tr.chk(sec, math.isfinite(err) and err <= tol, rsn, err=err, **m)
def _open_npz(p: Path) -> Any:
    _reg(p)
    obj = np.load(p, allow_pickle=False)
    if not hasattr(obj, "files"):
        if hasattr(obj, "close"): obj.close()
        raise ValueError("not_npz_archive")
    if len(obj.files) != len(set(obj.files)):
        obj.close()
        raise ValueError("duplicate_npz_entries")
    return obj
def _load_cube(npz: Any, k: str, shape: Tuple[int, ...]) -> np.ndarray:
    a = np.asarray(npz[k])
    if a.dtype == np.bool_ or a.dtype.kind not in "fiu" or a.shape != shape:
        raise ValueError("invalid_array")
    o = np.ascontiguousarray(a, dtype=np.float64)
    if not bool(np.all(np.isfinite(o))): raise ValueError("non_finite_array")
    return o


def _var_ok(v: np.ndarray) -> Tuple[bool, float, np.ndarray]:
    nf = float(v.shape[0])
    if nf < 2 or not bool(np.all(np.isfinite(v))): return False, float("nan"), v
    vc, mv = v - np.mean(v), float(np.dot(v, v))
    ss = float(np.dot(vc, vc))
    ok = (math.isfinite(ss) and math.isfinite(mv) and not bool(np.all(v == v[0]))
          and ss > max(1e-20 * nf, 1e-18 * mv))
    return ok, ss, vc
def _rval(xc: np.ndarray, yc: np.ndarray, sx: float, sy: float) -> float:
    r = float(np.dot(xc, yc)) / (math.sqrt(sx) * math.sqrt(sy))
    return float(max(-1.0, min(1.0, r))) if math.isfinite(r) else float("nan")
def _pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    (ox, sx, xc), (oy, sy, yc) = _var_ok(x), _var_ok(y)
    return _rval(xc, yc, sx, sy) if (ox and oy) else float("nan")
def _partial_corr_ols_1d(h: np.ndarray, y: np.ndarray, s0: np.ndarray) -> float:
    """Partial r(H, Y | S0, intercept) via explicit OLS lstsq residualization."""
    (oh, sh, _), (oy, sy, _) = _var_ok(h), _var_ok(y)
    if not (oh and oy) or not bool(np.all(np.isfinite(s0))): return float("nan")
    os_ok, ss_s, _ = _var_ok(s0)
    if not (math.isfinite(ss_s) and math.isfinite(float(np.dot(s0, s0)))): return float("nan")
    n, ones = int(h.shape[0]), np.ones(int(h.shape[0]), dtype=np.float64)
    des = np.column_stack((ones, s0)) if os_ok else ones[:, None]
    rh = h - des @ np.linalg.lstsq(des, h, rcond=None)[0]
    ry = y - des @ np.linalg.lstsq(des, y, rcond=None)[0]
    if not bool(np.all(np.isfinite(rh)) and np.all(np.isfinite(ry))): return float("nan")
    rhc, ryc = rh - np.mean(rh), ry - np.mean(ry)
    srh, sry = float(np.dot(rhc, rhc)), float(np.dot(ryc, ryc))
    if not (math.isfinite(srh) and math.isfinite(sry)) or srh <= 0.0 or sry <= 0.0:
        return float("nan")
    if os_ok and (srh <= max(1e-20 * n, 1e-12 * sh) or sry <= max(1e-20 * n, 1e-12 * sy)):
        return float("nan")
    return _rval(rhc, ryc, srh, sry)

def _compute_cells(truth: np.ndarray, s0: np.ndarray, h: np.ndarray,
                   ens: Mapping[str, Mapping[str, np.ndarray]],
                   models: Sequence[str]) -> Dict[str, Any]:
    g2 = lambda fn, a, b: np.array([[fn(a[:, k, l], b[:, k, l]) for l in range(N_LEADS)]
                                    for k in range(N_SEASONS)])
    g3 = lambda a: np.array([[_partial_corr_ols_1d(h[:, k, l], a[:, k, l], s0[:, k, l])
                              for l in range(N_LEADS)] for k in range(N_SEASONS)])
    rmse = lambda a, b: np.sqrt(np.maximum(np.mean((a - b) ** 2, 0), 0.0))
    po, out = g3(truth), {}
    for m in models:
        e = ens[m]
        md: Dict[str, np.ndarray] = {"partial_obs": po, "partial_pred": g3(e["base"])}
        if m != "Ham":
            for g, kp, km in (("heat_gain", "heat_plus", "heat_minus"),
                              ("tilt_gain", "tilt_plus", "tilt_minus")):
                md[g] = np.mean((e[kp] - e[km]) / 0.4, 0)
            rb, rmb = g2(_pearson_1d, e["base"], truth), rmse(e["base"], truth)
            for t in ("indian", "atlantic"):
                md[f"{t}_dr"] = g2(_pearson_1d, e[t], truth) - rb
                md[f"{t}_drmse"] = rmse(e[t], truth) - rmb
        out[m] = md
    return out

def _batch_corr(xs: np.ndarray, ys: np.ndarray, ctrl: Optional[np.ndarray] = None) -> np.ndarray:
    ny, ctr = float(xs.shape[1]), lambda a: a - np.mean(a, axis=1, keepdims=True)
    vbad = lambda a, s, m: (np.all(a == a[:, :1], 1) | (~np.isfinite(m + s))
                            | (s <= np.maximum(1e-20 * ny, 1e-18 * m)))
    unit = lambda v, n, m: np.where(m[:, None], 0.0,
                                    v / np.sqrt(np.where(m, 1.0, n))[:, None])
    xc, yc = ctr(xs), ctr(ys)
    sx, sy = np.sum(xc * xc, 1), np.sum(yc * yc, 1)
    bad = vbad(xs, sx, np.sum(xs * xs, 1)) | vbad(ys, sy, np.sum(ys * ys, 1))
    if ctrl is not None:
        sc = ctr(ctrl)
        ss, ms = np.sum(sc * sc, 1), np.sum(ctrl * ctrl, 1)
        scc = vbad(ctrl, ss, ms)
        q1 = np.where(scc[:, None], 0.0, ctr(unit(sc, ss, scc)))
        qn = np.sum(q1 * q1, 1)
        scc = scc | (qn <= 0.0) | (~np.isfinite(qn))
        q1 = unit(q1, qn, scc)
        xc = ctr(xc - np.sum(xc * q1, 1, keepdims=True) * q1)
        yc = ctr(yc - np.sum(yc * q1, 1, keepdims=True) * q1)
        rx, ry = np.sum(xc * xc, 1), np.sum(yc * yc, 1)
        rbad = lambda r, s: (~np.isfinite(r)) | ((~scc) & (r <= np.maximum(1e-20 * ny, 1e-12 * s)))
        bad, sx, sy = bad | (~np.isfinite(ms + ss)) | rbad(rx, sx) | rbad(ry, sy), rx, ry
    bad = bad | (sx <= 0.0) | (sy <= 0.0)
    den = np.sqrt(np.where(bad, 1.0, sx)) * np.sqrt(np.where(bad, 1.0, sy))
    r = np.clip(np.sum(xc * yc, 1) / den, -1.0, 1.0)
    return np.where(bad | (~np.isfinite(den)), np.nan, r)

def _boot_primary(truth: np.ndarray, s0: np.ndarray, h: np.ndarray,
                  ep: Mapping[str, np.ndarray], n_boot: int, seed: int) -> Dict[str, Any]:
    rs = lambda a: a.reshape(N_YEARS, N_SEASONS * N_LEADS)
    bm = lambda v: np.stack([np.mean(v.reshape(v.shape[0], N_SEASONS, N_LEADS)[:, :, lo:hi],
                                     (1, 2)) for _, lo, hi in DIAG_BANDS], axis=1)
    t2, s2, h2 = rs(truth), rs(s0), rs(h)
    b2, i2, a2 = rs(ep["base"]), rs(ep["indian"]), rs(ep["atlantic"])
    hp = rs((ep["heat_plus"] - ep["heat_minus"]) / 0.4)
    tp = rs((ep["tilt_plus"] - ep["tilt_minus"]) / 0.4)
    nb = (N_YEARS + 2) // 3
    st_a = np.random.default_rng(seed).integers(0, N_YEARS, size=(n_boot, nb))
    blk = (st_a[:, :, None] + np.arange(3)[None, None, :]) % N_YEARS
    idx = np.ascontiguousarray(blk.reshape(n_boot, nb * 3)[:, :N_YEARS])
    drw = {m: np.empty((n_boot, len(DIAG_BANDS))) for m in DIAG_METRICS}
    for st in range(0, n_boot, 200):
        sp = min(st + 200, n_boot)
        ix = idx[st:sp]
        ts, ss, hs, bs = t2[ix], s2[ix], h2[ix], b2[ix]
        drw["partial_obs"][st:sp] = bm(_batch_corr(hs, ts, ss))
        drw["partial_pred"][st:sp] = bm(_batch_corr(hs, bs, ss))
        drw["heat_gain"][st:sp] = bm(hp[ix].mean(1))
        drw["tilt_gain"][st:sp] = bm(tp[ix].mean(1))
        rb, rmb = _batch_corr(bs, ts), np.sqrt(np.mean((bs - ts) ** 2, 1))
        for tag, arr in (("indian", i2[ix]), ("atlantic", a2[ix])):
            drw[f"{tag}_dr"][st:sp] = bm(_batch_corr(arr, ts) - rb)
            drw[f"{tag}_drmse"][st:sp] = bm(np.sqrt(np.mean((arr - ts) ** 2, 1)) - rmb)
    out: Dict[str, Any] = {}
    for bi, (bn, _, _) in enumerate(DIAG_BANDS):
        out[bn] = {}
        for m in DIAG_METRICS:
            col, fin = drw[m][:, bi], np.isfinite(drw[m][:, bi])
            lo, hi = np.percentile(col[fin], [2.5, 97.5]) if bool(np.any(fin)) else (np.nan, np.nan)
            out[bn][m] = (float(lo), float(hi), int(np.sum(~fin)))
    return out


def _hdr_ok(o: Mapping[str, Any], p: str, sr: bool, nl: Sequence[str]) -> bool:
    return (o.get("primary") == p and o.get("static_required") is sr
            and _leq(o.get("models"), nl, _is_str) and _leq(o.get("seeds"), SEEDS, _is_int))
def _chosen_ok(se: Mapping[str, Any], oe: Mapping[str, Any], tol: float) -> bool:
    for k in ("epoch", "step"):
        if (k in se or k in oe) and not _ieq(se.get(k), oe.get(k)): return False
    if "rmse" in oe:
        if not _is_num(oe["rmse"]): return False
        if "rmse" in se:
            d = abs(float(oe["rmse"]) - float(se["rmse"])) if _is_num(se["rmse"]) else math.inf
            if not math.isfinite(d) or d > tol: return False
    return True
def _check_metadata(root: Path, tol: float, tr: _Tracker) -> Optional[Dict[str, Any]]:
    sel, sel_sha = _try_json(root / "selection.json", tr, "sel", True)
    if sel is None or sel_sha is None: return None
    tr.ok("metadata")
    prim, sreq = sel.get("primary"), sel.get("static_required")
    if not isinstance(prim, str) or prim not in ("A", "B", "C") or not isinstance(sreq, bool):
        tr.fail("metadata", "invalid_selection_fields")
        return None
    neural, skeys = BASE_NEURAL + (("S",) if sreq else ()), {str(s) for s in SEEDS}
    tr.ok("metadata")
    for k, exp, fn in (("models", neural, _is_str), ("seeds", SEEDS, _is_int)):
        if k in sel: tr.chk("metadata", _leq(sel[k], exp, fn), f"sel_{k}_mismatch")
    c_ok = _dmap(sel.get("chosen"), neural)
    tr.chk("metadata", c_ok, "sel_chosen_mismatch")
    chosen: Dict[str, Any] = sel["chosen"] if c_ok else {}
    frz, frz_sha = _try_json(root / "freeze.json", tr, "frz", True)
    if frz is not None:
        sb, rft = frz.get("selection"), frz.get("refit")
        ok_f = (_ieq(frz.get("version"), 1) and _hdr_ok(frz, prim, sreq, neural)
                and isinstance(sb, dict) and sb.get("path") == "selection.json"
                and _heq(sb, "sha256", sel_sha)
                and _dmap(rft, neural) and all(_dmap(rft[m], skeys) for m in neural))
        if ok_f and "chosen" in frz:
            ok_f = _dmap(frz["chosen"], neural) and (
                not c_ok or all(_chosen_ok(chosen[m], frz["chosen"][m], tol) for m in neural))
        if ok_f and c_ok:
            ok_f = all(_ieq(rft[m][sk][k], chosen[m][k]) for m in neural for sk in skeys
                       for k in ("epoch", "step") if k in rft[m][sk] and k in chosen[m])
        tr.chk("metadata", ok_f, "freeze_mismatch")
    pred_p, sum_p = root / "eval/predictions.npz", root / "eval/summary.json"
    try:
        pred_sha = _sha256(pred_p)
        with _open_npz(pred_p) as npz:
            keys, req = set(npz.files), {"truth", "Ham"} | set(neural)
            if not req <= keys <= req | {"seeds"}:
                tr.fail("metadata", "predictions_keys_mismatch")
                return None
            if "seeds" in keys:
                sa = np.asarray(npz["seeds"])
                ok_sd = sa.ndim == 1 and sa.dtype != np.bool_ and sa.dtype.kind in "iu"
                if not ok_sd or sa.tolist() != list(SEEDS):
                    tr.fail("metadata", "predictions_seeds_mismatch")
            truth, ham = _load_cube(npz, "truth", CUBE_SHAPE), _load_cube(npz, "Ham", CUBE_SHAPE)
            epreds = {m: _load_cube(npz, m, (len(SEEDS),) + CUBE_SHAPE) for m in neural}
        tr.ok("metadata")
    except (OSError, ValueError, KeyError) as exc:
        tr.fail("metadata", f"pred_{_serr(exc)}")
        return None
    if sum_p.exists() or sum_p.is_symlink():
        es, _ = _try_json(sum_p, tr, "esum")
        if es is not None:
            hc = ("ham_check" not in es or (isinstance(es["ham_check"], dict)
                                            and es["ham_check"].get("passed") is True))
            ok_s = (_heq(es, "predictions_sha256", pred_sha)
                    and (frz_sha is None or _heq(es, "freeze_sha256", frz_sha))
                    and es.get("predictions_path") == "eval/predictions.npz"
                    and es.get("freeze_path") == "freeze.json"
                    and _hdr_ok(es, prim, sreq, neural) and hc)
            tr.chk("metadata", ok_s, "eval_summary_mismatch")
    return {"primary": prim, "static_required": sreq, "neural": neural, "chosen": chosen,
            "truth": truth, "ham": ham, "eval_preds": epreds,
            "digests": {"selection_json": sel_sha, "freeze_json": frz_sha,
                        "eval_predictions_npz": pred_sha}}

def _check_sidecar(meta: Mapping[str, Any], m: str, seed: int, nsha: str,
                   digests: Mapping[str, Optional[str]],
                   ce: Optional[Mapping[str, Any]], tr: _Tracker) -> None:
    cf = lambda ok, r: tr.chk("physical_artifacts", ok, r, model=m, seed=seed)

    def _sub(p: Mapping[str, Any], nm: str) -> Optional[Mapping[str, Any]]:
        if nm not in p: return None
        if isinstance(p[nm], dict): return p[nm]
        cf(False, f"{nm}_not_object")
        return None

    cf(_heq(meta, "sha256", nsha), "sha256_mismatch")
    for k, exp in (("model", m), ("seed", seed)):
        if k in meta: cf(_teq(meta[k], exp), f"meta_{k}_mismatch")
    for k in ("epoch", "step"):
        if ce is not None and k in meta and k in ce: cf(_ieq(meta[k], ce[k]), f"meta_{k}_mismatch")
    if "shape" in meta: cf(_leq(meta["shape"], CUBE_SHAPE, _is_int), "meta_shape_mismatch")
    if "keys" in meta:
        mk = meta["keys"]
        ok_k = isinstance(mk, list) and all(_is_str(x) for x in mk) and set(PHYS_KEYS) <= set(mk)
        cf(ok_k, "meta_keys_mismatch")
    dm, ck, pt, ms = (_sub(meta, n) for n in ("digests", "checks", "perturbations", "masks"))
    for dk, dv in ({"physical_npz": nsha, **digests}.items() if dm is not None else ()):
        if dk in dm and dv is not None: cf(_heq(dm, dk, dv), f"digest_{dk}_mismatch")
    for k, exp in (_CK_SPEC if ck is not None else ()):
        if k in ck: cf(_teq(ck[k], exp), f"check_{k}_mismatch")
    for pk, ef in (("delta", 0.2), ("tilt_split_lon", 200.0)) if pt is not None else ():
        if pk in pt:
            ok_p = _is_num(pt[pk]) and math.isclose(float(pt[pk]), ef, abs_tol=1e-12)
            cf(ok_p, f"{pk}_mismatch")
    t_bks = ("west_all_positive", "east_all_negative")
    for pn, bks in (("heat", ()), ("tilt", t_bks)) if pt is not None else ():
        sub = _sub(pt, pn)
        for zk in ("outside_nonzero_count", "dry_nonzero_count") if sub is not None else ():
            if zk in sub: cf(_ieq(sub[zk], 0), f"{pn}_{zk}_nonzero")
        for bk in bks if sub is not None else ():
            if bk in sub: cf(sub[bk] is True, f"{pn}_{bk}_false")
    for bn, (elat, elon) in BOX_SPEC.items() if ms is not None else ():
        bx = _sub(ms, bn)
        if bx is not None and "lat_range" in bx and "lon_range" in bx:
            lr, ln = bx["lat_range"], bx["lon_range"]
            ok_b = (isinstance(lr, list) and isinstance(ln, list) and len(lr) == len(ln) == 2
                    and all(_is_num(v) for v in lr + ln)
                    and [float(v) for v in lr] == elat and [float(v) for v in ln] == elon)
            cf(ok_b, f"box_{bn}_mismatch")

def _load_physical(root: Path, md: Mapping[str, Any], btol: float,
                   tr: _Tracker) -> Tuple[Any, Any, Dict[str, Any]]:
    pdir, neural, chosen = root / "physical", md["neural"], md.get("chosen", {})
    try: top = _dir_ents(pdir)
    except OSError as exc:
        tr.fail("physical_artifacts", _serr(exc))
        return None, None, {}
    ok_tree = ({p.name for p in top if p.is_dir() or p.is_symlink()} == set(neural)
               and not any(not p.is_dir() and not p.is_symlink() for p in top))
    tr.chk("physical_artifacts", ok_tree, "physical_tree_mismatch")
    exp_f = {f"{s}.{e}" for s in SEEDS for e in ("npz", "json")}
    refs: Dict[str, Optional[np.ndarray]] = {"S0": None, "H": None}
    ens: Dict[str, Any] = {"Ham": {"base": md["ham"]}}
    for m in neural:
        try: ents = _dir_ents(pdir / m)
        except OSError as exc:
            tr.fail("physical_artifacts", _serr(exc), model=m)
            continue
        ok_f = {p.name for p in ents} == exp_f and all(
            p.is_file() and not p.is_symlink() for p in ents)
        tr.chk("physical_artifacts", ok_f, "model_files_mismatch", model=m)
        sums, n_ok = {k: np.zeros(CUBE_SHAPE) for k in ENS_KEYS}, 0
        for s_i, seed in enumerate(SEEDS):
            npz_p, js_p = pdir / m / f"{seed}.npz", pdir / m / f"{seed}.json"
            try:
                _check_sidecar(_read_json(js_p), m, seed, _sha256(npz_p),
                               md["digests"], chosen.get(m), tr)
                with _open_npz(npz_p) as npz:
                    if not set(PHYS_KEYS) <= set(npz.files): raise ValueError("missing_phys_keys")
                    arrs = {k: _load_cube(npz, k, CUBE_SHAPE) for k in PHYS_KEYS}
            except (OSError, ValueError, KeyError) as exc:
                tr.fail("physical_artifacts", _serr(exc), model=m, seed=seed)
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                for tag, fx in (("truth", md["truth"]), ("S0", refs["S0"]), ("H", refs["H"])):
                    if fx is None:
                        refs[tag] = arrs[tag].copy()
                        tr.ok("consistency")
                    else:
                        err = float(np.max(np.abs(arrs[tag] - fx)))
                        rsn = "diff_overflow" if not math.isfinite(err) else f"{tag}_mismatch"
                        tr.chk("consistency", np.array_equal(arrs[tag], fx), rsn, err=err,
                               model=m, seed=seed)
                be = float(np.max(np.abs(arrs["base"] - md["eval_preds"][m][s_i])))
            rsn_b = "diff_overflow" if not math.isfinite(be) else "base_eval_mismatch"
            tr.chk("consistency", math.isfinite(be) and be <= btol, rsn_b, err=be,
                   model=m, seed=seed)
            for k in ENS_KEYS: sums[k] += arrs[k]
            n_ok += 1
        if n_ok == len(SEEDS): ens[m] = {k: sums[k] / float(len(SEEDS)) for k in ENS_KEYS}
    return refs["S0"], refs["H"], ens


def _check_diagnostics(root: Path, models: Tuple[str, ...], prim: str, tbl: Mapping[str, Any],
                       p_ci: Mapping[str, Any], n_boot: int, tol: float, tr: _Tracker) -> None:
    cs, bs, ps = "diagnostics_cells", "diagnostics_bands", "primary_bootstrap_ci"
    c_hdr = ("model", "season", "lead") + DIAG_METRICS
    c_rows = _load_csv(root / "diagnostics/cells.csv", c_hdr, tr, (cs,))
    if c_rows is not None:
        seen: Set[Tuple[str, int, int]] = set()
        for r in c_rows:
            m = r["model"]
            try:
                s, l = _pu(r["season"]), _pu(r["lead"])
            except ValueError:
                tr.fail(cs, "invalid_key", model=_stag(m, models))
                continue
            if m not in models or not (1 <= s <= 12) or not (2 <= l <= 23) or (m, s, l) in seen:
                tr.fail(cs, "unexpected_or_dup_row", model=_stag(m, models), season=s, lead=l)
                continue
            seen.add((m, s, l))
            app = HAM_METRICS if m == "Ham" else DIAG_METRICS
            kw = {"model": m, "season": s, "lead": l}
            for met in DIAG_METRICS:
                if met not in app:
                    tr.chk(cs, r[met] == "", "unexpected_ham_value", metric=met, **kw)
                else:
                    ev = float(tbl[m][met][s - 1, l - LEAD_START])
                    _check_opt_float(tr, cs, r[met], ev, tol, metric=met, **kw)
        exp_c = {(m, s, l) for m in models for s in range(1, 13) for l in range(2, 24)}
        tr.chk(cs, seen == exp_c, "row_set_mismatch")
    b_hdr = (("model", "band") + DIAG_METRICS
             + tuple(f"{m}_{s}" for m in DIAG_METRICS for s in ("lo", "hi"))
             + tuple(f"{m}_undefined" for m in DIAG_METRICS))
    b_rows = _load_csv(root / "diagnostics/bands.csv", b_hdr, tr, (bs, ps))
    if b_rows is None: return
    bmap, seen_b = {n: (lo, hi) for n, lo, hi in DIAG_BANDS}, set()
    for r in b_rows:
        m, bn = r["model"], r["band"]
        if m not in models or bn not in bmap or (m, bn) in seen_b:
            tr.fail(bs, "unexpected_or_dup_row", model=_stag(m, models), band=_stag(bn, bmap))
            continue
        seen_b.add((m, bn))
        (lo_i, hi_i), kw = bmap[bn], {"model": m, "band": bn}
        app = HAM_METRICS if m == "Ham" else DIAG_METRICS
        for met in DIAG_METRICS:
            c0, cl, ch, cu = met, f"{met}_lo", f"{met}_hi", f"{met}_undefined"
            if met not in app:
                tr.chk(bs, all(r[c] == "" for c in (c0, cl, ch, cu)),
                       "unexpected_ham_value", metric=met, **kw)
                continue
            ev = float(np.mean(tbl[m][met][:, lo_i:hi_i]))
            _check_opt_float(tr, bs, r[c0], ev, tol, metric=met, **kw)
            if m == prim and bn in p_ci:
                clo, chi, eu = p_ci[bn][met]
                _check_opt_float(tr, ps, r[cl], clo, tol, metric=cl, **kw)
                _check_opt_float(tr, ps, r[ch], chi, tol, metric=ch, **kw)
                try: tr.chk(ps, _pu(r[cu]) == eu, "undefined_count_mismatch", metric=met, **kw)
                except ValueError: tr.fail(ps, "invalid_undefined_int", metric=met, **kw)
            else:
                try:
                    gu, gl, gh = _pu(r[cu]), _pf(r[cl]), _pf(r[ch])
                    ok_s = (gl is None and gh is None) if gu == n_boot else (
                        gl is not None and gh is not None and gl <= gh)
                    tr.chk(bs, 0 <= gu <= n_boot and ok_s, "invalid_ci_fields", metric=met, **kw)
                except ValueError: tr.fail(bs, "invalid_ci_fields", metric=met, **kw)
    tr.chk(bs, seen_b == {(m, bn) for m in models for bn in bmap}, "row_set_mismatch")
    if not {(prim, bn) for bn in bmap}.issubset(seen_b): tr.fail(ps, "missing_primary_band_row")
def _check_analogs(root: Path, s0: np.ndarray, h: np.ndarray, truth: np.ndarray,
                   fc: Mapping[str, np.ndarray], models: Tuple[str, ...],
                   tol: float, tr: _Tracker) -> None:
    sec, cubes = "analogs_band_summary", [s0, h, truth] + [fc[m] for m in models]
    dcols, nv = tuple(f"diff_{n}" for n in ("S0", "H", "truth") + models), len(cubes)
    cn = {s: np.zeros((N_SEASONS, N_LEADS), dtype=np.int64) for s in ANALOG_SUBSETS}
    cm = {s: np.full((N_SEASONS, N_LEADS, nv), np.nan) for s in ANALOG_SUBSETS}
    for k in range(N_SEASONS):
        for li in range(N_LEADS):
            mat = np.stack([c[:, k, li] for c in cubes], axis=0)
            sv, hv, acc = mat[0], mat[1], {s: [] for s in ANALOG_SUBSETS}
            for i in range(N_YEARS - 1):
                si, hi = float(sv[i]), float(hv[i])
                for j in range(i + 1, N_YEARS):
                    sj, hj = float(sv[j]), float(hv[j])
                    if abs(si - sj) <= 0.25 and abs(hi - hj) >= 0.20:
                        a, b = (i, j) if hi > hj else (j, i)
                        dv = (mat[:, a] - mat[:, b]).tolist()
                        acc["all"].append(dv)
                        if min(si, sj) >= 0.5: acc["warm"].append(dv)
                        if max(si, sj) <= -0.5: acc["cold"].append(dv)
            for s in ANALOG_SUBSETS:
                rows_s = acc[s]
                cn[s][k, li] = len(rows_s)
                if rows_s:
                    cm[s][k, li] = [math.fsum(rv[vi] for rv in rows_s) / len(rows_s)
                                    for vi in range(nv)]
    exp_h = ("subset", "band", "lead_start", "lead_end",
             "n_pairs", "n_cells", "n_cells_total", "is_empty") + dcols
    rows = _load_csv(root / "analogs/band_summary.csv", exp_h, tr, (sec,))
    if rows is None: return
    bmap, seen = {bn: (ls, le) for bn, ls, le in ANALOG_BANDS}, set()
    for r in rows:
        sub, bn = r["subset"], r["band"]
        if sub not in ANALOG_SUBSETS or bn not in bmap or (sub, bn) in seen:
            tr.fail(sec, "unexpected_or_dup_row",
                    subset=_stag(sub, ANALOG_SUBSETS), band=_stag(bn, bmap))
            continue
        seen.add((sub, bn))
        (ls, le), kw = bmap[bn], {"subset": sub, "band": bn}
        sl = slice(ls - LEAD_START, le - LEAD_START + 1)
        np_s, cm_s = cn[sub][:, sl], cm[sub][:, sl, :]
        ne = np_s > 0
        enc = int(np.sum(ne))
        emp = enc == 0
        try:
            got_c = (_pu(r["lead_start"]), _pu(r["lead_end"]), _pu(r["n_pairs"]),
                     _pu(r["n_cells"]), _pu(r["n_cells_total"]), r["is_empty"])
            exp_c = (ls, le, int(np.sum(np_s)), enc, int(np_s.size), "true" if emp else "false")
            tr.chk(sec, got_c == exp_c, "count_or_flag_mismatch", **kw)
        except ValueError:
            tr.fail(sec, "invalid_count_field", **kw)
        for vi, col in enumerate(dcols):
            ev = float("nan") if emp else math.fsum(cm_s[:, :, vi][ne].tolist()) / float(enc)
            _check_opt_float(tr, sec, r[col], ev, tol, metric=col, **kw)
    tr.chk(sec, seen == {(s, bn) for s in ANALOG_SUBSETS for bn in bmap}, "row_set_mismatch")


def check_physics(root: Path, n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                  tol: float = DEFAULT_TOL, base_tol: float = DEFAULT_BASE_TOL) -> Dict[str, Any]:
    """Run all independent physics checks and atomically write RUN/review/physics.json."""
    if not (_is_int(n_boot) and n_boot >= 1 and _is_int(seed) and seed >= 0
            and _is_num(tol) and tol >= 0 and _is_num(base_tol) and base_tol >= 0):
        raise ValueError("invalid_check_parameters")
    run_root = Path(root)
    if not run_root.is_dir(): raise FileNotFoundError("run_root_missing")
    tr, prim, stat, models_out = _Tracker(), None, None, []
    md = _check_metadata(run_root, float(tol), tr)
    if md is None:
        for sec in SECTIONS[1:]: tr.fail(sec, "skipped_invalid_metadata")
    else:
        prim, stat, neural = md["primary"], md["static_required"], md["neural"]
        all_m, models_out = neural + ("Ham",), list(neural + ("Ham",))
        s0, h, ens = _load_physical(run_root, md, float(base_tol), tr)
        if not (s0 is not None and h is not None and len(ens) == len(all_m)):
            for sec in SECTIONS[3:]: tr.fail(sec, "skipped_missing_physical")
        else:
            tbl = _compute_cells(md["truth"], s0, h, ens, all_m)
            ci = _boot_primary(md["truth"], s0, h, ens[prim], int(n_boot), int(seed))
            _check_diagnostics(run_root, all_m, prim, tbl, ci, int(n_boot), float(tol), tr)
            efc = {"Ham": md["ham"],
                   **{m: np.mean(md["eval_preds"][m], 0, dtype=np.float64) for m in neural}}
            _check_analogs(run_root, s0, h, md["truth"], efc, ("Ham",) + neural, float(tol), tr)
    ok, counts, mx, nf, checks = tr.done()
    report = {"schema_version": 1, "pass": ok, "primary": prim, "static_required": stat,
              "models": models_out, "seeds": list(SEEDS),
              "tolerances": {"metric_tol": float(tol), "base_tol": float(base_tol)},
              "bootstrap": {"n_boot": int(n_boot), "min_required_n_boot": DEFAULT_N_BOOT,
                            "meets_min_n_boot": int(n_boot) >= DEFAULT_N_BOOT, "seed": int(seed),
                            "block_len": 3, "ci_percentiles": [2.5, 97.5],
                            "method": "circular_block_index_slicing_qr_ols",
                            "bands_verified": [bn for bn, _, _ in DIAG_BANDS],
                            "metrics_verified": list(DIAG_METRICS)},
              "counts": counts, "nonfinite_error": nf, "max_abs_err": mx, "checks": checks}
    dst = run_root / "review/physics.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".physics.", suffix=".tmp", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(dst))
    except Exception:
        try: tmp.unlink()
        except OSError: pass
        raise
    return report
def _parg(raw: str, is_int: bool, min_val: int = 1) -> Any:
    try: val = int(raw) if is_int else float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid numeric argument") from exc
    if (is_int and val < min_val) or (not is_int and (not math.isfinite(val) or val < 0.0)):
        raise argparse.ArgumentTypeError("argument out of range")
    return val
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -B -m ocean.check_physics")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--n-boot", type=lambda s: _parg(s, True, 1), default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=lambda s: _parg(s, True, 0), default=DEFAULT_SEED)
    p.add_argument("--tol", type=lambda s: _parg(s, False), default=DEFAULT_TOL)
    p.add_argument("--base-tol", type=lambda s: _parg(s, False), default=DEFAULT_BASE_TOL)
    args = p.parse_args(argv)
    try: rep = check_physics(args.root, args.n_boot, args.seed, args.tol, args.base_tol)
    except (OSError, ValueError) as exc:
        print(f"ocean.check_physics error: {_serr(exc)}", file=sys.stderr)
        return 1
    return 0 if rep["pass"] else 1
if __name__ == "__main__":
    raise SystemExit(main())
