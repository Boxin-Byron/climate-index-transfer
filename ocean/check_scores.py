"""Independent statistical audit for ocean-only Niño3.4 hindcast scores."""
from __future__ import annotations
if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m ocean.check_scores --root RUN")

import argparse, csv, hashlib, json, math, os, re, sys, tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

N_YEARS, N_SEASONS, N_LEADS, DEV_YEARS, N_CELLS = 34, 12, 22, 23, 264
SEEDS, CANDIDATES = (42, 43, 44, 45, 46), ("A", "B", "C")
BASE_SEEDED, REFERENCES = ("A", "B", "C", "Hu"), ("Ham", "Hu")
BANDS = (("2-23", 2, 23), ("2-6", 2, 6), ("7-12", 7, 12),
         ("13-18", 13, 18), ("19-23", 19, 23), ("13-23", 13, 23))
BAND_NAMES, REGIMES = tuple(b[0] for b in BANDS), ("warm", "cold", "non_extreme")
BASE_PAIRS = (("A", "Ham"), ("A", "Hu"), ("A", "C"), ("B", "Ham"), ("B", "Hu"),
              ("B", "C"), ("B", "A"), ("C", "Ham"), ("C", "Hu"), ("Hu", "Ham"))
STATIC_PAIRS = (("B", "S"), ("S", "Ham"), ("S", "Hu"), ("S", "C"))
MCOLS = ("r", "rmse", "bias", "sd_ratio", "nrmse")
COBS = MCOLS + ("obs_sd",)
EV_F = ("mean_forecast", "mean_obs", "obs_amplitude", "pred_amplitude",
        "bias", "mae", "rmse", "r", "cell_r", "cell_rmse")
CIS = (("r_ci_95", "r_lo", "r_hi"), ("rmse_ci_95", "rmse_lo", "rmse_hi"),
       ("r_bonf_ci", "r_bonf_lo", "r_bonf_hi"), ("rmse_bonf_ci", "rmse_bonf_lo", "rmse_bonf_hi"))
DEFAULT_N_BOOT, DEFAULT_SEED, DEFAULT_BATCH, DEFAULT_TOL = 10000, 20261226, 50, 1e-6
BLOCK_LEN, EVENT_SIGMA, FREEZE_VERSION, MAX_FAILURES = 3, 1.5, 1, 50
MIN_WINS = (20, 11, 212)
CONST_TOL_SQ = (64.0 * float(np.finfo(np.float64).eps)) ** 2
_HEX64, _UINT = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"^[0-9]+$")

class AuditError(ValueError):
    """Sanitized error carrying a path-free reason code."""

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

def _is_hex(v: Any) -> bool:
    return isinstance(v, str) and _HEX64.fullmatch(v) is not None

def _is_tl(v: Any, exp: Sequence[Any], ii: bool) -> bool:
    ok_t = _is_int if ii else (lambda x: isinstance(x, str))
    return isinstance(v, list) and v == list(exp) and all(ok_t(x) for x in v)

def _clean(v: Any) -> Optional[float]:
    f = None if v is None else float(v)
    return None if f is None or not math.isfinite(f) else (0.0 if f == 0.0 else f)

class Auditor:
    def __init__(self, tol: float) -> None:
        self.tol, self.total, self.failed = float(tol), 0, 0
        self.max_error, self.nonfinite_error = 0.0, False
        self.sections: Dict[str, Dict[str, Any]] = {}
        self.failures: List[Dict[str, Any]] = []

    def record(self, sec: str, item: str, ok: bool, rsn: str = "", diff: Any = None) -> bool:
        b = self.sections.setdefault(
            sec, {"total": 0, "failed": 0, "max_error": 0.0, "nonfinite_error": False})
        self.total, b["total"] = self.total + 1, b["total"] + 1
        self.failed, b["failed"] = self.failed + int(not ok), b["failed"] + int(not ok)
        if diff is not None:
            d = abs(float(diff))
            if math.isfinite(d):
                self.max_error, b["max_error"] = max(self.max_error, d), max(b["max_error"], d)
            else:
                self.nonfinite_error = b["nonfinite_error"] = True
        if not ok and len(self.failures) < MAX_FAILURES:
            e: Dict[str, Any] = {"section": sec, "item": item, "reason": rsn or "mismatch"}
            if diff is not None:
                e["abs_diff"] = _clean(abs(float(diff)))
            self.failures.append(e)
        return ok

    def eq(self, sec: str, item: str, a: Any, e: Any) -> bool:
        return self.record(sec, item, type(a) is type(e) and a == e, "value_mismatch")

    def flt(self, sec: str, item: str, actual: float, expected: float) -> bool:
        a, e = float(actual), float(expected)
        if math.isnan(e):
            return self.record(sec, item, math.isnan(a), "nan_mismatch")
        if math.isinf(e):
            return self.record(sec, item, math.isinf(a) and (a > 0) == (e > 0), "inf_mismatch")
        if not math.isfinite(a):
            return self.record(sec, item, False, "nonfinite_actual")
        diff = abs(a - e)
        if not math.isfinite(diff):
            return self.record(sec, item, False, "diff_overflow", diff)
        return self.record(sec, item, diff <= self.tol, "tol_exceeded", diff)

    def opt_flt(self, sec: str, item: str, a: Any, e: Optional[float]) -> bool:
        if e is None:
            return self.record(sec, item, a is None, "null_mismatch")
        return self.flt(sec, item, float(a), float(e)) if _is_num(a) else self.record(
            sec, item, False, "type_mismatch")

    def finalized_sections(self) -> Dict[str, Dict[str, Any]]:
        return {s: {"total": b["total"], "passed": b["total"] - b["failed"], "failed": b["failed"],
                    "max_error": None if b["nonfinite_error"] else _clean(b["max_error"]),
                    "nonfinite_error": b["nonfinite_error"]} for s, b in self.sections.items()}

def _chk_opt(rec: Auditor, sec: str, blk: Mapping[str, Any], prefix: str,
             pairs: Sequence[Tuple[str, Any]]) -> None:
    for key, exp in pairs:
        if key not in blk:
            rec.record(sec, f"{prefix}{key}", False, "missing_key")
        else:
            rec.opt_flt(sec, f"{prefix}{key}", blk[key], _clean(exp))

def _chk_p(p: Path, code: str, is_dir: bool = False) -> None:
    if p.is_symlink():
        raise AuditError(f"{code}_symlink")
    if not (p.is_dir() if is_dir else p.is_file()):
        raise AuditError(f"{code}_{'invalid_dir' if is_dir else 'missing'}")

def _sha(p: Path, code: str) -> str:
    _chk_p(p, code)
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        raise AuditError(f"{code}_read_error")

def _rjson(p: Path, code: str) -> Dict[str, Any]:
    _chk_p(p, code)
    try:
        data = json.loads(p.read_text(encoding="utf-8"),
                          parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    except (OSError, UnicodeDecodeError, ValueError):
        raise AuditError(f"{code}_invalid_json")
    if not isinstance(data, dict):
        raise AuditError(f"{code}_not_object")
    return data

def _rcsv(p: Path, req: Sequence[str], kfn: Any, sec: str, rec: Auditor) -> Dict[Any, Any]:
    _chk_p(p, f"{sec}_csv")
    try:
        with p.open("r", encoding="utf-8", newline="") as fh:
            rdr = csv.DictReader(fh)
            hdr = rdr.fieldnames
            if not hdr or len(set(hdr)) != len(hdr) or not set(req).issubset(hdr):
                raise AuditError(f"{sec}_csv_bad_header")
            tbl, dups = {}, 0
            for row in rdr:
                if None in row or any(v is None for v in row.values()):
                    raise AuditError(f"{sec}_csv_malformed_row")
                k = kfn(row)
                dups += int(k in tbl)
                tbl.setdefault(k, row)
    except AuditError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error):
        raise AuditError(f"{sec}_csv_read_error")
    rec.record(sec, "no_duplicate_keys", dups == 0, "duplicate_keys")
    return tbl

def _pv(raw: str, kd: str) -> Any:
    if kd == "u" and _UINT.fullmatch(raw) is not None:
        return int(raw)
    if kd == "b" and raw in ("True", "False"):
        return raw == "True"
    if kd == "f" and raw:
        with suppress(ValueError):
            return float(raw)
    raise AuditError(f"bad_{kd}")

def _wjson(path: Path, payload: Mapping[str, Any]) -> None:
    par = path.parent
    if par.is_symlink() or (par.exists() and not par.is_dir()) or path.is_symlink():
        raise AuditError("review_target_invalid")
    par.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    tmp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=str(par), suffix=".tmp", delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        if tmp is not None:
            with suppress(OSError):
                tmp.unlink()
        raise

def _check_chosen_consistency(sel: Mapping[str, Any], frz: Mapping[str, Any],
                              seeded: Tuple[str, ...], rec: Auditor) -> None:
    ok_f = isinstance(frz.get("chosen"), dict) and set(frz["chosen"]) == set(seeded)
    ok_s = isinstance(sel.get("chosen"), dict) and set(sel["chosen"]) == set(seeded)
    for tag, obj, ok in (("freeze", frz, ok_f), ("selection", sel, ok_s)):
        if "chosen" in obj:
            rec.record("metadata", f"{tag}_chosen_keys", ok, "schema_mismatch")
    if not (ok_f and ok_s):
        return
    for m in seeded:
        fm, sm = frz["chosen"][m], sel["chosen"][m]
        if not (isinstance(fm, dict) and isinstance(sm, dict)):
            rec.record("metadata", f"chosen_match_{m}", False, "schema_mismatch")
            continue
        for ck in ("epoch", "step", "rmse"):
            it = f"chosen_{m}_{ck}"
            if ck not in sm or ck not in fm:
                rec.record("metadata", it, False, "missing_key")
            elif ck == "rmse" and _is_num(sm[ck]) and _is_num(fm[ck]):
                rec.flt("metadata", it, float(sm[ck]), float(fm[ck]))
            elif ck != "rmse" and _is_int(sm[ck]) and _is_int(fm[ck]):
                rec.eq("metadata", it, sm[ck], fm[ck])
            else:
                rec.record("metadata", it, False, "type_mismatch")

def _verify_meta(root: Path, rec: Auditor) -> Tuple[Any, ...]:
    sel, frz = _rjson(root / "selection.json", "sel"), _rjson(root / "freeze.json", "frz")
    smry = _rjson(root / "eval" / "summary.json", "summary")
    ssha, fsha = _sha(root / "selection.json", "sel"), _sha(root / "freeze.json", "frz")
    psha = _sha(root / "eval" / "predictions.npz", "predictions")
    primary, sreq = sel.get("primary"), sel.get("static_required")
    if not isinstance(primary, str) or primary not in CANDIDATES or not isinstance(sreq, bool):
        raise AuditError("selection_schema")
    seeded = BASE_SEEDED + ("S",) if sreq else BASE_SEEDED
    rec.eq("metadata", "freeze_version", frz.get("version"), FREEZE_VERSION)
    for tag, obj in (("freeze", frz), ("summary", smry)):
        rec.eq("metadata", f"{tag}_primary", obj.get("primary"), primary)
        rec.eq("metadata", f"{tag}_static_required", obj.get("static_required"), sreq)
        ok_m = _is_tl(obj.get("models"), seeded, False)
        rec.record("metadata", f"{tag}_models", ok_m, "mismatch")
        rec.record("metadata", f"{tag}_seeds", _is_tl(obj.get("seeds"), SEEDS, True), "mismatch")
    for k, exp, ii in (("models", seeded, False), ("seeds", SEEDS, True)):
        if k in sel:
            rec.record("metadata", f"selection_{k}", _is_tl(sel[k], exp, ii), "mismatch")
    for key, rel, known in (("selection", "selection.json", ssha),
                            ("dev_summary", "dev_summary.csv", None)):
        if key == "dev_summary" and key not in frz:
            continue
        blk = frz.get(key)
        ok = isinstance(blk, dict) and blk.get("path") == rel and _is_hex(blk.get("sha256"))
        rec.record("metadata", f"freeze_{key}_ref", ok, "schema_mismatch")
        if ok:
            try:
                rec.eq("metadata", f"{key}_sha256", known or _sha(root / rel, key), blk["sha256"])
            except AuditError as exc:
                rec.record("metadata", f"{key}_sha256", False, str(exc))
    _check_chosen_consistency(sel, frz, seeded, rec)
    if "refit" in frz:
        rf, sk = frz["refit"], {str(s) for s in SEEDS}
        rok = (isinstance(rf, dict) and set(rf) == set(seeded)
               and all(isinstance(rf[m], dict) and set(rf[m]) == sk for m in seeded))
        rec.record("metadata", "freeze_refit_keys", rok, "schema_mismatch")
    if "code" in frz:
        cb = frz["code"]
        cok = (isinstance(cb, dict) and bool(cb)
               and all(isinstance(k, str) and bool(k) and _is_hex(v) for k, v in cb.items()))
        rec.record("metadata", "freeze_code_digests", cok, "schema_mismatch")
    for k, v in (("freeze_path", "freeze.json"), ("freeze_sha256", fsha),
                 ("predictions_path", "eval/predictions.npz"), ("predictions_sha256", psha)):
        rec.eq("metadata", f"summary_{k}", smry.get(k), v)
    if "shapes" in smry:
        sh, c3 = smry["shapes"], [N_YEARS, N_SEASONS, N_LEADS]
        es = {"truth": c3, "Ham": c3, **{m: [len(SEEDS)] + c3 for m in seeded}}
        ok_sh = (isinstance(sh, dict) and set(sh) == set(es)
                 and all(_is_tl(sh[k], es[k], True) for k in es))
        rec.record("metadata", "summary_shapes", ok_sh, "schema_mismatch")
    if "ham_check" in smry:
        hc = smry["ham_check"]
        rec.record("metadata", "summary_ham_check",
                   isinstance(hc, dict) and hc.get("passed") is True, "ham_check_failed")
    metrics = smry.get("metrics") if isinstance(smry.get("metrics"), dict) else None
    if "metrics" in smry and metrics is None:
        rec.record("metadata", "summary_metrics_obj", False, "schema_mismatch")
    return primary, sreq, seeded, seeded + ("Ham",), metrics

def _ens_mean(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float64)
    fin, eq = np.all(np.isfinite(v), axis=0), np.all(v == v[0:1], axis=0)
    safe = np.where(fin[None], v, 0.0)
    out = np.where(fin & eq, v[0], np.sum(safe, axis=0) / float(v.shape[0]))
    ovf = fin & (~eq) & (~np.isfinite(out))
    if np.any(ovf):
        out = np.where(ovf, np.sum(safe / float(v.shape[0]), axis=0), out)
    return np.where(fin, out, np.nan)

def _cstats(x: np.ndarray, ax: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        lo, hi = np.min(x, axis=ax), np.max(x, axis=ax)
        eq, sc = hi == lo, np.maximum(np.abs(lo), np.abs(hi))
        safe = np.where((sc > 0.0) & (~eq), sc, 1.0)
        se = np.expand_dims(safe, ax)
        du = np.where(np.expand_dims(eq, ax), 0.0, x / se)
        du = du - np.mean(du, axis=ax, keepdims=True)
        uv = np.mean(du * du, axis=ax)
        c = eq | (uv <= CONST_TOL_SQ)
        su = np.where(c, 0.0, np.sqrt(np.maximum(uv, 0.0)))
        return np.where(np.expand_dims(c, ax), 0.0, du), su, np.where(c, 0.0, su * safe), c

def _corr_c(up: Any, sp: Any, pc: Any, uo: Any, so: Any, oc: Any, v: Any, ax: int) -> Any:
    with np.errstate(over="ignore", invalid="ignore"):
        ok = v & (~pc) & (~oc) & np.isfinite(sp) & np.isfinite(so) & (sp > 0) & (so > 0)
        den, cov = np.where(ok, sp * so, 1.0), np.mean(up * uo, axis=ax)
        ok = ok & np.isfinite(den) & np.isfinite(cov) & (den > 0.0)
        r = np.where(ok, cov, 0.0) / np.where(ok, den, 1.0)
        return np.where(ok, np.clip(r, -1.0, 1.0), np.nan)

def _r1d(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    up, sp, _, pc = _cstats(x, 0)
    uo, so, _, oc = _cstats(y, 0)
    return float(_corr_c(up, sp, pc, uo, so, oc, np.array(True), 0))

def _load_arr(npz: Any, nm: str, sh: Tuple[int, ...], code: str) -> np.ndarray:
    if nm not in npz.files:
        raise AuditError(f"{code}_missing_{nm}")
    a = npz[nm]
    if a.dtype.kind not in ("f", "i", "u") or a.shape != sh:
        raise AuditError(f"{code}_bad_{nm}")
    return np.array(a, dtype=np.float64, copy=True)

def _load_data(root: Path, seeded: Tuple[str, ...], rec: Auditor) -> Tuple[Any, ...]:
    c3, c4 = (N_YEARS, N_SEASONS, N_LEADS), (len(SEEDS), N_YEARS, N_SEASONS, N_LEADS)
    specs = [("truth", c3), ("Ham", c3)] + [(m, c4) for m in seeded]
    raw: Dict[str, np.ndarray] = {}
    _chk_p(root / "eval" / "predictions.npz", "predictions")
    with np.load(root / "eval" / "predictions.npz", allow_pickle=False) as npz:
        k_ok = set(npz.files) == {k for k, _ in specs}
        rec.record("predictions", "key_set", k_ok, "key_mismatch")
        for nm, sh in specs:
            raw[nm] = _load_arr(npz, nm, sh, "predictions")
            fin = bool(np.all(np.isfinite(raw[nm])))
            rec.record("predictions", f"{nm}_finite", fin, "nonfinite")
    ref: Optional[np.ndarray] = None
    for m in seeded:
        for s in SEEDS:
            dp = root / "dev" / m / str(s) / "dev.npz"
            _chk_p(dp, f"dev_{m}_{s}")
            with np.load(dp, allow_pickle=False) as npz:
                arr = _load_arr(npz, "truth", (DEV_YEARS, N_SEASONS, N_LEADS), f"dev_{m}_{s}")
            fin = bool(np.all(np.isfinite(arr)))
            if not rec.record("dev_truth", f"{m}_{s}_finite", fin, "nonfinite"):
                raise AuditError("dev_truth_nonfinite")
            lc = all(bool(np.array_equal(arr[:, :, k], arr[:, :, 0])) for k in range(1, N_LEADS))
            rec.record("dev_truth", f"{m}_{s}_lead_const", lc, "lead_mismatch")
            if ref is None:
                ref = arr
            else:
                eq = bool(np.array_equal(arr, ref))
                rec.record("dev_truth", f"{m}_{s}_match", eq, "truth_mismatch")
    s0 = ref[:, :, 0]  # type: ignore[index]
    mu, (_, _, sd, c) = np.mean(s0, axis=0), _cstats(s0, 0)
    pos = bool(np.all(np.isfinite(mu)) and np.all(np.isfinite(sd))
               and not np.any(c) and np.all(sd > 0))
    if not rec.record("dev_truth", "positive_season_sd", pos, "zero_sd"):
        raise AuditError("dev_truth_zero_sd")
    smap = {m: raw[m] for m in seeded}
    emap = {"Ham": raw["Ham"], **{m: _ens_mean(raw[m]) for m in seeded}}
    return raw["truth"], smap, emap, mu + EVENT_SIGMA * sd, mu - EVENT_SIGMA * sd

def _score_cells(pred: np.ndarray, obs: np.ndarray) -> Dict[str, np.ndarray]:
    pf, of = np.all(np.isfinite(pred), axis=0), np.all(np.isfinite(obs), axis=0)
    pair, ps, os_ = pf & of, np.where(pf[None], pred, 0.0), np.where(of[None], obs, 0.0)
    up, sp, psd, pc0 = _cstats(ps, 0)
    uo, so, osd, oc0 = _cstats(os_, 0)
    pc, oc = pf & pc0, of & oc0
    psd, osd = np.where(pf, psd, np.nan), np.where(of, osd, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        df = ps - os_
        bias = np.where(pair, np.mean(df, 0), np.nan)
        rmse = np.where(pair, np.sqrt(np.mean(df * df, 0)), np.nan)
        ok_o = pair & (~oc) & np.isfinite(osd) & (osd > 0.0)
        sc = np.where(ok_o, osd, 1.0)
        sdr = np.where(ok_o & np.isfinite(psd), psd / sc, np.nan)
        nrmse = np.where(ok_o & np.isfinite(rmse), rmse / sc, np.nan)
    return {"r": _corr_c(up, sp, pc, uo, so, oc, ok_o, 0), "rmse": rmse, "bias": bias,
            "sd_ratio": sdr, "obs_sd": osd, "nrmse": nrmse,
            "p_fin": pf, "o_fin": of, "p_const": pc, "o_const": oc}

def _agg_bands(cm: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    return {b: {k: float(np.mean(cm[k][:, lo - 2:hi - 1])) for k in MCOLS} for b, lo, hi in BANDS}

def _score_events(pred: Any, obs: Any, warm: Any, cold: Any) -> Dict[Any, Dict[str, Any]]:
    wb, cb, of = warm[None, :, None], cold[None, :, None], np.isfinite(obs)
    masks = {"warm": of & (obs >= wb), "cold": of & (obs <= cb),
             "non_extreme": of & (obs > cb) & (obs < wb)}
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for bn, lo, hi in BANDS:
        pb, ob = pred[:, :, lo - 2:hi - 1], obs[:, :, lo - 2:hi - 1]
        nl, ob_fin = pb.shape[2], bool(np.all(np.isfinite(ob)))
        for rg in REGIMES:
            mb = masks[rg][:, :, lo - 2:hi - 1]
            ys, ns = np.any(mb, axis=2), int(np.sum(mb))
            row: Dict[str, Any] = {
                "count": int(np.sum(ys)), "n_samples": ns, "missing_events": ns == 0,
                "n_missing_seasons": int(np.sum(np.sum(ys, axis=0) == 0)),
                "constant_forecast": False, "constant_obs": False,
                **{k: float("nan") for k in EV_F},
            }
            if ns > 0 and ob_fin:
                ps, os_ = pb[mb], ob[mb]
                row.update(constant_obs=bool(_cstats(os_, 0)[3]), mean_obs=float(np.mean(os_)),
                           obs_amplitude=float(np.mean(np.abs(os_))))
                if bool(np.all(np.isfinite(ps))):
                    df = ps - os_
                    row.update(constant_forecast=bool(_cstats(ps, 0)[3]),
                               mean_forecast=float(np.mean(ps)),
                               pred_amplitude=float(np.mean(np.abs(ps))),
                               bias=float(np.mean(df)), mae=float(np.mean(np.abs(df))),
                               rmse=float(np.sqrt(np.mean(df * df))), r=_r1d(ps, os_))
                cr, ce = np.full((N_SEASONS, nl), np.nan), np.full((N_SEASONS, nl), np.nan)
                for si in range(N_SEASONS):
                    for li in range(nl):
                        mc = mb[:, si, li]
                        if int(np.sum(mc)) >= 1 and bool(np.all(np.isfinite(pb[mc, si, li]))):
                            pc_, oc_ = pb[mc, si, li], ob[mc, si, li]
                            ce[si, li] = math.sqrt(float(np.mean((pc_ - oc_) ** 2)))
                            if pc_.size >= 2:
                                cr[si, li] = _r1d(pc_, oc_)
                row.update(cell_r=float(np.mean(cr)), cell_rmse=float(np.mean(ce)))
            out[(bn, rg)] = row
    return out

def _boot_slice(ens: Mapping[str, np.ndarray], obs: np.ndarray,
                n_boot: int, batch: int, seed: int) -> Tuple[Any, Any]:
    """Paired circular 3-year block bootstrap via explicit year-index slicing."""
    nb = (N_YEARS + BLOCK_LEN - 1) // BLOCK_LEN
    starts = np.random.default_rng(seed).integers(0, N_YEARS, size=(n_boot, nb))
    idx = np.empty((n_boot, nb * BLOCK_LEN), dtype=np.int64)
    for off in range(BLOCK_LEN):
        idx[:, off::BLOCK_LEN] = (starts + off) % N_YEARS
    idx, of = idx[:, :N_YEARS], np.all(np.isfinite(obs), axis=0)
    ocube = np.where(of[None], obs, 0.0)
    pv = {m: of & np.all(np.isfinite(a), axis=0) for m, a in ens.items()}
    pc = {m: np.where(pv[m][None], a, 0.0) for m, a in ens.items()}
    br = {m: np.empty((len(BANDS), n_boot)) for m in ens}
    be = {m: np.empty((len(BANDS), n_boot)) for m in ens}
    for st in range(0, n_boot, batch):
        en = min(st + batch, n_boot)
        o_s = ocube[idx[st:en]]  # explicit year-axis slice: (batch, 34, 12, 22)
        uo, so, _, oc = _cstats(o_s, 1)
        for m, pcube in pc.items():
            v, p_s = pv[m][None], pcube[idx[st:en]]
            with np.errstate(over="ignore", invalid="ignore"):
                rmse = np.where(v, np.sqrt(np.mean((p_s - o_s) ** 2, axis=1)), np.nan)
            up, sp, _, pco = _cstats(p_s, 1)
            rmat = _corr_c(up, sp, pco, uo, so, oc, v, 1)
            for bi, (_, lo, hi) in enumerate(BANDS):
                br[m][bi, st:en] = np.mean(rmat[:, :, lo - 2:hi - 1], axis=(1, 2))
                be[m][bi, st:en] = np.mean(rmse[:, :, lo - 2:hi - 1], axis=(1, 2))
    return br, be

def _pct(v: np.ndarray, qs: Tuple[float, float]) -> Tuple[float, float]:
    if not bool(np.all(np.isfinite(v))):
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, qs)
    return float(lo), float(hi)

def _wsum(rm: Any, em: Any, rr: Any, er: Any) -> int:
    fin = np.isfinite(rm) & np.isfinite(em) & np.isfinite(rr) & np.isfinite(er)
    return int(np.sum(fin & (rm > rr) & (em < er)))

def _chk_tbl(sdir: Path, rec: Auditor, sec: str, keys: Sequence[str], kfn: Any,
             exp: Mapping[Any, Any], ic: Sequence[str] = (), bc: Sequence[str] = (),
             fc: Sequence[str] = (), oc: Sequence[str] = (),
             tfn: Callable[[Any], str] = lambda k: "_".join(map(str, k))) -> None:
    req = list(keys) + list(ic) + list(bc) + list(fc) + list(oc)
    tbl = _rcsv(sdir / f"{sec}.csv", req, kfn, sec, rec)
    rec.record(sec, "key_set", set(tbl) == set(exp), "row_key_mismatch")
    for k in sorted(set(exp) & set(tbl)):
        row, ev, tag = tbl[k], exp[k], tfn(k)
        for cols, kd in ((ic, "u"), (bc, "b"), (fc, "f")):
            for c in cols:
                v = _pv(row[c], kd)
                if kd == "f":
                    rec.flt(sec, f"{tag}_{c}", v, float(ev[c]))
                else:
                    rec.eq(sec, f"{tag}_{c}", v, ev[c])
        for c in oc:
            if ev[c] is None:
                rec.eq(sec, f"{tag}_{c}", row[c], "")
            else:
                rec.flt(sec, f"{tag}_{c}", _pv(row[c], "f"), float(ev[c]))

def _verify_gate(gate: Mapping[str, Any], primary: str, sreq: bool, all_m: Tuple[str, ...],
                 truth: np.ndarray, cells: Mapping[str, Any], cov: Mapping[Any, Any],
                 cmps: Mapping[Any, Any], n_boot: int, seed: int, rec: Auditor) -> Dict[str, Any]:
    f0, t_fin = cells[all_m[0]], bool(np.all(np.isfinite(truth)))
    t_val = bool(t_fin and np.all(np.isfinite(f0["obs_sd"]))
                 and np.all(f0["obs_sd"] > 0) and not np.any(f0["o_const"]))
    g_met = bool(t_val and cov[(primary, "Ham")]["coverage_met"]
                 and cov[(primary, "Hu")]["coverage_met"])
    for k, v in (("primary", primary), ("coverage_met", g_met), ("advance_authorized", False),
                 ("static_required", sreq), ("n_years", N_YEARS), ("n_seasons", N_SEASONS),
                 ("n_leads", N_LEADS), ("n_cells", N_CELLS)):
        rec.eq("gate", k, gate.get(k), v)
    ok_ms = _is_tl(gate.get("models_scored"), all_m, False)
    rec.record("gate", "models_scored", ok_ms, "mismatch")
    for sub, pairs in (
        ("thresholds", (("min_lead_wins", MIN_WINS[0]), ("min_season_wins", MIN_WINS[1]),
                        ("min_cell_wins", MIN_WINS[2]))),
        ("bootstrap", (("n_draws", n_boot), ("block_length", BLOCK_LEN), ("seed", seed))),
    ):
        blk = gate.get(sub) if isinstance(gate.get(sub), dict) else {}
        for k, v in pairs:
            rec.eq("gate", f"{sub}_{k}", blk.get(k), v)
    bb = gate.get("bootstrap") if isinstance(gate.get("bootstrap"), dict) else {}
    rec.record("gate", "boot_batch_size_valid",
               _is_int(bb.get("batch_size")) and int(bb["batch_size"]) >= 1, "invalid_batch")
    ps: Dict[str, Any] = {}
    for gk, ref in (("primary_vs_ham", "Ham"), ("primary_vs_hu", "Hu")):
        cv, cp, blk = cov[(primary, ref)], cmps[(primary, ref, "2-23")], gate.get(gk)
        if not isinstance(blk, dict):
            rec.record("gate", gk, False, "schema_mismatch")
        else:
            rec.eq("gate", f"{gk}_ref", blk.get("reference"), ref)
            for ck in ("lead_wins", "season_wins", "cell_wins",
                       "global_win", "all_cells_finite", "coverage_met"):
                rec.eq("gate", f"{gk}_{ck}", blk.get(ck), cv[ck])
            _chk_opt(rec, "gate", blk, f"{gk}_", [(k, cp[k]) for k in ("delta_r", "delta_rmse")])
            for jk, lk, hk in CIS:
                arr = blk.get(jk)
                if not isinstance(arr, list) or len(arr) != 2:
                    rec.record("gate", f"{gk}_{jk}", False, "schema_mismatch")
                else:
                    rec.opt_flt("gate", f"{gk}_{jk}_lo", arr[0], _clean(cp[lk]))
                    rec.opt_flt("gate", f"{gk}_{jk}_hi", arr[1], _clean(cp[hk]))
        bo = {bn: {"delta_r": _clean(p["delta_r"]), "delta_rmse": _clean(p["delta_rmse"]),
                   **{jk: [_clean(p[lk]), _clean(p[hk])]
                      for jk, lk, hk in (CIS if bn == "2-23" else CIS[:2])}}
              for bn in ("2-23", "13-23", "19-23") for p in (cmps[(primary, ref, bn)],)}
        ps[f"vs_{ref}"] = {**{k: cv[k] for k in ("coverage_met", "global_win", "lead_wins",
                                                 "season_wins", "cell_wins")}, "bands": bo}
    ig = gate.get("integrity") if isinstance(gate.get("integrity"), dict) else {}
    for k, v in (("dev_truth_verified", True), ("truth_finite", t_fin),
                 ("truth_all_cells_valid", t_val),
                 ("truth_nonfinite_cells", int(np.sum(~f0["o_fin"]))),
                 ("truth_constant_cells", int(np.sum(f0["o_const"])))):
        rec.eq("gate", f"int_{k}", ig.get(k), v)
    im = ig.get("models") if isinstance(ig.get("models"), dict) else {}
    rec.record("gate", "int_model_keys", set(im) == set(all_m), "key_mismatch")
    for m in all_m:
        mb, cm = im.get(m), cells[m]
        if not isinstance(mb, dict):
            rec.record("gate", f"int_{m}", False, "schema_mismatch")
            continue
        for k, v in (("nonfinite_cells", int(np.sum(~cm["p_fin"]))),
                     ("constant_cells", int(np.sum(cm["p_const"]))),
                     ("invalid_r_cells", int(np.sum(~np.isfinite(cm["r"])))),
                     ("invalid_rmse_cells", int(np.sum(~np.isfinite(cm["rmse"]))))):
            rec.eq("gate", f"int_{m}_{k}", mb.get(k), v)
    return ps

def _verify_outputs(root: Path, primary: str, sreq: bool, seeded: Tuple[str, ...],
                    all_m: Tuple[str, ...], truth: Any, smap: Any, emap: Any, wt: Any, ct: Any,
                    smry_m: Optional[Dict[str, Any]], n_boot: int, batch: int, seed: int,
                    rec: Auditor) -> Any:
    sdir = root / "scores"
    _chk_p(sdir, "scores", True)
    cells = {m: _score_cells(emap[m], truth) for m in all_m}
    bands = {m: _agg_bands(cells[m]) for m in all_m}
    leads = {m: {k: np.mean(cells[m][k], axis=0) for k in MCOLS} for m in all_m}
    seasons = {m: {k: np.mean(cells[m][k], axis=1) for k in COBS} for m in all_m}
    sbands = {(m, sid): _agg_bands(_score_cells(smap[m][si], truth))
              for m in seeded for si, sid in enumerate(SEEDS)}
    if smry_m is not None:
        rec.record("metadata", "summary_metrics_keys", set(smry_m) == set(all_m), "key_mismatch")
        ms = (("mean_r", "r", "2-23"), ("mean_rmse", "rmse", "2-23"), ("mean_bias", "bias", "2-23"),
              ("mean_amp_ratio", "sd_ratio", "2-23"), ("long_r", "r", "13-23"),
              ("long_rmse", "rmse", "13-23"))
        for m in all_m:
            blk = smry_m.get(m)
            if not isinstance(blk, dict):
                rec.record("metadata", f"summary_metrics_{m}", False, "schema_mismatch")
            else:
                pairs = [(s, bands[m][bn][b]) for s, b, bn in ms]
                _chk_opt(rec, "metadata", blk, f"sm_{m}_", pairs)
    _chk_tbl(sdir, rec, "cells", ("model", "lead", "season"),
             lambda r: (r["model"], _pv(r["lead"], "u"), _pv(r["season"], "u")),
             {(m, l + 2, s + 1): {c: float(cells[m][c][s, l]) for c in COBS}
              for m in all_m for l in range(N_LEADS) for s in range(N_SEASONS)},
             fc=COBS, tfn=lambda k: f"{k[0]}_L{k[1]}_S{k[2]}")
    for sec, keys, cols, kfn, exp in (
        ("bands", ("model", "band"), MCOLS, lambda r: (r["model"], r["band"]),
         {(m, b): bands[m][b] for m in all_m for b in BAND_NAMES}),
        ("leads", ("model", "lead"), MCOLS, lambda r: (r["model"], _pv(r["lead"], "u")),
         {(m, l + 2): {c: float(leads[m][c][l]) for c in MCOLS}
          for m in all_m for l in range(N_LEADS)}),
        ("seasons", ("model", "season"), COBS, lambda r: (r["model"], _pv(r["season"], "u")),
         {(m, s + 1): {c: float(seasons[m][c][s]) for c in COBS}
          for m in all_m for s in range(N_SEASONS)}),
        ("seeds", ("model", "seed", "band"), MCOLS,
         lambda r: (r["model"], _pv(r["seed"], "u"), r["band"]),
         {(m, sid, b): sbands[(m, sid)][b] for m in seeded for sid in SEEDS for b in BAND_NAMES}),
    ):
        _chk_tbl(sdir, rec, sec, keys, kfn, exp, fc=cols)
    ev_exp = {(m, bn, rg): row for m in all_m
              for (bn, rg), row in _score_events(emap[m], truth, wt, ct).items()}
    _chk_tbl(sdir, rec, "events", ("model", "band", "regime"),
             lambda r: (r["model"], r["band"], r["regime"]), ev_exp,
             ("count", "n_samples", "n_missing_seasons"),
             ("missing_events", "constant_forecast", "constant_obs"), EV_F)
    cov: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in CANDIDATES:
        for ref in REFERENCES:
            cm, cr = cells[m], cells[ref]
            cw = _wsum(cm["r"], cm["rmse"], cr["r"], cr["rmse"])
            lw = _wsum(leads[m]["r"], leads[m]["rmse"], leads[ref]["r"], leads[ref]["rmse"])
            sw = _wsum(seasons[m]["r"], seasons[m]["rmse"],
                       seasons[ref]["r"], seasons[ref]["rmse"])
            gw = bool(_wsum(np.array(bands[m]["2-23"]["r"]), np.array(bands[m]["2-23"]["rmse"]),
                            np.array(bands[ref]["2-23"]["r"]), np.array(bands[ref]["2-23"]["rmse"])))
            afin = bool(np.all(np.isfinite(cm["r"])) and np.all(np.isfinite(cm["rmse"]))
                        and np.all(np.isfinite(cr["r"])) and np.all(np.isfinite(cr["rmse"])))
            met = bool(afin and gw and lw >= MIN_WINS[0]
                       and sw >= MIN_WINS[1] and cw >= MIN_WINS[2])
            cov[(m, ref)] = {"lead_wins": lw, "season_wins": sw, "cell_wins": cw,
                             "global_win": gw, "all_cells_finite": afin, "coverage_met": met}
    _chk_tbl(sdir, rec, "coverage", ("model", "reference"),
             lambda r: (r["model"], r["reference"]), cov,
             ("lead_wins", "season_wins", "cell_wins"), ("global_win", "coverage_met"))
    br, be = _boot_slice(emap, truth, n_boot, batch, seed)
    cmps: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for m, rf in BASE_PAIRS + (STATIC_PAIRS if sreq else ()):
        for bi, bn in enumerate(BAND_NAMES):
            dr, de = br[m][bi] - br[rf][bi], be[m][bi] - be[rf][bi]
            r_lo, r_hi = _pct(dr, (2.5, 97.5))
            e_lo, e_hi = _pct(de, (2.5, 97.5))
            pt = (m == primary) and (rf in REFERENCES) and (bn == "2-23")
            rb_lo, rb_hi = _pct(dr, (0.625, 99.375)) if pt else (None, None)
            eb_lo, eb_hi = _pct(de, (0.625, 99.375)) if pt else (None, None)
            cmps[(m, rf, bn)] = {
                "delta_r": bands[m][bn]["r"] - bands[rf][bn]["r"],
                "delta_rmse": bands[m][bn]["rmse"] - bands[rf][bn]["rmse"],
                "r_lo": r_lo, "r_hi": r_hi, "rmse_lo": e_lo, "rmse_hi": e_hi,
                "is_primary_test": pt, "r_bonf_lo": rb_lo, "r_bonf_hi": rb_hi,
                "rmse_bonf_lo": eb_lo, "rmse_bonf_hi": eb_hi,
            }
    _chk_tbl(sdir, rec, "comparisons", ("model", "reference", "band"),
             lambda r: (r["model"], r["reference"], r["band"]), cmps, bc=("is_primary_test",),
             fc=("delta_r", "delta_rmse", "r_lo", "r_hi", "rmse_lo", "rmse_hi"),
             oc=("r_bonf_lo", "r_bonf_hi", "rmse_bonf_lo", "rmse_bonf_hi"))
    return _verify_gate(_rjson(sdir / "gate.json", "gate"), primary, sreq, all_m,
                        truth, cells, cov, cmps, n_boot, seed, rec)

def run_check(root: Path, *, n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
              batch_size: int = DEFAULT_BATCH, tol: float = DEFAULT_TOL) -> Dict[str, Any]:
    """Run read-only independent score audit and write RUN/review/scores.json."""
    if (not _is_int(n_boot) or n_boot < 1 or not _is_int(seed) or seed < 0
            or not _is_int(batch_size) or batch_size < 1
            or not _is_num(tol) or float(tol) < 0):
        raise ValueError("invalid audit option")
    run_root = Path(root)
    if not run_root.exists() or not run_root.is_dir():
        raise FileNotFoundError("run root directory missing")
    rec, primary, sreq, all_m, ps = Auditor(float(tol)), None, None, (), None
    try:
        primary, sreq, seeded, all_m, sm = _verify_meta(run_root, rec)
        truth, smap, emap, wt, ct = _load_data(run_root, seeded, rec)
        ps = _verify_outputs(run_root, primary, sreq, seeded, all_m, truth, smap, emap,
                             wt, ct, sm, n_boot, batch_size, seed, rec)
    except AuditError as exc:
        rec.record("fatal", "audit", False, str(exc))
    except Exception:
        rec.record("fatal", "audit", False, "unexpected_error")
    payload: Dict[str, Any] = {
        "pass": rec.total > 0 and rec.failed == 0,
        "checks_total": rec.total, "checks_passed": rec.total - rec.failed,
        "checks_failed": rec.failed,
        "max_error": None if rec.nonfinite_error else _clean(rec.max_error),
        "nonfinite_error": rec.nonfinite_error, "tol": _clean(float(tol)),
        "primary": primary, "static_required": sreq, "models": list(all_m),
        "bootstrap": {"method": "explicit_year_index_circular_block", "n_draws": int(n_boot),
                      "block_length": BLOCK_LEN, "seed": int(seed),
                      "batch_size": int(batch_size)},
        "sections": rec.finalized_sections(), "primary_summary": ps, "failures": rec.failures,
    }
    _wjson(run_root / "review" / "scores.json", payload)
    return payload

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -B -m ocean.check_scores")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--tol", type=float, default=DEFAULT_TOL)
    args = p.parse_args(argv)
    try:
        rep = run_check(args.root, n_boot=args.n_boot, seed=args.seed,
                        batch_size=args.batch_size, tol=args.tol)
    except (ValueError, FileNotFoundError, AuditError) as exc:
        print(f"error: {type(exc).__name__}", file=sys.stderr)
        return 2
    return 0 if rep.get("pass") is True else 1

if __name__ == "__main__":
    raise SystemExit(main())
