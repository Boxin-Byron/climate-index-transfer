"""Audit local XRO recharge operator against official XRO v0.1 and run frozen hindcasts."""

import argparse
import csv
import hashlib
import hmac
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OFFICIAL_SHA256 = "d0fac3afa3ae8a1a18e246df9dacf965670bff480dd74338baae4ac20dd631fa"
STATE_NAMES = ("Nino34", "OHCA", "NPMM", "SPMM", "IOBW", "IOD", "SIOD", "NTA", "ATL3", "SASD")
UNMASKED_NLB_ROWS = (1, 2, 3, 4, 6, 7, 8, 9)
TOL_F64, TOL_F32, TINY = 1e-7, 1e-5, 1e-12
METHODS = ("xro", "linear", "ro", "decoupled")
LEAD_BANDS = (("2-6", 2, 6), ("7-12", 7, 12), ("13-18", 13, 18),
              ("19-23", 19, 23), ("13-23", 13, 23), ("2-23", 2, 23))
SODA_DEV_STOP, SODA_EVAL_FIRST, GODAS_EVAL_FIRST, SODA_DEV_MONTHS = 74, 77, 2, 912
QC_HEADER = ("operator", "source", "member", "n_months", "n_origins", "linear_max_diff",
             "nl_max_diff", "coeff_max_diff", "traj_max_diff", "seasonal_max_diff",
             "all_origins_finite", "max_abs_state", "max_abs_nino34", "max_abs_seasonal", "passed")
BANDS_HEADER = ("split", "method", "band", "lead_start", "lead_end", "n_years", "n_cells", "r", "rmse")


def load_official_xro(official_path: Path, expected_sha256: str = OFFICIAL_SHA256) -> Any:
    """Authenticate official XRO v0.1 by SHA256 before executing verified bytes."""
    path = Path(official_path)
    if not path.is_file():
        raise FileNotFoundError(f"Official XRO script not found: {path.name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha256, str) or not hmac.compare_digest(digest, expected_sha256):
        raise ValueError(f"SHA256 mismatch for {path.name}: got {digest}")
    spec = importlib.util.spec_from_file_location("_official_xro_v01", str(path))
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to build module spec for {path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        exec(compile(raw, str(path), "exec"), mod.__dict__)
    finally:
        sys.modules.pop(spec.name, None)
    if not hasattr(mod, "XRO"):
        raise ValueError(f"Module {path.name} does not expose XRO")
    return mod


def build_official_operator(lib: Any) -> Any:
    """Build official XRO(ncycle=12, ac_order=2) with xarray 0.20.1 finite-only patch."""
    import numpy as np
    op = lib.XRO(ncycle=12, ac_order=2)
    old = op._preprocess
    def finite_only(X: Any, Y: Any, time: Any = None, is_remove_nan: bool = True) -> Any:
        for name, obj in (("X", X), ("Y", Y)):
            if obj is None:
                raise ValueError(f"Missing input {name}")
            for k, v in (obj.data_vars.items() if hasattr(obj, "data_vars") else ((name, obj),)):
                raw = v.values if hasattr(v, "values") and not callable(v.values) else v
                if not np.all(np.isfinite(np.asarray(raw, dtype=np.float64))):
                    raise ValueError(f"Non-finite values in {k}")
        return old(X, Y, time, False)
    op._preprocess = finite_only
    return op


def fit_official(op: Any, series: Any) -> Tuple[Any, Any, float]:
    """Fit official XRO v0.1 on (T, 10) series and map coefficients to (12, 10, 13)."""
    import numpy as np
    import xarray as xr
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 10:
        raise ValueError(f"Expected series shape (T, 10), got {arr.shape}")
    inp = xr.Dataset({v: ("time", arr[:, j].copy()) for j, v in enumerate(STATE_NAMES)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = op.fit_matrix(inp, maskb=["Nino34", "IOD"], n_th=1)
    lac, nlb, nlth = (np.asarray(getattr(fit, k).values, float) for k in ("Lac", "NLb_Lac", "NLth_Lac"))
    if (lac.shape, nlb.shape, nlth.shape) != ((10, 10, 12), (10, 12), (1, 12)) or not all(
            np.all(np.isfinite(a)) for a in (lac, nlb, nlth)):
        raise ValueError("Invalid or non-finite official XRO fit outputs")
    off = np.zeros((12, 10, 13), dtype=np.float64)
    off[:, :, :10] = np.transpose(lac, (2, 0, 1))
    off[:, 0, 10], off[:, 0, 11], off[:, 5, 12] = nlb[0], nlth[0], nlb[5]
    return fit, off, float(np.max(np.abs(nlb[list(UNMASKED_NLB_ROWS), :])))


def compare_official_local(op: Any, series: Any, *, strict: bool = True) -> Tuple[Any, Dict[str, Any]]:
    """Compare local models.recharge fit and 12-origin forecasts against official XRO v0.1."""
    import numpy as np
    from models.recharge import fit_operator, forecast, seasonal
    arr = np.asarray(series, dtype=np.float64)
    if arr.shape[0] < 12:
        raise ValueError(f"Series must have at least 12 months, got {arr.shape[0]}")
    fit, off_c, unmasked = fit_official(op, arr)
    off_traj = np.empty((12, 24, 10), dtype=np.float64)
    for m in range(12):
        res = op._integration_forecast(fit, arr[m].copy(), m, n_month=24, ncopy=1, noise_type="zero")
        raw = np.asarray(res.values if hasattr(res, "values") else res, dtype=np.float64)
        if (raw.shape != (10, 25, 1) or not np.all(np.isfinite(raw))
                or float(np.max(np.abs(raw[:, 0, 0] - arr[m]))) > TOL_F64):
            raise ValueError(f"Invalid official forecast or init mismatch for month {m}")
        off_traj[m] = raw[:, 1:, 0].T
    off_seas = (off_traj[:, :-2, 0] + off_traj[:, 1:-1, 0] + off_traj[:, 2:, 0]) / 3.0
    our_c = fit_operator(arr, variant="xro")
    our_traj = forecast(our_c, arr[:12], np.arange(12, dtype=np.int64))
    lin_d = float(np.max(np.abs(our_c[:, :, :10] - off_c[:, :, :10])))
    nl_d = max(float(np.max(np.abs(our_c[:, :, 10:] - off_c[:, :, 10:]))), unmasked)
    coeff_d, traj_d = max(lin_d, nl_d), float(np.max(np.abs(our_traj - off_traj)))
    seas_d = float(np.max(np.abs(seasonal(our_traj).astype(np.float64) - off_seas)))
    passed = coeff_d <= TOL_F64 and traj_d <= TOL_F64 and seas_d <= TOL_F32
    stats = dict(zip(QC_HEADER[5:10] + ("unmasked_nlb_max", "passed"),
                     (lin_d, nl_d, coeff_d, traj_d, seas_d, unmasked, passed)))
    if strict and not passed:
        raise ValueError(f"Tolerance fail: coeff={coeff_d:.3e}, traj={traj_d:.3e}, seas={seas_d:.3e}")
    return our_c, stats


def decouple_operator(xro_coeff: Any) -> Any:
    """Zero bidirectional linear ENSO <-> other-basin blocks without refitting."""
    import numpy as np
    dec = np.array(xro_coeff, dtype=np.float64, copy=True)
    if dec.shape != (12, 10, 13):
        raise ValueError(f"Expected xro_coeff shape (12, 10, 13), got {dec.shape}")
    dec[:, :2, 2:10], dec[:, 2:10, :2] = 0.0, 0.0
    return dec


def fit_four_operators(train_series: Any) -> Dict[str, Any]:
    """Fit xro, linear, ro strictly on train_series and derive decoupled from xro."""
    from models.recharge import fit_operator
    xro = fit_operator(train_series, variant="xro")
    return {"xro": xro, "linear": fit_operator(train_series, variant="linear"),
            "ro": fit_operator(train_series, variant="ro"), "decoupled": decouple_operator(xro)}


def hindcast_window(ops: Dict[str, Any], states: Any, labels: Any, first: int, stop: int,
                    *, min_origin: Optional[int] = None) -> Dict[str, Any]:
    """Run frozen 4-method hindcasts over target rows [first, stop) into [22, 12, n_years]."""
    import numpy as np
    from models.recharge import forecast, seasonal
    from scripts.horizon_data import issue_index
    s_arr, l_arr = np.asarray(states), np.asarray(labels)
    n_rows = int(l_arr.shape[1]) if l_arr.ndim == 3 else -1
    if l_arr.shape != (1, n_rows, 12) or s_arr.shape != (1, 12 * n_rows + 24, 10):
        raise ValueError(f"Invalid shapes: states={s_arr.shape}, labels={l_arr.shape}")
    member, origin, row, month, valid = issue_index(1, n_rows, first, stop)
    if min_origin is not None and int(origin.min()) < min_origin:
        raise ValueError(f"Causal violation: earliest origin {int(origin.min())} < {min_origin}")
    shape, (i_idx, l_idx) = (22, 12, stop - first), np.nonzero(valid)
    t_row, t_mon = row[i_idx, l_idx] - first, month[i_idx, l_idx]
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, (l_idx, t_mon, t_row), 1)
    if not np.all(counts == 1):
        raise ValueError("Issue-to-grid mapping is not a bijection")
    truth = np.empty(shape, dtype=np.float32)
    truth[l_idx, t_mon, t_row] = l_arr[0, row[i_idx, l_idx], t_mon].astype(np.float32)
    exp = np.broadcast_to(l_arr[0, first:stop].T[None, :, :].astype(np.float32), shape)
    if not np.array_equal(truth, exp) or not np.all(np.isfinite(truth)):
        raise ValueError("Scattered truth mismatch or non-finite values")
    if any(m not in ops for m in METHODS):
        raise ValueError(f"ops must contain all methods {METHODS}")
    out, init_s = {"truth": truth}, s_arr[member, origin]
    for name in METHODS:
        grid = np.empty(shape, dtype=np.float32)
        grid[l_idx, t_mon, t_row] = seasonal(forecast(ops[name], init_s, origin))[i_idx, l_idx]
        if not np.all(np.isfinite(grid)):
            raise ValueError(f"Non-finite hindcast values for method {name!r}")
        out[name] = grid
    return out


def score_bands(split: str, arrays: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compute equal-weight lead-band mean Pearson r and RMSE matching scripts/score_grid.py."""
    import numpy as np
    truth = np.asarray(arrays["truth"], dtype=np.float64)
    if (truth.ndim != 3 or truth.shape[:2] != (22, 12) or truth.shape[2] < 2
            or not np.all(np.isfinite(truth))):
        raise ValueError(f"Invalid or non-finite truth array for {split}: {truth.shape}")
    td = truth - truth.mean(axis=-1, keepdims=True)
    st = np.sqrt((td * td).mean(axis=-1))
    if np.any(st <= TINY):
        raise ValueError("zero-variance truth")
    rows: List[Dict[str, Any]] = []
    for method in METHODS:
        pred = np.asarray(arrays[method], dtype=np.float64)
        if pred.shape != truth.shape or not np.all(np.isfinite(pred)):
            raise ValueError(f"Invalid prediction array for {split}/{method}")
        pd = pred - pred.mean(axis=-1, keepdims=True)
        sp = np.sqrt((pd * pd).mean(axis=-1))
        with np.errstate(invalid="ignore", divide="ignore"):
            r_cell = np.where(sp > TINY, (pd * td).mean(axis=-1) / (sp * st), np.nan)
        rmse_cell = np.sqrt(((pred - truth) ** 2).mean(axis=-1))
        for band, lo, hi in LEAD_BANDS:
            sl = slice(lo - 2, hi - 1)
            rows.append(dict(zip(BANDS_HEADER, (
                split, method, band, lo, hi, int(truth.shape[2]), (hi - lo + 1) * 12,
                float(np.mean(r_cell[sl])), float(np.mean(rmse_cell[sl])),
            ))))
    return rows


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Dict[str, Any]],
               fmts: Dict[str, str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows([[("" if math.isnan(r[c]) else format(float(r[c]), fmts[c]))
                      if c in fmts else r[c] for c in header] for r in rows])


def run_audit(data_dir: Path, official_path: Path, out_dir: Path, *, load_source_fn: Any = None,
              official_lib: Any = None, soda_dev_stop: int = SODA_DEV_STOP,
              soda_eval_first: int = SODA_EVAL_FIRST, godas_eval_first: int = GODAS_EVAL_FIRST
              ) -> Dict[str, Any]:
    """Execute Part 1 (23-operator QC) and Part 2 (frozen SODA dev & GODAS hindcasts)."""
    import numpy as np
    from models.recharge import forecast, seasonal
    from scripts.horizon_data import issue_index, load_source
    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Output directory already exists: {out_path.name}")
    lib = load_official_xro(official_path, OFFICIAL_SHA256) if official_lib is None else official_lib
    loader = load_source if load_source_fn is None else load_source_fn
    op = build_official_operator(lib)
    _, cmip_l, cmip_s = loader(Path(data_dir), "CMIP5")
    _, soda_l, soda_s = loader(Path(data_dir), "SODA")
    cmip_n, soda_n, dev_m = int(cmip_l.shape[1]), int(soda_l.shape[1]), 12 * soda_dev_stop + 24
    if (cmip_s.shape != (cmip_l.shape[0], 12 * cmip_n + 24, 10)
            or soda_s.shape != (1, 12 * soda_n + 24, 10)
            or not (0 < soda_dev_stop < soda_eval_first < soda_n)):
        raise ValueError("Invalid CMIP5/SODA shapes or split boundaries")
    cmip_orig = issue_index(1, cmip_n, 0, cmip_n)[1]
    specs = [(f"cmip5_m{m:02d}", "CMIP5", m, cmip_s[m], cmip_orig) for m in range(cmip_s.shape[0])]
    specs += [("soda_dev", "SODA", 0, soda_s[0, :dev_m], issue_index(1, soda_n, 0, soda_dev_stop)[1]),
              ("soda_full", "SODA", 0, soda_s[0], issue_index(1, soda_n, 0, soda_n)[1])]
    qc_rows: List[Dict[str, Any]] = []
    for name, src, idx, series, origins in specs:
        s64 = np.asarray(series, dtype=np.float64)
        if origins.size == 0 or int(origins.min()) < 0 or int(origins.max()) >= s64.shape[0]:
            raise ValueError(f"Origins out of bounds for {name}")
        coeff, st = compare_official_local(op, s64, strict=False)
        fin, mx = False, (math.nan, math.nan, math.nan)
        try:
            traj = forecast(coeff, s64[origins], origins)
            seas = seasonal(traj)
            if np.all(np.isfinite(traj)) and np.all(np.isfinite(seas)):
                fin = True
                mx = tuple(float(np.max(np.abs(a))) for a in (traj, traj[:, :, 0], seas))
        except ValueError:
            pass
        qc_rows.append(dict(zip(QC_HEADER, (
            name, src, idx, len(s64), len(origins), *[st[k] for k in QC_HEADER[5:10]],
            fin, mx[0], mx[1], mx[2], bool(st["passed"] and fin),
        ))))
    out_path.mkdir(parents=True, exist_ok=False)
    _write_csv(out_path / "qc.csv", QC_HEADER, qc_rows,
               {**{k: ".6e" for k in QC_HEADER[5:10]}, **{k: ".6f" for k in QC_HEADER[11:14]}})
    if any(not r["passed"] for r in qc_rows):
        raise ValueError("QC failed: " + ", ".join(r["operator"] for r in qc_rows if not r["passed"]))
    dev_arr = hindcast_window(fit_four_operators(soda_s[0, :dev_m]), soda_s, soda_l,
                              soda_eval_first, soda_n, min_origin=dev_m)
    full_ops = fit_four_operators(soda_s[0])
    _, godas_l, godas_s = loader(Path(data_dir), "GODAS")
    godas_arr = hindcast_window(full_ops, godas_s, godas_l, godas_eval_first, int(godas_l.shape[1]))
    for fn, arrs in (("dev.npz", dev_arr), ("godas.npz", godas_arr)):
        with (out_path / fn).open("xb") as fh:
            np.savez(fh, **{k: np.asarray(arrs[k], dtype=np.float32) for k in ("truth",) + METHODS})
    bands = score_bands("dev", dev_arr) + score_bands("godas", godas_arr)
    _write_csv(out_path / "bands.csv", BANDS_HEADER, bands, {"r": ".8f", "rmse": ".8f"})
    return {"qc": qc_rows, "bands": bands, "out_dir": out_path}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Audit XRO recharge operator and frozen hindcasts.")
    for f, d in (("--data", "data"), ("--official", "data/external/XRO-d994524.py"),
                 ("--out", "runs/xro-alone-v1")):
        ap.add_argument(f, type=Path, default=Path(d))
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_parser().parse_args(argv)
    run_audit(a.data, a.official, a.out)


if __name__ == "__main__":
    main()
