"""Unit and integration tests for ocean.check_scores (independent synthetic fixtures)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    check_scores = None  # type: ignore[assignment]
else:
    from ocean import check_scores

N_YEARS, N_SEASONS, N_LEADS, DEV_YEARS = 34, 12, 22, 23
N_CELLS = N_SEASONS * N_LEADS
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
CANDIDATES: Tuple[str, ...] = ("A", "B", "C")
BASE_SEEDED: Tuple[str, ...] = ("A", "B", "C", "Hu")
REFERENCES: Tuple[str, ...] = ("Ham", "Hu")
BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-23", 2, 23), ("2-6", 2, 6), ("7-12", 7, 12),
    ("13-18", 13, 18), ("19-23", 19, 23), ("13-23", 13, 23),
)
REGIMES: Tuple[str, ...] = ("warm", "cold", "non_extreme")
BASE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("A", "Ham"), ("A", "Hu"), ("A", "C"), ("B", "Ham"), ("B", "Hu"), ("B", "C"), ("B", "A"),
    ("C", "Ham"), ("C", "Hu"), ("Hu", "Ham"),
)
STATIC_PAIRS: Tuple[Tuple[str, str], ...] = (("B", "S"), ("S", "Ham"), ("S", "Hu"), ("S", "C"))
DEFAULT_SEED = 20261226
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_tree(root: Path) -> Dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _fmt(val: float) -> str:
    v = float(val)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0.0 else "-inf"
    return repr(0.0 if v == 0.0 else v)


def _jnum(val: float) -> Optional[float]:
    v = float(val)
    if not math.isfinite(v):
        return None
    return 0.0 if v == 0.0 else v


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _update_csv_rows(
    path: Path,
    predicate: Callable[[Dict[str, str]], bool],
    mutate: Callable[[Dict[str, str]], None],
) -> int:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rdr = csv.DictReader(fh)
        fields = list(rdr.fieldnames or ())
        rows = list(rdr)
    changed = 0
    for row in rows:
        if predicate(row):
            mutate(row)
            changed += 1
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return changed


def _ref_const_1d(v: Any) -> bool:
    if v.size == 0:
        return False
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi == lo:
        return True
    sc = max(abs(lo), abs(hi))
    u = v / sc
    d = u - float(np.mean(u))
    tol = 64.0 * float(np.finfo(np.float64).eps)
    return float(np.mean(d * d)) <= tol * tol


def _ref_pearson(x: Any, y: Any) -> float:
    if x.size < 2 or _ref_const_1d(x) or _ref_const_1d(y):
        return float("nan")
    sx = max(abs(float(np.min(x))), abs(float(np.max(x))))
    sy = max(abs(float(np.min(y))), abs(float(np.max(y))))
    ux, uy = x / sx, y / sy
    dx, dy = ux - float(np.mean(ux)), uy - float(np.mean(uy))
    den_x = math.sqrt(float(np.mean(dx * dx)))
    den_y = math.sqrt(float(np.mean(dy * dy)))
    if den_x <= 0.0 or den_y <= 0.0:
        return float("nan")
    return float(min(1.0, max(-1.0, float(np.mean(dx * dy)) / (den_x * den_y))))


def _ref_cells(pred: Any, obs: Any) -> Dict[str, Any]:
    shape = (N_SEASONS, N_LEADS)
    out = {k: np.full(shape, np.nan, dtype=np.float64) for k in ("r", "rmse", "bias", "sd_ratio", "obs_sd", "nrmse")}
    p_fin = np.all(np.isfinite(pred), axis=0)
    o_fin = np.all(np.isfinite(obs), axis=0)
    p_const = np.zeros(shape, dtype=bool)
    o_const = np.zeros(shape, dtype=bool)
    for s in range(N_SEASONS):
        for l in range(N_LEADS):
            if o_fin[s, l]:
                ov = obs[:, s, l]
                oc = _ref_const_1d(ov)
                o_const[s, l] = oc
                if oc:
                    osd = 0.0
                else:
                    osc = max(abs(float(np.min(ov))), abs(float(np.max(ov))))
                    ou = ov / osc
                    osd = math.sqrt(float(np.mean((ou - float(np.mean(ou))) ** 2))) * osc
                out["obs_sd"][s, l] = osd
            if p_fin[s, l]:
                pv = pred[:, s, l]
                pc = _ref_const_1d(pv)
                p_const[s, l] = pc
            if not (p_fin[s, l] and o_fin[s, l]):
                continue
            pv, ov = pred[:, s, l], obs[:, s, l]
            df = pv - ov
            out["bias"][s, l] = float(np.mean(df))
            rmse = math.sqrt(float(np.mean(df * df)))
            out["rmse"][s, l] = rmse
            if not o_const[s, l]:
                osd = out["obs_sd"][s, l]
                if p_const[s, l]:
                    psd = 0.0
                else:
                    psc = max(abs(float(np.min(pv))), abs(float(np.max(pv))))
                    pu = pv / psc
                    psd = math.sqrt(float(np.mean((pu - float(np.mean(pu))) ** 2))) * psc
                out["sd_ratio"][s, l] = psd / osd
                out["nrmse"][s, l] = rmse / osd
                if not p_const[s, l]:
                    out["r"][s, l] = _ref_pearson(pv, ov)
    out.update(p_fin=p_fin, o_fin=o_fin, p_const=p_const, o_const=o_const)
    return out


def _ref_bands(cm: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    res: Dict[str, Dict[str, float]] = {}
    for bn, lo, hi in BANDS:
        sl = slice(lo - 2, hi - 1)
        res[bn] = {k: float(np.mean(cm[k][:, sl])) for k in ("r", "rmse", "bias", "sd_ratio", "nrmse")}
    return res


def _ref_boot(ens: Dict[str, Any], obs: Any, n_boot: int, seed: int, block_len: int = 3) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    n_blk = (N_YEARS + block_len - 1) // block_len
    starts = np.random.default_rng(seed).integers(0, N_YEARS, size=(n_boot, n_blk))
    idx = np.empty((n_boot, n_blk * block_len), dtype=np.int64)
    for off in range(block_len):
        idx[:, off::block_len] = (starts + off) % N_YEARS
    idx = idx[:, :N_YEARS]
    br = {m: np.empty((len(BANDS), n_boot), dtype=np.float64) for m in ens}
    be = {m: np.empty((len(BANDS), n_boot), dtype=np.float64) for m in ens}
    for d in range(n_boot):
        ys = idx[d]
        od = obs[ys]
        for m, arr in ens.items():
            cm = _ref_cells(arr[ys], od)
            # Keep cells invalid if original series contained non-finite entries.
            orig_ok = np.all(np.isfinite(obs), axis=0) & np.all(np.isfinite(arr), axis=0)
            r_mat = np.where(orig_ok, cm["r"], np.nan)
            e_mat = np.where(orig_ok, cm["rmse"], np.nan)
            for bi, (_, lo, hi) in enumerate(BANDS):
                sl = slice(lo - 2, hi - 1)
                br[m][bi, d] = float(np.mean(r_mat[:, sl]))
                be[m][bi, d] = float(np.mean(e_mat[:, sl]))
    return br, be


def _ref_pct(vals: Any, qs: Tuple[float, float]) -> Tuple[float, float]:
    if not bool(np.all(np.isfinite(vals))):
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, qs)
    return float(lo), float(hi)


def _ref_events(pred: Any, obs: Any, warm: Any, cold: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    of = np.isfinite(obs)
    masks = {
        "warm": of & (obs >= warm[None, :, None]),
        "cold": of & (obs <= cold[None, :, None]),
        "non_extreme": of & (obs > cold[None, :, None]) & (obs < warm[None, :, None]),
    }
    for bn, lo, hi in BANDS:
        sl = slice(lo - 2, hi - 1)
        pb, ob = pred[:, :, sl], obs[:, :, sl]
        nl = pb.shape[2]
        ob_fin = bool(np.all(np.isfinite(ob)))
        for rg in REGIMES:
            mb = masks[rg][:, :, sl]
            ys = np.any(mb, axis=2)
            cnt, nsamp = int(np.sum(ys)), int(np.sum(mb))
            miss_s = int(np.sum(np.sum(ys, axis=0) == 0))
            item: Dict[str, Any] = {
                "band": bn, "regime": rg, "count": cnt, "n_samples": nsamp,
                "missing_events": nsamp == 0, "n_missing_seasons": miss_s,
                "constant_forecast": False, "constant_obs": False,
                "mean_forecast": float("nan"), "mean_obs": float("nan"),
                "obs_amplitude": float("nan"), "pred_amplitude": float("nan"),
                "bias": float("nan"), "mae": float("nan"), "rmse": float("nan"),
                "r": float("nan"), "cell_r": float("nan"), "cell_rmse": float("nan"),
            }
            if nsamp > 0 and ob_fin:
                ps, os_ = pb[mb], ob[mb]
                item["constant_obs"] = _ref_const_1d(os_)
                item["mean_obs"] = float(np.mean(os_))
                item["obs_amplitude"] = float(np.mean(np.abs(os_)))
                if bool(np.all(np.isfinite(ps))):
                    df = ps - os_
                    item["constant_forecast"] = _ref_const_1d(ps)
                    item["mean_forecast"] = float(np.mean(ps))
                    item["pred_amplitude"] = float(np.mean(np.abs(ps)))
                    item["bias"] = float(np.mean(df))
                    item["mae"] = float(np.mean(np.abs(df)))
                    item["rmse"] = math.sqrt(float(np.mean(df * df)))
                    item["r"] = _ref_pearson(ps, os_)
                cr = np.full((N_SEASONS, nl), np.nan)
                ce = np.full((N_SEASONS, nl), np.nan)
                for si in range(N_SEASONS):
                    for li in range(nl):
                        mc = mb[:, si, li]
                        nc = int(np.sum(mc))
                        if nc >= 1 and bool(np.all(np.isfinite(pb[mc, si, li]))):
                            pc, oc = pb[mc, si, li], ob[mc, si, li]
                            ce[si, li] = math.sqrt(float(np.mean((pc - oc) ** 2)))
                            if nc >= 2:
                                cr[si, li] = _ref_pearson(pc, oc)
                item["cell_r"] = float(np.mean(cr))
                item["cell_rmse"] = float(np.mean(ce))
            rows.append(item)
    return rows


def _make_standard_cubes(seed: int = 11) -> Tuple[Any, Any, Dict[str, Any], Any]:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((N_YEARS, N_SEASONS)) * np.linspace(0.7, 1.3, N_SEASONS)[None, :]
    truth = np.broadcast_to(base[:, :, None], (N_YEARS, N_SEASONS, N_LEADS)).astype(np.float64).copy()
    t_mu = np.mean(truth, axis=0)
    t_sd = np.sqrt(np.mean((truth - t_mu[None, :, :]) ** 2, axis=0))
    u = (truth - t_mu[None, :, :]) / t_sd[None, :, :]
    raw = rng.standard_normal((N_YEARS, N_SEASONS, N_LEADS))
    raw = raw - np.mean(raw, axis=0, keepdims=True)
    orth = raw - np.mean(raw * u, axis=0, keepdims=True) * u
    orth = orth / np.sqrt(np.mean(orth * orth, axis=0, keepdims=True))

    def _from_alpha(a: float) -> Any:
        return t_mu[None, :, :] + t_sd[None, :, :] * (a * u + math.sqrt(1.0 - a * a) * orth)

    ham = _from_alpha(0.45)
    hu = _from_alpha(0.55)
    ens_a = _from_alpha(0.62)
    ens_b = _from_alpha(0.82)
    ens_c = _from_alpha(0.70)
    ens_s = _from_alpha(0.66)

    def _spread5(ens_arr: Any, scale: float, s: int) -> Any:
        p = np.random.default_rng(s).standard_normal((5,) + ens_arr.shape) * scale
        p = p - np.mean(p, axis=0, keepdims=True)
        return ens_arr[None, :, :, :] + p

    seeded = {
        "A": _spread5(ens_a, 0.25, 1),
        "B": _spread5(ens_b, 0.45, 2),
        "C": _spread5(ens_c, 0.25, 3),
        "Hu": _spread5(hu, 0.20, 4),
        "S": _spread5(ens_s, 0.20, 5),
    }
    dev_base = np.random.default_rng(99).standard_normal((DEV_YEARS, N_SEASONS)) * 0.6
    dev_truth = np.broadcast_to(dev_base[:, :, None], (DEV_YEARS, N_SEASONS, N_LEADS)).astype(np.float64).copy()
    return truth, ham, seeded, dev_truth


def _build_run(
    root: Path,
    *,
    truth: Any,
    ham: Any,
    seeded_all: Dict[str, Any],
    dev_truth: Any,
    primary: str = "B",
    static_required: bool = False,
    n_boot: int = 80,
    seed: int = DEFAULT_SEED,
    boot_block_len: int = 3,
    include_metrics: bool = True,
) -> Dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    seeded_names = list(BASE_SEEDED) + (["S"] if static_required else [])
    all_names = seeded_names + ["Ham"]
    seeded = {m: seeded_all[m] for m in seeded_names}
    ens = {m: np.where(np.all(v == v[0:1], axis=0), v[0], np.mean(v, axis=0)) for m, v in seeded.items()}
    ens["Ham"] = ham

    (root / "dev_summary.csv").write_text("model,epoch,step,mean_seed_rmse\nB,4,24,0.5\n", encoding="utf-8")
    sel_obj = {"primary": primary, "static_required": static_required, "models": seeded_names}
    (root / "selection.json").write_text(json.dumps(sel_obj, indent=2) + "\n", encoding="utf-8")
    sel_sha = _sha256_file(root / "selection.json")
    ds_sha = _sha256_file(root / "dev_summary.csv")
    frz_obj = {
        "version": 1,
        "primary": primary,
        "static_required": static_required,
        "models": seeded_names,
        "seeds": list(SEEDS),
        "selection": {"path": "selection.json", "sha256": sel_sha},
        "dev_summary": {"path": "dev_summary.csv", "sha256": ds_sha},
        "chosen": {m: {"epoch": 4, "step": 24, "rmse": 0.5} for m in seeded_names},
        "refit": {m: {str(s): {"epoch": 4, "step": 24} for s in SEEDS} for m in seeded_names},
        "code": {"ocean/data.py": "a" * 64},
    }
    (root / "freeze.json").write_text(json.dumps(frz_obj, indent=2) + "\n", encoding="utf-8")

    for m in seeded_names:
        for s in SEEDS:
            d = root / "dev" / m / str(s)
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / "dev.npz", truth=dev_truth)

    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, Any] = {"truth": truth, "Ham": ham}
    arrays.update(seeded)
    np.savez(eval_dir / "predictions.npz", **arrays)

    cells = {m: _ref_cells(ens[m], truth) for m in all_names}
    bands = {m: _ref_bands(cells[m]) for m in all_names}
    leads = {m: {k: np.mean(cells[m][k], axis=0) for k in ("r", "rmse", "bias", "sd_ratio", "nrmse")} for m in all_names}
    seasons = {m: {k: np.mean(cells[m][k], axis=1) for k in ("r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd")} for m in all_names}

    shapes = {"truth": list(truth.shape), "Ham": list(ham.shape)}
    shapes.update({m: list(seeded[m].shape) for m in seeded_names})
    summary: Dict[str, Any] = {
        "freeze_path": "freeze.json",
        "freeze_sha256": _sha256_file(root / "freeze.json"),
        "predictions_path": "eval/predictions.npz",
        "predictions_sha256": _sha256_file(eval_dir / "predictions.npz"),
        "primary": primary,
        "static_required": static_required,
        "models": seeded_names,
        "seeds": list(SEEDS),
        "shapes": shapes,
        "ham_check": {"passed": True, "max_abs_diff": 0.0},
    }
    if include_metrics:
        summary["metrics"] = {
            m: {
                "mean_r": _jnum(bands[m]["2-23"]["r"]),
                "mean_rmse": _jnum(bands[m]["2-23"]["rmse"]),
                "mean_bias": _jnum(bands[m]["2-23"]["bias"]),
                "mean_amp_ratio": _jnum(bands[m]["2-23"]["sd_ratio"]),
                "long_r": _jnum(bands[m]["13-23"]["r"]),
                "long_rmse": _jnum(bands[m]["13-23"]["rmse"]),
            }
            for m in all_names
        }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    sdir = root / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        sdir / "cells.csv",
        ("model", "lead", "season", "r", "rmse", "bias", "sd_ratio", "obs_sd", "nrmse"),
        [
            [m, str(l + 2), str(s + 1)] + [_fmt(cells[m][c][s, l]) for c in ("r", "rmse", "bias", "sd_ratio", "obs_sd", "nrmse")]
            for m in all_names for l in range(N_LEADS) for s in range(N_SEASONS)
        ],
    )
    _write_csv(
        sdir / "bands.csv",
        ("model", "band", "r", "rmse", "bias", "sd_ratio", "nrmse"),
        [[m, bn] + [_fmt(bands[m][bn][c]) for c in ("r", "rmse", "bias", "sd_ratio", "nrmse")] for m in all_names for bn, _, _ in BANDS],
    )
    _write_csv(
        sdir / "leads.csv",
        ("model", "lead", "r", "rmse", "bias", "sd_ratio", "nrmse"),
        [[m, str(l + 2)] + [_fmt(leads[m][c][l]) for c in ("r", "rmse", "bias", "sd_ratio", "nrmse")] for m in all_names for l in range(N_LEADS)],
    )
    _write_csv(
        sdir / "seasons.csv",
        ("model", "season", "r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd"),
        [[m, str(s + 1)] + [_fmt(seasons[m][c][s]) for c in ("r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd")] for m in all_names for s in range(N_SEASONS)],
    )
    seed_rows: List[List[str]] = []
    for m in seeded_names:
        for si, sid in enumerate(SEEDS):
            sb = _ref_bands(_ref_cells(seeded[m][si], truth))
            for bn, _, _ in BANDS:
                seed_rows.append([m, str(sid), bn] + [_fmt(sb[bn][c]) for c in ("r", "rmse", "bias", "sd_ratio", "nrmse")])
    _write_csv(sdir / "seeds.csv", ("model", "seed", "band", "r", "rmse", "bias", "sd_ratio", "nrmse"), seed_rows)

    d0 = dev_truth[:, :, 0]
    dmu = np.mean(d0, axis=0)
    dsd = np.sqrt(np.mean((d0 - dmu[None, :]) ** 2, axis=0))
    warm, cold = dmu + 1.5 * dsd, dmu - 1.5 * dsd
    ev_cols = (
        "model", "band", "regime", "count", "n_samples", "missing_events", "n_missing_seasons",
        "constant_forecast", "constant_obs", "mean_forecast", "mean_obs", "obs_amplitude",
        "pred_amplitude", "bias", "mae", "rmse", "r", "cell_r", "cell_rmse",
    )
    ev_rows: List[List[str]] = []
    for m in all_names:
        for er in _ref_events(ens[m], truth, warm, cold):
            ev_rows.append([
                m, er["band"], er["regime"], str(er["count"]), str(er["n_samples"]),
                str(er["missing_events"]), str(er["n_missing_seasons"]),
                str(er["constant_forecast"]), str(er["constant_obs"]),
                _fmt(er["mean_forecast"]), _fmt(er["mean_obs"]), _fmt(er["obs_amplitude"]),
                _fmt(er["pred_amplitude"]), _fmt(er["bias"]), _fmt(er["mae"]),
                _fmt(er["rmse"]), _fmt(er["r"]), _fmt(er["cell_r"]), _fmt(er["cell_rmse"]),
            ])
    _write_csv(sdir / "events.csv", ev_cols, ev_rows)

    def _win(rm: float, em: float, rr: float, er: float) -> bool:
        return math.isfinite(rm) and math.isfinite(em) and math.isfinite(rr) and math.isfinite(er) and rm > rr and em < er

    cov_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    cov_rows: List[List[str]] = []
    for m in CANDIDATES:
        for ref in REFERENCES:
            cm, cr, lm, lr, sm, sr = cells[m], cells[ref], leads[m], leads[ref], seasons[m], seasons[ref]
            cw = sum(_win(float(cm["r"][s, l]), float(cm["rmse"][s, l]), float(cr["r"][s, l]), float(cr["rmse"][s, l])) for s in range(N_SEASONS) for l in range(N_LEADS))
            lw = sum(_win(float(lm["r"][l]), float(lm["rmse"][l]), float(lr["r"][l]), float(lr["rmse"][l])) for l in range(N_LEADS))
            sw = sum(_win(float(sm["r"][s]), float(sm["rmse"][s]), float(sr["r"][s]), float(sr["rmse"][s])) for s in range(N_SEASONS))
            gw = _win(bands[m]["2-23"]["r"], bands[m]["2-23"]["rmse"], bands[ref]["2-23"]["r"], bands[ref]["2-23"]["rmse"])
            afin = bool(np.all(np.isfinite(cm["r"])) and np.all(np.isfinite(cm["rmse"])) and np.all(np.isfinite(cr["r"])) and np.all(np.isfinite(cr["rmse"])))
            met = bool(afin and gw and lw >= 20 and sw >= 11 and cw >= 212)
            cov_map[(m, ref)] = {"lead_wins": lw, "season_wins": sw, "cell_wins": cw, "global_win": gw, "all_cells_finite": afin, "coverage_met": met}
            cov_rows.append([m, ref, str(lw), str(sw), str(cw), str(gw), str(met)])
    _write_csv(sdir / "coverage.csv", ("model", "reference", "lead_wins", "season_wins", "cell_wins", "global_win", "coverage_met"), cov_rows)

    br, be = _ref_boot(ens, truth, n_boot, seed, block_len=boot_block_len)
    pairs = BASE_PAIRS + (STATIC_PAIRS if static_required else ())
    cmp_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    cmp_rows: List[List[str]] = []
    for m, rf in pairs:
        for bi, (bn, _, _) in enumerate(BANDS):
            dr = bands[m][bn]["r"] - bands[rf][bn]["r"]
            de = bands[m][bn]["rmse"] - bands[rf][bn]["rmse"]
            r_lo, r_hi = _ref_pct(br[m][bi] - br[rf][bi], (2.5, 97.5))
            e_lo, e_hi = _ref_pct(be[m][bi] - be[rf][bi], (2.5, 97.5))
            is_pt = (m == primary) and (rf in REFERENCES) and (bn == "2-23")
            rb_lo, rb_hi = _ref_pct(br[m][bi] - br[rf][bi], (0.625, 99.375)) if is_pt else (None, None)
            eb_lo, eb_hi = _ref_pct(be[m][bi] - be[rf][bi], (0.625, 99.375)) if is_pt else (None, None)
            cmp_map[(m, rf, bn)] = {
                "delta_r": dr, "delta_rmse": de, "r_lo": r_lo, "r_hi": r_hi, "rmse_lo": e_lo, "rmse_hi": e_hi,
                "r_bonf_lo": rb_lo, "r_bonf_hi": rb_hi, "rmse_bonf_lo": eb_lo, "rmse_bonf_hi": eb_hi,
            }
            cmp_rows.append([
                m, rf, bn, _fmt(dr), _fmt(de), _fmt(r_lo), _fmt(r_hi), _fmt(e_lo), _fmt(e_hi), str(is_pt),
                "" if rb_lo is None else _fmt(rb_lo), "" if rb_hi is None else _fmt(rb_hi),
                "" if eb_lo is None else _fmt(eb_lo), "" if eb_hi is None else _fmt(eb_hi),
            ])
    _write_csv(
        sdir / "comparisons.csv",
        ("model", "reference", "band", "delta_r", "delta_rmse", "r_lo", "r_hi", "rmse_lo", "rmse_hi",
         "is_primary_test", "r_bonf_lo", "r_bonf_hi", "rmse_bonf_lo", "rmse_bonf_hi"),
        cmp_rows,
    )

    f0 = cells[all_names[0]]
    t_fin = bool(np.all(np.isfinite(truth)))
    t_val = bool(t_fin and np.all(np.isfinite(f0["obs_sd"])) and np.all(f0["obs_sd"] > 0.0) and not np.any(f0["o_const"]))

    def _pblk(ref: str) -> Dict[str, Any]:
        cv, cp = cov_map[(primary, ref)], cmp_map[(primary, ref, "2-23")]
        return {
            "reference": ref, "lead_wins": cv["lead_wins"], "season_wins": cv["season_wins"],
            "cell_wins": cv["cell_wins"], "global_win": cv["global_win"],
            "all_cells_finite": cv["all_cells_finite"], "coverage_met": cv["coverage_met"],
            "delta_r": _jnum(cp["delta_r"]), "delta_rmse": _jnum(cp["delta_rmse"]),
            "r_ci_95": [_jnum(cp["r_lo"]), _jnum(cp["r_hi"])],
            "rmse_ci_95": [_jnum(cp["rmse_lo"]), _jnum(cp["rmse_hi"])],
            "r_bonf_ci": [_jnum(cp["r_bonf_lo"]), _jnum(cp["r_bonf_hi"])],
            "rmse_bonf_ci": [_jnum(cp["rmse_bonf_lo"]), _jnum(cp["rmse_bonf_hi"])],
        }

    gate = {
        "primary": primary,
        "coverage_met": bool(t_val and cov_map[(primary, "Ham")]["coverage_met"] and cov_map[(primary, "Hu")]["coverage_met"]),
        "advance_authorized": False,
        "static_required": static_required,
        "models_scored": all_names,
        "n_years": N_YEARS,
        "n_seasons": N_SEASONS,
        "n_leads": N_LEADS,
        "n_cells": N_CELLS,
        "thresholds": {"min_lead_wins": 20, "min_season_wins": 11, "min_cell_wins": 212},
        "primary_vs_ham": _pblk("Ham"),
        "primary_vs_hu": _pblk("Hu"),
        "bootstrap": {"n_draws": n_boot, "batch_size": 20, "block_length": boot_block_len, "seed": seed},
        "integrity": {
            "dev_truth_verified": True,
            "truth_finite": t_fin,
            "truth_all_cells_valid": t_val,
            "truth_nonfinite_cells": int(np.sum(~f0["o_fin"])),
            "truth_constant_cells": int(np.sum(f0["o_const"])),
            "models": {
                m: {
                    "nonfinite_cells": int(np.sum(~cells[m]["p_fin"])),
                    "constant_cells": int(np.sum(cells[m]["p_const"])),
                    "invalid_r_cells": int(np.sum(~np.isfinite(cells[m]["r"]))),
                    "invalid_rmse_cells": int(np.sum(~np.isfinite(cells[m]["rmse"]))),
                }
                for m in all_names
            },
        },
    }
    (sdir / "gate.json").write_text(json.dumps(gate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"cells": cells, "bands": bands, "seeded": seeded, "truth": truth, "gate": gate}


def _assert_no_paths_or_years(testcase: unittest.TestCase, raw_text: str, payload: Dict[str, Any], root: Path) -> None:
    for banned in (str(root), str(root.resolve()), root.as_posix(), root.name):
        testcase.assertNotIn(banned, raw_text)
    testcase.assertNotIn("/", raw_text)
    testcase.assertNotIn("\\", raw_text)
    testcase.assertIsNone(re.search(r"[A-Za-z]:\\", raw_text))
    year_ints = set(range(1950, 1973)) | set(range(1984, 2018))
    year_strs = {str(y) for y in year_ints}

    def _walk(obj: Any, key: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                testcase.assertNotIn(str(k), year_strs)
                _walk(v, str(k))
        elif isinstance(obj, list):
            if key != "failures":
                testcase.assertNotIn(len(obj), (23, 34))
            for item in obj:
                if isinstance(item, int) and not isinstance(item, bool):
                    testcase.assertNotIn(item, year_ints)
                _walk(item, key)
        elif isinstance(obj, str):
            testcase.assertNotIn(obj, year_strs)

    _walk(payload)


def _make_orthogonal_pm1() -> Tuple[Any, Any]:
    v1 = np.array([1.0] * 16 + [-1.0] * 16 + [0.0, 0.0], dtype=np.float64)
    v2 = np.array([1.0] * 8 + [-1.0] * 8 + [1.0] * 8 + [-1.0] * 8 + [0.0, 0.0], dtype=np.float64)
    return v1, v2


@unittest.skipIf(np is None, "numpy not available")
class TestOceanCheckScores(unittest.TestCase):
    def test_valid_run_cli_and_sanitized_report(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_run_xyz987"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=60)
            before = _snapshot_tree(root)
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "ocean.check_scores", "--root", str(root), "--n-boot", "60", "--batch-size", "16"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report_path = root / "review" / "scores.json"
            self.assertTrue(report_path.is_file())
            raw = report_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
            self.assertTrue(payload["pass"])
            self.assertEqual(payload["checks_failed"], 0)
            self.assertEqual(payload["checks_total"], payload["checks_passed"])
            self.assertLessEqual(payload["max_error"], 1e-6)
            self.assertEqual(payload["bootstrap"]["method"], "explicit_year_index_circular_block")
            self.assertEqual(payload["bootstrap"]["n_draws"], 60)
            self.assertEqual(payload["bootstrap"]["block_length"], 3)
            self.assertEqual(payload["bootstrap"]["seed"], DEFAULT_SEED)
            self.assertTrue(payload["primary_summary"]["vs_Ham"]["coverage_met"])
            self.assertTrue(payload["primary_summary"]["vs_Hu"]["coverage_met"])
            self.assertIn("13-23", payload["primary_summary"]["vs_Ham"]["bands"])
            self.assertIn("19-23", payload["primary_summary"]["vs_Ham"]["bands"])
            self.assertIn("r_bonf_ci", payload["primary_summary"]["vs_Ham"]["bands"]["2-23"])
            self.assertIn("rmse_bonf_ci", payload["primary_summary"]["vs_Hu"]["bands"]["2-23"])
            self.assertIn("13-23", payload["primary_summary"]["vs_Hu"]["bands"])
            self.assertIn("19-23", payload["primary_summary"]["vs_Hu"]["bands"])
            _assert_no_paths_or_years(self, raw, payload, root)
            after = _snapshot_tree(root)
            self.assertEqual(set(after) - set(before), {"review/scores.json"})
            for rel, digest in before.items():
                self.assertEqual(after[rel], digest)

    def test_static_required_primary_c_passes(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes(seed=22)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_static_run"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, primary="C", static_required=True, n_boot=40)
            rep = check_scores.run_check(root, n_boot=40, batch_size=15)
            self.assertTrue(rep["pass"], rep["failures"])
            self.assertIn("S", rep["models"])
            self.assertEqual(rep["primary"], "C")

    def test_tampered_cells_bands_coverage_gate_fail_and_readonly(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()
        cases = ("cells", "bands", "coverage", "gate_auth", "gate_met", "gate_draws", "gate_bonf")
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / f"audit_bad_{case}"
                    _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=40)
                    if case == "cells":
                        _update_csv_rows(root / "scores" / "cells.csv", lambda r: r["model"] == "B" and r["lead"] == "2" and r["season"] == "1", lambda r: r.update(r=_fmt(float(r["r"]) + 0.01)))
                    elif case == "bands":
                        _update_csv_rows(root / "scores" / "bands.csv", lambda r: r["model"] == "B" and r["band"] == "13-23", lambda r: r.update(rmse=_fmt(float(r["rmse"]) + 0.005)))
                    elif case == "coverage":
                        _update_csv_rows(root / "scores" / "coverage.csv", lambda r: r["model"] == "A" and r["reference"] == "Ham", lambda r: r.update(cell_wins=str(int(r["cell_wins"]) + 1)))
                    else:
                        gpath = root / "scores" / "gate.json"
                        gate = json.loads(gpath.read_text(encoding="utf-8"))
                        if case == "gate_auth":
                            gate["advance_authorized"] = True
                        elif case == "gate_met":
                            gate["coverage_met"] = False
                        elif case == "gate_draws":
                            gate["bootstrap"]["n_draws"] = 10000
                        elif case == "gate_bonf":
                            gate["primary_vs_ham"]["r_bonf_ci"][0] -= 0.01
                        gpath.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
                    before = _snapshot_tree(root)
                    proc = subprocess.run(
                        [sys.executable, "-B", "-m", "ocean.check_scores", "--root", str(root), "--n-boot", "40", "--batch-size", "20"],
                        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    rep_raw = (root / "review" / "scores.json").read_text(encoding="utf-8")
                    rep = json.loads(rep_raw)
                    self.assertFalse(rep["pass"])
                    self.assertGreater(rep["checks_failed"], 0)
                    _assert_no_paths_or_years(self, rep_raw, rep, root)
                    after = _snapshot_tree(root)
                    self.assertEqual(set(after) - set(before), {"review/scores.json"})
                    for rel, digest in before.items():
                        self.assertEqual(after[rel], digest)

    def test_exact_r_tie_and_rmse_tie_never_count_as_win(self) -> None:
        v1, v2 = _make_orthogonal_pm1()
        truth = np.broadcast_to(v1[:, None, None], (N_YEARS, N_SEASONS, N_LEADS)).copy()
        dev_base = np.random.default_rng(7).standard_normal((DEV_YEARS, N_SEASONS)) * 0.4
        dev_truth = np.broadcast_to(dev_base[:, :, None], (DEV_YEARS, N_SEASONS, N_LEADS)).copy()
        configs = (
            ("r_tie", 0.5 * v1 + 1.0 * v2, 0.25 * v1 + 0.5 * v2),
            ("rmse_tie", 1.0 * v1 + 0.5 * v2, 0.5 * v1),
        )
        for label, ham_1d, b_1d in configs:
            with self.subTest(tie=label):
                ham = np.broadcast_to(ham_1d[:, None, None], (N_YEARS, N_SEASONS, N_LEADS)).copy()
                b_ens = np.broadcast_to(b_1d[:, None, None], (N_YEARS, N_SEASONS, N_LEADS)).copy()
                hu = np.broadcast_to((0.5 * v2)[:, None, None], (N_YEARS, N_SEASONS, N_LEADS)).copy()
                a = np.broadcast_to((0.25 * v2)[:, None, None], (N_YEARS, N_SEASONS, N_LEADS)).copy()
                c = np.broadcast_to((0.75 * v2)[:, None, None], (N_YEARS, N_SEASONS, N_LEADS)).copy()
                seeded = {m: np.repeat(arr[None, :, :, :], 5, axis=0) for m, arr in (("A", a), ("B", b_ens), ("C", c), ("Hu", hu))}
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / f"audit_{label}"
                    _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=30)
                    ok_rep = check_scores.run_check(root, n_boot=30, batch_size=15)
                    self.assertTrue(ok_rep["pass"], ok_rep["failures"])
                    self.assertFalse(ok_rep["primary_summary"]["vs_Ham"]["global_win"])
                    self.assertEqual(ok_rep["primary_summary"]["vs_Ham"]["cell_wins"], 0)
                    self.assertFalse(ok_rep["primary_summary"]["vs_Ham"]["coverage_met"])
                    _update_csv_rows(
                        root / "scores" / "coverage.csv",
                        lambda r: r["model"] == "B" and r["reference"] == "Ham",
                        lambda r: r.update(lead_wins="22", season_wins="12", cell_wins="264", global_win="True", coverage_met="True"),
                    )
                    bad_rep = check_scores.run_check(root, n_boot=30, batch_size=15)
                    self.assertFalse(bad_rep["pass"])
                    self.assertGreater(bad_rep["sections"]["coverage"]["failed"], 0)

    def test_bootstrap_ci_bonferroni_and_block_length_mismatch_fail(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_boot_ci"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=50)
            _update_csv_rows(
                root / "scores" / "comparisons.csv",
                lambda r: r["model"] == "B" and r["reference"] == "Ham" and r["band"] == "13-23",
                lambda r: r.update(r_lo=_fmt(float(r["r_lo"]) - 0.02)),
            )
            _update_csv_rows(
                root / "scores" / "comparisons.csv",
                lambda r: r["model"] == "B" and r["reference"] == "Ham" and r["band"] == "19-23",
                lambda r: r.update(rmse_hi=_fmt(float(r["rmse_hi"]) + 0.02)),
            )
            _update_csv_rows(
                root / "scores" / "comparisons.csv",
                lambda r: r["model"] == "B" and r["reference"] == "Hu" and r["band"] == "2-23",
                lambda r: r.update(r_bonf_lo=_fmt(float(r["r_bonf_lo"]) - 0.02)),
            )
            _update_csv_rows(
                root / "scores" / "comparisons.csv",
                lambda r: r["model"] == "A" and r["reference"] == "Ham" and r["band"] == "2-23",
                lambda r: r.update(r_bonf_lo="0.0"),
            )
            rep = check_scores.run_check(root, n_boot=50, batch_size=20)
            self.assertFalse(rep["pass"])
            self.assertGreaterEqual(rep["sections"]["comparisons"]["failed"], 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_boot_blk1"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=50, boot_block_len=1)
            rep = check_scores.run_check(root, n_boot=50, batch_size=20)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["comparisons"]["failed"], 0)
            self.assertGreater(rep["sections"]["gate"]["failed"], 0)

    def test_extreme_events_tampering_fails(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_events_bad"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=30)
            changed = _update_csv_rows(
                root / "scores" / "events.csv",
                lambda r: r["model"] == "B" and r["band"] == "2-23" and r["regime"] == "warm",
                lambda r: r.update(count=str(int(r["count"]) + 1), bias=_fmt(float(r["bias"]) + 0.05) if r["bias"] != "nan" else "0.1"),
            )
            self.assertEqual(changed, 1)
            rep = check_scores.run_check(root, n_boot=30, batch_size=15)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["events"]["failed"], 0)

    def test_score_first_then_average_order_error_fails(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_avg_order"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=30)
            seed_cells = [_ref_cells(seeded["B"][i], truth) for i in range(5)]
            mean_seed_r = np.mean([sc["r"] for sc in seed_cells], axis=0)
            mean_seed_e = np.mean([sc["rmse"] for sc in seed_cells], axis=0)
            _update_csv_rows(
                root / "scores" / "cells.csv",
                lambda r: r["model"] == "B",
                lambda r: r.update(
                    r=_fmt(float(mean_seed_r[int(r["season"]) - 1, int(r["lead"]) - 2])),
                    rmse=_fmt(float(mean_seed_e[int(r["season"]) - 1, int(r["lead"]) - 2])),
                ),
            )
            rep = check_scores.run_check(root, n_boot=30, batch_size=15)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["cells"]["failed"], 0)

    def test_metadata_dev_truth_and_constant_cell_cases(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_meta_bad"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=30)
            (root / "dev_summary.csv").write_text("tampered\n", encoding="utf-8")
            bad_dev = dev_truth.copy()
            bad_dev[0, 0, 0] += 0.25
            np.savez(root / "dev" / "A" / "43" / "dev.npz", truth=bad_dev)
            spath = root / "eval" / "summary.json"
            smry = json.loads(spath.read_text(encoding="utf-8"))
            smry["ham_check"]["passed"] = False
            spath.write_text(json.dumps(smry, indent=2) + "\n", encoding="utf-8")
            rep = check_scores.run_check(root, n_boot=30, batch_size=15)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["metadata"]["failed"], 0)
            self.assertGreater(rep["sections"]["dev_truth"]["failed"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_missing_s"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, static_required=True, n_boot=20)
            p_path = root / "eval" / "predictions.npz"
            with np.load(p_path, allow_pickle=False) as npz:
                kept = {k: npz[k] for k in npz.files if k != "S"}
            np.savez(p_path, **kept)
            rep_s = check_scores.run_check(root, n_boot=20, batch_size=10)
            self.assertFalse(rep_s["pass"])
            self.assertGreater(rep_s["checks_failed"], 0)

        const_truth = truth.copy()
        const_truth[:, 0, 0] = 0.25
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_const_obs"
            _build_run(root, truth=const_truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=30)
            rep_ok = check_scores.run_check(root, n_boot=30, batch_size=15)
            self.assertTrue(rep_ok["pass"], rep_ok["failures"])
            self.assertFalse(rep_ok["primary_summary"]["vs_Ham"]["coverage_met"])
            gpath = root / "scores" / "gate.json"
            gate = json.loads(gpath.read_text(encoding="utf-8"))
            gate["coverage_met"] = True
            gpath.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
            rep_bad = check_scores.run_check(root, n_boot=30, batch_size=15)
            self.assertFalse(rep_bad["pass"])

    def test_review_regressions_missing_keys_dups_nan_and_overflow(self) -> None:
        truth, ham, seeded, dev_truth = _make_standard_cubes()

        # 1. ham_check: {} (missing passed) must fail.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_ham_empty"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            spath = root / "eval" / "summary.json"
            smry = json.loads(spath.read_text(encoding="utf-8"))
            smry["ham_check"] = {}
            spath.write_text(json.dumps(smry, indent=2) + "\n", encoding="utf-8")
            rep = check_scores.run_check(root, n_boot=20, batch_size=10)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["metadata"]["failed"], 0)

        # 2. freeze.json references dev_summary.csv, but file deleted -> must fail.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_ds_missing"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            (root / "dev_summary.csv").unlink()
            rep = check_scores.run_check(root, n_boot=20, batch_size=10)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["metadata"]["failed"], 0)

        # 3. Constant obs cell: deleting gate delta_r or summary metrics mean_r must fail.
        const_truth = truth.copy()
        const_truth[:, 0, 0] = 0.25
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_const_del_keys"
            _build_run(root, truth=const_truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            gpath = root / "scores" / "gate.json"
            gate = json.loads(gpath.read_text(encoding="utf-8"))
            del gate["primary_vs_ham"]["delta_r"]
            gpath.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
            spath = root / "eval" / "summary.json"
            smry = json.loads(spath.read_text(encoding="utf-8"))
            del smry["metrics"]["B"]["mean_r"]
            spath.write_text(json.dumps(smry, indent=2) + "\n", encoding="utf-8")
            rep = check_scores.run_check(root, n_boot=20, batch_size=10)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["gate"]["failed"], 0)
            self.assertGreater(rep["sections"]["metadata"]["failed"], 0)

        # 4. Missing scores/cells.csv (fatal AuditError) and duplicate row must fail with report + exit 1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_missing_cells"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            (root / "scores" / "cells.csv").unlink()
            rc = check_scores.main(["--root", str(root), "--n-boot", "20", "--batch-size", "10"])
            self.assertEqual(rc, 1)
            raw = (root / "review" / "scores.json").read_text(encoding="utf-8")
            rep = json.loads(raw)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["fatal"]["failed"], 0)
            _assert_no_paths_or_years(self, raw, rep, root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_dup_cells"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            cpath = root / "scores" / "cells.csv"
            lines = cpath.read_text(encoding="utf-8").splitlines()
            cpath.write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")
            rc = check_scores.main(["--root", str(root), "--n-boot", "20", "--batch-size", "10"])
            self.assertEqual(rc, 1)
            rep = json.loads((root / "review" / "scores.json").read_text(encoding="utf-8"))
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["cells"]["failed"], 0)

        # 5. predictions.npz containing NaN must fail and still emit strict finite JSON.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_pred_nan"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            p_path = root / "eval" / "predictions.npz"
            with np.load(p_path, allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            arrs["B"][0, 0, 0, 0] = float("nan")
            np.savez(p_path, **arrs)
            rep = check_scores.run_check(root, n_boot=20, batch_size=10)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["sections"]["predictions"]["failed"], 0)
            raw = (root / "review" / "scores.json").read_text(encoding="utf-8")

            def _reject(tok: str) -> Any:
                raise ValueError(tok)

            json.loads(raw, parse_constant=_reject)

        # 6. Float dimension in summary.shapes and selection.chosen vs freeze.chosen mismatch must fail.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_shape_chosen"
            _build_run(root, truth=truth, ham=ham, seeded_all=seeded, dev_truth=dev_truth, n_boot=20)
            spath = root / "eval" / "summary.json"
            smry = json.loads(spath.read_text(encoding="utf-8"))
            smry["shapes"]["truth"] = [34.0, 12, 22]
            spath.write_text(json.dumps(smry, indent=2) + "\n", encoding="utf-8")
            sel_path = root / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["chosen"] = {m: {"epoch": 4, "step": 24, "rmse": 0.5} for m in ("A", "B", "C", "Hu")}
            sel["chosen"]["B"]["step"] = 72
            sel_path.write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
            rep = check_scores.run_check(root, n_boot=20, batch_size=10)
            self.assertFalse(rep["pass"])
            items = {f["item"] for f in rep["failures"]}
            self.assertIn("summary_shapes", items)
            self.assertIn("chosen_B_step", items)

        # 6b. Missing epoch/step on both selection.chosen and freeze.chosen must fail (no None==None).
        aud_ch = check_scores.Auditor(1e-6)
        check_scores._check_chosen_consistency(
            {"chosen": {"A": {"step": 24, "rmse": 0.5}}},
            {"chosen": {"A": {"step": 24, "rmse": 0.5}}},
            ("A",),
            aud_ch,
        )
        self.assertEqual(aud_ch.failed, 1)
        self.assertEqual(aud_ch.failures[0]["item"], "chosen_A_epoch")
        self.assertEqual(aud_ch.failures[0]["reason"], "missing_key")

        # 7. Overflowing diff (+/-1e308) must set nonfinite_error and max_error=None, never 0.0.
        aud = check_scores.Auditor(1e-6)
        self.assertFalse(aud.flt("cells", "ovf_pos", 1e308, -1e308))
        self.assertFalse(aud.flt("cells", "ovf_neg", -1e308, 1e308))
        self.assertTrue(aud.flt("cells", "ok_after", 1.0, 1.0))
        self.assertTrue(aud.nonfinite_error)
        aud_cells = aud.finalized_sections()["cells"]
        self.assertTrue(aud_cells["nonfinite_error"])
        self.assertIsNone(aud_cells["max_error"])
        self.assertEqual(len(aud.failures), 2)
        for fail in aud.failures:
            self.assertEqual(fail["reason"], "diff_overflow")
            self.assertIsNone(fail["abs_diff"])
        json.loads(
            json.dumps({"max_error": aud_cells["max_error"], "failures": aud.failures}, allow_nan=False),
            parse_constant=_reject,
        )

        # Scaled correlation/variance must remain finite without overflow at extreme magnitudes.
        big_x = np.array([-1e308] * 17 + [1e308] * 17, dtype=np.float64)
        big_y = np.array([-1e308] * 17 + [1e308] * 17, dtype=np.float64)
        self.assertFalse(_ref_const_1d(big_x))
        self.assertAlmostEqual(_ref_pearson(big_x, big_y), 1.0, places=12)
        ux, sx, sdx, cx = check_scores._cstats(big_x, 0)
        self.assertFalse(bool(cx))
        self.assertTrue(math.isfinite(float(sx)))
        self.assertTrue(math.isfinite(float(sdx)))
        r_big = float(check_scores._corr_c(ux, sx, cx, ux, sx, cx, np.array(True), 0))
        self.assertAlmostEqual(r_big, 1.0, places=12)
        ovf_a = np.array([-6e306] * 17 + [-4e306] * 17, dtype=np.float64)
        ovf_b = np.array([-3e306] * 17 + [-2e306] * 17, dtype=np.float64)
        self.assertAlmostEqual(_ref_pearson(ovf_a, ovf_b), 1.0, places=12)
        self.assertAlmostEqual(check_scores._r1d(ovf_a, ovf_b), 1.0, places=12)

        # End-to-end rejection with extreme values + tampered bias (no fixed count/order assumed).
        ovf_truth = truth.copy()
        ovf_truth[:17, 0, 0] = -6e306
        ovf_truth[17:, 0, 0] = -4e306
        ovf_seeded = {m: v.copy() for m, v in seeded.items()}
        ovf_seeded["B"][:, :, 0, 0] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "audit_diff_ovf"
            _build_run(root, truth=ovf_truth, ham=ham, seeded_all=ovf_seeded, dev_truth=dev_truth, n_boot=20)
            _update_csv_rows(
                root / "scores" / "cells.csv",
                lambda r: r["model"] == "B" and r["lead"] == "2" and r["season"] == "1",
                lambda r: r.update(bias="-1.79e308"),
            )
            rc = check_scores.main(["--root", str(root), "--n-boot", "20", "--batch-size", "10"])
            self.assertEqual(rc, 1)
            raw_ovf = (root / "review" / "scores.json").read_text(encoding="utf-8")
            rep = json.loads(raw_ovf, parse_constant=_reject)
            self.assertFalse(rep["pass"])
            self.assertGreater(rep["checks_failed"], 0)
            self.assertLessEqual(len(rep["failures"]), check_scores.MAX_FAILURES)
            self.assertEqual(len(rep["failures"]), min(rep["checks_failed"], check_scores.MAX_FAILURES))
            self.assertTrue(rep["nonfinite_error"])
            self.assertIsNone(rep["max_error"])
            self.assertTrue(rep["sections"]["cells"]["nonfinite_error"])
            self.assertIsNone(rep["sections"]["cells"]["max_error"])
            _assert_no_paths_or_years(self, raw_ovf, rep, root)

    def test_defaults_independence_and_cli_errors(self) -> None:
        self.assertEqual(check_scores.DEFAULT_N_BOOT, 10000)
        self.assertEqual(check_scores.BLOCK_LEN, 3)
        self.assertEqual(check_scores.DEFAULT_SEED, 20261226)
        self.assertEqual(check_scores.DEFAULT_TOL, 1e-6)
        src_path = Path(check_scores.__file__)
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name == "ocean" or alias.name.startswith("ocean."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertFalse(mod == "ocean" or mod.startswith("ocean."))
        self.assertNotIn("method=", src)
        self.assertNotIn("w @", src)
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist"
            self.assertEqual(check_scores.main(["--root", str(missing)]), 2)


if __name__ == "__main__":
    unittest.main()
