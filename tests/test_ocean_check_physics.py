"""Synthetic unit tests for ocean.check_physics (not executed during authoring)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

if np is not None:
    from ocean import check_physics as cp

N_YEARS, N_SEASONS, N_LEADS, LEAD_START = 34, 12, 22, 2
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
DIAG_METRICS: Tuple[str, ...] = (
    "partial_obs",
    "partial_pred",
    "heat_gain",
    "tilt_gain",
    "indian_dr",
    "indian_drmse",
    "atlantic_dr",
    "atlantic_drmse",
)
HAM_METRICS: Tuple[str, ...] = ("partial_obs", "partial_pred")
DIAG_BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-23", 0, 22),
    ("2-6", 0, 5),
    ("7-12", 5, 11),
    ("13-18", 11, 17),
    ("19-23", 17, 22),
    ("13-23", 11, 22),
)
ANALOG_BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
    ("2-23", 2, 23),
)
ANALOG_SUBSETS: Tuple[str, ...] = ("all", "warm", "cold")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_tree(root: Path) -> Dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return _sha256(path)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _fmt_opt(val: float) -> str:
    if not np.isfinite(val):
        return ""
    return repr(0.0 if val == 0.0 else float(val))


def _ref_pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    sx = float(np.sum(xc * xc))
    sy = float(np.sum(yc * yc))
    if sx <= 0.0 or sy <= 0.0:
        return float("nan")
    return float(np.clip(np.sum(xc * yc) / (np.sqrt(sx) * np.sqrt(sy)), -1.0, 1.0))


def _ref_partial_qr_1d(h: np.ndarray, y: np.ndarray, s0: np.ndarray, intercept: bool = True) -> float:
    """Reference partial correlation via reduced QR (distinct from lstsq)."""
    if intercept:
        design = np.column_stack((np.ones(h.shape[0], dtype=np.float64), s0))
    else:
        design = s0[:, None]
    q, _ = np.linalg.qr(design, mode="reduced")
    rh = h - q @ (q.T @ h)
    ry = y - q @ (q.T @ y)
    return _ref_pearson_1d(rh, ry)


def _ref_block_weights(n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = (N_YEARS + 2) // 3
    starts = rng.integers(0, N_YEARS, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(3, dtype=np.int64)[None, None, :]) % N_YEARS).reshape(
        n_boot, n_blocks * 3
    )[:, :N_YEARS]
    offsets = (np.arange(n_boot, dtype=np.int64) * N_YEARS)[:, None]
    counts = np.bincount((idx + offsets).ravel(), minlength=n_boot * N_YEARS).reshape(n_boot, N_YEARS)
    return counts.astype(np.float64)


def _ref_weighted_pearson(w: np.ndarray, x2: np.ndarray, y2: np.ndarray) -> np.ndarray:
    n = float(N_YEARS)
    xc = x2 - x2.mean(axis=0, keepdims=True)
    yc = y2 - y2.mean(axis=0, keepdims=True)
    mx = (w @ xc) / n
    my = (w @ yc) / n
    vxx = (w @ (xc * xc)) - n * (mx * mx)
    vyy = (w @ (yc * yc)) - n * (my * my)
    cxy = (w @ (xc * yc)) - n * (mx * my)
    bad = (vxx <= 1e-18) | (vyy <= 1e-18)
    sxx = np.where(bad, 1.0, vxx)
    syy = np.where(bad, 1.0, vyy)
    corr = np.clip(cxy / (np.sqrt(sxx) * np.sqrt(syy)), -1.0, 1.0)
    return np.where(bad, np.nan, corr)


def _ref_weighted_partial(w: np.ndarray, h2: np.ndarray, y2: np.ndarray, s2: np.ndarray) -> np.ndarray:
    n = float(N_YEARS)
    hc = h2 - h2.mean(axis=0, keepdims=True)
    yc = y2 - y2.mean(axis=0, keepdims=True)
    sc = s2 - s2.mean(axis=0, keepdims=True)
    mh = (w @ hc) / n
    my = (w @ yc) / n
    ms = (w @ sc) / n
    vhh = (w @ (hc * hc)) - n * (mh * mh)
    vyy = (w @ (yc * yc)) - n * (my * my)
    vss = (w @ (sc * sc)) - n * (ms * ms)
    chy = (w @ (hc * yc)) - n * (mh * my)
    chs = (w @ (hc * sc)) - n * (mh * ms)
    cys = (w @ (yc * sc)) - n * (my * ms)
    inv_s = np.where(vss <= 1e-18, 0.0, 1.0 / np.where(vss <= 1e-18, 1.0, vss))
    vrh = vhh - (chs * chs) * inv_s
    vry = vyy - (cys * cys) * inv_s
    crhry = chy - (chs * cys) * inv_s
    bad = (vrh <= 1e-18) | (vry <= 1e-18)
    srh = np.where(bad, 1.0, vrh)
    sry = np.where(bad, 1.0, vry)
    corr = np.clip(crhry / (np.sqrt(srh) * np.sqrt(sry)), -1.0, 1.0)
    return np.where(bad, np.nan, corr)


def _ref_band_means(arr_2d: np.ndarray) -> np.ndarray:
    cube = arr_2d.reshape(arr_2d.shape[0], N_SEASONS, N_LEADS)
    return np.stack([np.mean(cube[:, :, lo:hi], axis=(1, 2)) for _, lo, hi in DIAG_BANDS], axis=1)


def _build_synthetic_run(
    root: Path,
    *,
    primary: str = "B",
    static_required: bool = False,
    n_boot: int = 200,
    boot_seed: int = 20261226,
    cold_empty: bool = False,
    rng_seed: int = 202601,
) -> Dict[str, Any]:
    rng = np.random.default_rng(rng_seed)
    neural = ("A", "B", "C", "Hu") + (("S",) if static_required else ())
    all_diag_models = neural + ("Ham",)
    analog_models = ("Ham",) + neural
    shape = (N_YEARS, N_SEASONS, N_LEADS)

    # Deliberately non-zero means so omitting OLS intercept yields large errors.
    if cold_empty:
        s0_f32 = (1.5 + np.abs(rng.normal(0.0, 1.2, shape))).astype(np.float32)
    else:
        s0_f32 = (1.4 + rng.normal(0.0, 1.8, shape)).astype(np.float32)
    h_f32 = (-1.8 + 0.6 * s0_f32 + rng.normal(0.0, 1.1, shape)).astype(np.float32)
    truth_f32 = (2.5 + 0.7 * s0_f32 + 0.4 * h_f32 + rng.normal(0.0, 0.9, shape)).astype(np.float32)
    ham_f32 = (-0.6 + 0.65 * truth_f32 + rng.normal(0.0, 0.7, shape)).astype(np.float32)

    eval_arrays: Dict[str, np.ndarray] = {"truth": truth_f32, "Ham": ham_f32}
    phys_data: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for m in neural:
        seed_base_list: List[np.ndarray] = []
        phys_data[m] = []
        for _seed in SEEDS:
            base = (truth_f32 * 0.75 - 0.8 + rng.normal(0.0, 0.6, shape)).astype(np.float32)
            heat_m = (base - 0.3 + rng.normal(0.0, 0.2, shape)).astype(np.float32)
            heat_p = (heat_m + 0.16 + rng.normal(0.0, 0.05, shape)).astype(np.float32)
            tilt_m = (base + 0.2 + rng.normal(0.0, 0.2, shape)).astype(np.float32)
            tilt_p = (tilt_m - 0.12 + rng.normal(0.0, 0.05, shape)).astype(np.float32)
            ind = (base + rng.normal(0.05, 0.35, shape)).astype(np.float32)
            atl = (base + rng.normal(-0.04, 0.30, shape)).astype(np.float32)
            seed_base_list.append(base)
            phys_data[m].append(
                {
                    "truth": truth_f32,
                    "base": base,
                    "S0": s0_f32,
                    "H": h_f32,
                    "heat_plus": heat_p,
                    "heat_minus": heat_m,
                    "tilt_plus": tilt_p,
                    "tilt_minus": tilt_m,
                    "indian": ind,
                    "atlantic": atl,
                }
            )
        eval_arrays[m] = np.stack(seed_base_list, axis=0)

    (root / "eval").mkdir(parents=True, exist_ok=True)
    pred_path = root / "eval" / "predictions.npz"
    np.savez(pred_path, **eval_arrays)
    pred_sha = _sha256(pred_path)

    selection = {
        "primary": primary,
        "static_required": static_required,
        "models": list(neural),
        "seeds": list(SEEDS),
        "chosen": {m: {"epoch": 8, "step": 72, "rmse": 0.5} for m in neural},
    }
    sel_sha = _write_json(root / "selection.json", selection)

    freeze = {
        "version": 1,
        "primary": primary,
        "static_required": static_required,
        "models": list(neural),
        "seeds": list(SEEDS),
        "selection": {"path": "selection.json", "sha256": sel_sha},
        "refit": {m: {str(s): {"epoch": 8, "step": 72} for s in SEEDS} for m in neural},
    }
    frz_sha = _write_json(root / "freeze.json", freeze)

    eval_summary = {
        "predictions_path": "eval/predictions.npz",
        "predictions_sha256": pred_sha,
        "freeze_path": "freeze.json",
        "freeze_sha256": frz_sha,
        "primary": primary,
        "static_required": static_required,
        "models": list(neural),
        "seeds": list(SEEDS),
    }
    _write_json(root / "eval" / "summary.json", eval_summary)

    masks_meta = {
        "S0": {"lat_range": [-5.0, 5.0], "lon_range": [190.0, 240.0]},
        "H": {"lat_range": [-5.0, 5.0], "lon_range": [120.0, 280.0]},
        "indian": {"lat_range": [-20.0, 20.0], "lon_range": [40.0, 110.0]},
        "atlantic": {"lat_range": [-20.0, 20.0], "lon_range": [305.0, 345.0]},
    }
    for m in neural:
        mdir = root / "physical" / m
        mdir.mkdir(parents=True, exist_ok=True)
        for s_idx, seed in enumerate(SEEDS):
            npz_p = mdir / f"{seed}.npz"
            np.savez(npz_p, **phys_data[m][s_idx])
            npz_sha = _sha256(npz_p)
            meta = {
                "model": m,
                "seed": seed,
                "shape": list(shape),
                "keys": list(phys_data[m][s_idx].keys()),
                "sha256": npz_sha,
                "digests": {
                    "physical_npz": npz_sha,
                    "selection_json": sel_sha,
                    "freeze_json": frz_sha,
                    "eval_predictions_npz": pred_sha,
                },
                "checks": {
                    "donor_year_shift": 17,
                    "donor_calendar_phase_exact": True,
                    "donor_no_self_pairs": True,
                    "ssta_unchanged_in_heat_tilt": True,
                    "dry_unchanged_in_heat_tilt": True,
                },
                "perturbations": {
                    "delta": 0.2,
                    "tilt_split_lon": 200.0,
                    "heat": {"outside_nonzero_count": 0, "dry_nonzero_count": 0},
                    "tilt": {
                        "outside_nonzero_count": 0,
                        "dry_nonzero_count": 0,
                        "west_all_positive": True,
                        "east_all_negative": True,
                    },
                },
                "masks": masks_meta,
            }
            _write_json(mdir / f"{seed}.json", meta)

    truth64 = truth_f32.astype(np.float64)
    s0_64 = s0_f32.astype(np.float64)
    h64 = h_f32.astype(np.float64)
    ensembles: Dict[str, Dict[str, np.ndarray]] = {"Ham": {"base": ham_f32.astype(np.float64)}}
    for m in neural:
        ensembles[m] = {}
        for k in ("base", "heat_plus", "heat_minus", "tilt_plus", "tilt_minus", "indian", "atlantic"):
            ensembles[m][k] = np.mean(
                np.stack([phys_data[m][i][k].astype(np.float64) for i in range(len(SEEDS))], axis=0),
                axis=0,
            )

    # Diagnostics cells.csv via reduced QR reference.
    p_obs = np.array(
        [[_ref_partial_qr_1d(h64[:, k, li], truth64[:, k, li], s0_64[:, k, li]) for li in range(N_LEADS)] for k in range(N_SEASONS)],
        dtype=np.float64,
    )
    cell_tbl: Dict[str, Dict[str, np.ndarray]] = {}
    cells_rows: List[List[str]] = []
    for m in all_diag_models:
        e = ensembles[m]
        tbl: Dict[str, np.ndarray] = {
            "partial_obs": p_obs,
            "partial_pred": np.empty((N_SEASONS, N_LEADS), dtype=np.float64),
        }
        if m != "Ham":
            for met in DIAG_METRICS[2:]:
                tbl[met] = np.empty((N_SEASONS, N_LEADS), dtype=np.float64)
        for k in range(N_SEASONS):
            for li in range(N_LEADS):
                tv, sv, hv, bv = truth64[:, k, li], s0_64[:, k, li], h64[:, k, li], e["base"][:, k, li]
                tbl["partial_pred"][k, li] = _ref_partial_qr_1d(hv, bv, sv)
                if m != "Ham":
                    tbl["heat_gain"][k, li] = float(np.mean((e["heat_plus"][:, k, li] - e["heat_minus"][:, k, li]) / 0.4))
                    tbl["tilt_gain"][k, li] = float(np.mean((e["tilt_plus"][:, k, li] - e["tilt_minus"][:, k, li]) / 0.4))
                    rb = _ref_pearson_1d(bv, tv)
                    rmb = float(np.sqrt(np.mean((bv - tv) ** 2)))
                    tbl["indian_dr"][k, li] = _ref_pearson_1d(e["indian"][:, k, li], tv) - rb
                    tbl["indian_drmse"][k, li] = float(np.sqrt(np.mean((e["indian"][:, k, li] - tv) ** 2))) - rmb
                    tbl["atlantic_dr"][k, li] = _ref_pearson_1d(e["atlantic"][:, k, li], tv) - rb
                    tbl["atlantic_drmse"][k, li] = float(np.sqrt(np.mean((e["atlantic"][:, k, li] - tv) ** 2))) - rmb
                row = [m, str(k + 1), str(li + LEAD_START)]
                for met in DIAG_METRICS:
                    row.append(_fmt_opt(float(tbl[met][k, li])) if met in tbl else "")
                cells_rows.append(row)
        cell_tbl[m] = tbl
    _write_csv(root / "diagnostics" / "cells.csv", ("model", "season", "lead") + DIAG_METRICS, cells_rows)

    # Diagnostics bands.csv via multiplicity-matrix Schur-complement bootstrap.
    w = _ref_block_weights(n_boot, boot_seed)
    nc = N_SEASONS * N_LEADS
    t2, s2, h2 = truth64.reshape(N_YEARS, nc), s0_64.reshape(N_YEARS, nc), h64.reshape(N_YEARS, nc)
    obs_boot = _ref_band_means(_ref_weighted_partial(w, h2, t2, s2))
    bands_hdr = (
        ["model", "band"]
        + list(DIAG_METRICS)
        + [f"{met}_{suf}" for met in DIAG_METRICS for suf in ("lo", "hi")]
        + [f"{met}_undefined" for met in DIAG_METRICS]
    )
    bands_rows: List[List[str]] = []
    for m in all_diag_models:
        e = ensembles[m]
        b2 = e["base"].reshape(N_YEARS, nc)
        boot_d: Dict[str, np.ndarray] = {
            "partial_obs": obs_boot,
            "partial_pred": _ref_band_means(_ref_weighted_partial(w, h2, b2, s2)),
        }
        if m != "Ham":
            hp = ((e["heat_plus"] - e["heat_minus"]) / 0.4).reshape(N_YEARS, nc)
            tp = ((e["tilt_plus"] - e["tilt_minus"]) / 0.4).reshape(N_YEARS, nc)
            boot_d["heat_gain"] = _ref_band_means((w @ hp) / float(N_YEARS))
            boot_d["tilt_gain"] = _ref_band_means((w @ tp) / float(N_YEARS))
            rb_w = _ref_weighted_pearson(w, b2, t2)
            rmb_w = np.sqrt((w @ ((b2 - t2) ** 2)) / float(N_YEARS))
            for tag in ("indian", "atlantic"):
                c2 = e[tag].reshape(N_YEARS, nc)
                boot_d[f"{tag}_dr"] = _ref_band_means(_ref_weighted_pearson(w, c2, t2) - rb_w)
                boot_d[f"{tag}_drmse"] = _ref_band_means(np.sqrt((w @ ((c2 - t2) ** 2)) / float(N_YEARS)) - rmb_w)
        for bi, (bn, lo_i, hi_i) in enumerate(DIAG_BANDS):
            app = HAM_METRICS if m == "Ham" else DIAG_METRICS
            row = [m, bn]
            for met in DIAG_METRICS:
                row.append(_fmt_opt(float(np.mean(cell_tbl[m][met][:, lo_i:hi_i]))) if met in app else "")
            undefs: List[str] = []
            for met in DIAG_METRICS:
                if met not in app:
                    row.extend(["", ""])
                    undefs.append("")
                else:
                    col = boot_d[met][:, bi]
                    fin = np.isfinite(col)
                    u_cnt = int(np.sum(~fin))
                    if bool(np.any(fin)):
                        lo_v, hi_v = np.percentile(col[fin], [2.5, 97.5])
                        row.extend([_fmt_opt(float(lo_v)), _fmt_opt(float(hi_v))])
                    else:
                        row.extend(["", ""])
                    undefs.append(str(u_cnt))
            row.extend(undefs)
            bands_rows.append(row)
    _write_csv(root / "diagnostics" / "bands.csv", bands_hdr, bands_rows)

    # Analogs band_summary.csv via triu_indices vectorized reference.
    val_names = ("S0", "H", "truth") + analog_models
    eval_fc = {"Ham": ham_f32.astype(np.float64)}
    for m in neural:
        eval_fc[m] = np.mean(eval_arrays[m].astype(np.float64), axis=0)
    val_cubes = [s0_64, h64, truth64] + [eval_fc[m] for m in analog_models]
    idx_i, idx_j = np.triu_indices(N_YEARS, k=1)
    cell_n = {s: np.zeros((N_SEASONS, N_LEADS), dtype=np.int64) for s in ANALOG_SUBSETS}
    cell_m = {s: np.full((N_SEASONS, N_LEADS, len(val_cubes)), np.nan, dtype=np.float64) for s in ANALOG_SUBSETS}
    for k in range(N_SEASONS):
        for li in range(N_LEADS):
            sv, hv = s0_64[:, k, li], h64[:, k, li]
            m_all = (np.abs(sv[idx_i] - sv[idx_j]) <= 0.25) & (np.abs(hv[idx_i] - hv[idx_j]) >= 0.20)
            masks = {
                "all": m_all,
                "warm": m_all & (sv[idx_i] >= 0.5) & (sv[idx_j] >= 0.5),
                "cold": m_all & (sv[idx_i] <= -0.5) & (sv[idx_j] <= -0.5),
            }
            for s in ANALOG_SUBSETS:
                si_a, sj_a = idx_i[masks[s]], idx_j[masks[s]]
                cell_n[s][k, li] = int(si_a.size)
                if si_a.size > 0:
                    hi = np.where(hv[si_a] > hv[sj_a], si_a, sj_a)
                    lo = np.where(hv[si_a] > hv[sj_a], sj_a, si_a)
                    for vi, cube in enumerate(val_cubes):
                        vec = cube[:, k, li]
                        cell_m[s][k, li, vi] = float(np.mean(vec[hi] - vec[lo]))
    diff_cols = tuple(f"diff_{n}" for n in val_names)
    a_hdr = ("subset", "band", "lead_start", "lead_end", "n_pairs", "n_cells", "n_cells_total", "is_empty") + diff_cols
    a_rows: List[List[str]] = []
    for s in ANALOG_SUBSETS:
        for bn, ls, le in ANALOG_BANDS:
            sl = slice(ls - LEAD_START, le - LEAD_START + 1)
            np_s, cm_s = cell_n[s][:, sl], cell_m[s][:, sl, :]
            ne = np_s > 0
            n_cells = int(np.sum(ne))
            row = [s, bn, str(ls), str(le), str(int(np.sum(np_s))), str(n_cells), str(int(np_s.size)), "true" if n_cells == 0 else "false"]
            for vi in range(len(val_cubes)):
                row.append("" if n_cells == 0 else _fmt_opt(float(np.mean(cm_s[:, :, vi][ne]))))
            a_rows.append(row)
    _write_csv(root / "analogs" / "band_summary.csv", a_hdr, a_rows)
    return {"s0": s0_64, "h": h64, "truth": truth64, "eval_arrays": eval_arrays, "phys_data": phys_data, "cell_tbl": cell_tbl}


def _rewrite_sidecar_sha(root: Path, model: str, seed: int, arrays: Mapping[str, np.ndarray]) -> None:
    npz_p = root / "physical" / model / f"{seed}.npz"
    js_p = root / "physical" / model / f"{seed}.json"
    np.savez(npz_p, **arrays)
    sha = _sha256(npz_p)
    meta = json.loads(js_p.read_text(encoding="utf-8"))
    meta["sha256"] = sha
    meta["digests"]["physical_npz"] = sha
    _write_json(js_p, meta)


def _mutate_csv(path: Path, predicate: Any, col: str, new_val: str) -> None:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    idx = rows[0].index(col)
    changed = 0
    for row in rows[1:]:
        rec = {rows[0][i]: row[i] for i in range(len(rows[0]))}
        if predicate(rec):
            row[idx] = new_val
            changed += 1
    assert changed > 0, f"mutation matched zero rows for {col}"
    _write_csv(path, rows[0], rows[1:])


def _assert_no_paths_or_yearly_records(tc: unittest.TestCase, report: Mapping[str, Any], root: Path) -> None:
    raw = json.dumps(report, allow_nan=False)
    tc.assertNotIn(str(root), raw)
    tc.assertNotIn(root.as_posix(), raw)

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            tc.assertNotIn("/", node)
            tc.assertNotIn("\\", node)
            tc.assertNotIn(":", node)
        elif isinstance(node, list):
            tc.assertNotEqual(len(node), N_YEARS)
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(k)
                _walk(v)

    _walk(report)


@unittest.skipIf(np is None, "numpy is required")
class TestCheckPhysics(unittest.TestCase):
    """Comprehensive synthetic tests for ocean.check_physics."""

    _base_tmp: tempfile.TemporaryDirectory[str]
    _base_root: Path
    _base_info: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls._base_tmp = tempfile.TemporaryDirectory()
        cls._base_root = Path(cls._base_tmp.name) / "run_fast"
        cls._base_info = _build_synthetic_run(cls._base_root, n_boot=200)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._base_tmp.cleanup()

    def _clone_base(self) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        dst = Path(td.name) / "run"
        shutil.copytree(self._base_root, dst)
        return dst

    def test_pass_default_10000_boot_readonly_and_no_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_10k"
            _build_synthetic_run(root, n_boot=10000)
            before = _snapshot_tree(root)
            rc = cp.main(["--root", str(root)])
            self.assertEqual(rc, 0)
            out_path = root / "review" / "physics.json"
            self.assertTrue(out_path.is_file())
            after = _snapshot_tree(root)
            self.assertEqual(set(after.keys()) - set(before.keys()), {"review/physics.json"})
            for rel, sha in before.items():
                self.assertEqual(after[rel], sha)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["pass"])
            self.assertEqual(report["counts"]["failed"], 0)
            self.assertGreater(report["counts"]["total"], 0)
            self.assertLessEqual(report["max_abs_err"], 1e-6)
            self.assertEqual(report["bootstrap"]["n_boot"], 10000)
            self.assertTrue(report["bootstrap"]["meets_min_n_boot"])
            self.assertEqual(report["bootstrap"]["seed"], 20261226)
            self.assertEqual(report["bootstrap"]["block_len"], 3)
            _assert_no_paths_or_yearly_records(self, report, root)

    def test_pass_with_static_model_s(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_s"
            _build_synthetic_run(root, primary="B", static_required=True, n_boot=200)
            rc = cp.main(["--root", str(root), "--n-boot", "200"])
            self.assertEqual(rc, 0)
            report = json.loads((root / "review" / "physics.json").read_text(encoding="utf-8"))
            self.assertTrue(report["pass"])
            self.assertIn("S", report["models"])
            self.assertFalse(report["bootstrap"]["meets_min_n_boot"])

    def test_fail_cross_seed_and_cross_model_consistency(self) -> None:
        cases = (
            ("A", 43, "H", 1e-5, "H_mismatch"),
            ("C", 42, "S0", 1e-5, "S0_mismatch"),
            ("Hu", 46, "truth", 1e-5, "truth_mismatch"),
            ("B", 44, "base", 5e-4, "base_eval_mismatch"),
        )
        for model, seed, key, delta, expected_reason in cases:
            with self.subTest(model=model, seed=seed, key=key):
                root = self._clone_base()
                s_idx = SEEDS.index(seed)
                arrs = {k: v.copy() for k, v in self._base_info["phys_data"][model][s_idx].items()}
                arrs[key] = (arrs[key] + np.float32(delta)).astype(np.float32)
                _rewrite_sidecar_sha(root, model, seed, arrs)
                rc = cp.main(["--root", str(root), "--n-boot", "200"])
                self.assertEqual(rc, 1)
                report = json.loads((root / "review" / "physics.json").read_text(encoding="utf-8"))
                self.assertFalse(report["pass"])
                self.assertFalse(report["checks"]["consistency"]["pass"])
                reasons = [f["reason"] for f in report["checks"]["consistency"]["failures"]]
                self.assertIn(expected_reason, reasons)

    def test_fail_partial_corr_bias_and_missing_intercept(self) -> None:
        # Check non-zero-mean intercept sensitivity directly.
        h_v = self._base_info["h"][:, 0, 0]
        t_v = self._base_info["truth"][:, 0, 0]
        s_v = self._base_info["s0"][:, 0, 0]
        with_int = _ref_partial_qr_1d(h_v, t_v, s_v, intercept=True)
        no_int = _ref_partial_qr_1d(h_v, t_v, s_v, intercept=False)
        self.assertGreater(abs(no_int - with_int), 1e-3)

        root1 = self._clone_base()
        _mutate_csv(
            root1 / "diagnostics" / "cells.csv",
            lambda r: r["model"] == "A" and r["season"] == "1" and r["lead"] == "2",
            "partial_obs",
            repr(no_int),
        )
        self.assertEqual(cp.main(["--root", str(root1), "--n-boot", "200"]), 1)
        rep1 = json.loads((root1 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep1["pass"])
        self.assertFalse(rep1["checks"]["diagnostics_cells"]["pass"])

        root2 = self._clone_base()
        _mutate_csv(
            root2 / "diagnostics" / "cells.csv",
            lambda r: r["model"] == "Ham" and r["season"] == "1" and r["lead"] == "2",
            "partial_pred",
            repr(float(self._base_info["cell_tbl"]["Ham"]["partial_pred"][0, 0]) + 1e-4),
        )
        self.assertEqual(cp.main(["--root", str(root2), "--n-boot", "200"]), 1)
        rep2 = json.loads((root2 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep2["pass"])
        self.assertFalse(rep2["checks"]["diagnostics_cells"]["pass"])

        # Shift invariance and degenerate edge cases for _partial_corr_ols_1d.
        shifted = cp._partial_corr_ols_1d(h_v + 20.0, t_v - 15.0, s_v + 12.0)
        self.assertAlmostEqual(shifted, with_int, places=10)
        self.assertAlmostEqual(
            cp._partial_corr_ols_1d(h_v, t_v, np.full_like(s_v, 7.0)),
            _ref_pearson_1d(h_v, t_v),
            places=12,
        )
        self.assertTrue(np.isnan(cp._partial_corr_ols_1d(3.0 + 2.0 * s_v, t_v, s_v)))
        self.assertTrue(np.isnan(cp._partial_corr_ols_1d(np.full_like(h_v, 5.0), t_v, s_v)))

    def test_fail_directional_response_and_basin_swaps(self) -> None:
        cases = (
            ("diagnostics/cells.csv", lambda r: r["model"] == "B" and r["season"] == "2" and r["lead"] == "5", "heat_gain", "0.99", "diagnostics_cells"),
            ("diagnostics/cells.csv", lambda r: r["model"] == "B" and r["season"] == "2" and r["lead"] == "5", "tilt_gain", "-0.99", "diagnostics_cells"),
            ("diagnostics/cells.csv", lambda r: r["model"] == "A" and r["season"] == "3" and r["lead"] == "10", "indian_dr", "0.5", "diagnostics_cells"),
            ("diagnostics/bands.csv", lambda r: r["model"] == "C" and r["band"] == "13-23", "atlantic_drmse", "0.5", "diagnostics_bands"),
            ("diagnostics/cells.csv", lambda r: r["model"] == "Ham" and r["season"] == "1" and r["lead"] == "2", "heat_gain", "0.1", "diagnostics_cells"),
        )
        for rel, pred, col, val, sec in cases:
            with self.subTest(rel=rel, col=col):
                root = self._clone_base()
                _mutate_csv(root / rel, pred, col, val)
                self.assertEqual(cp.main(["--root", str(root), "--n-boot", "200"]), 1)
                rep = json.loads((root / "review" / "physics.json").read_text(encoding="utf-8"))
                self.assertFalse(rep["pass"])
                self.assertFalse(rep["checks"][sec]["pass"])

    def test_fail_analogs_count_diff_and_empty_subset(self) -> None:
        root1 = self._clone_base()
        _mutate_csv(
            root1 / "analogs" / "band_summary.csv",
            lambda r: r["subset"] == "all" and r["band"] == "2-6",
            "n_pairs",
            "999999",
        )
        self.assertEqual(cp.main(["--root", str(root1), "--n-boot", "200"]), 1)
        rep1 = json.loads((root1 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep1["checks"]["analogs_band_summary"]["pass"])

        root2 = self._clone_base()
        _mutate_csv(
            root2 / "analogs" / "band_summary.csv",
            lambda r: r["subset"] == "all" and r["band"] == "13-23",
            "diff_H",
            "9.99",
        )
        self.assertEqual(cp.main(["--root", str(root2), "--n-boot", "200"]), 1)
        rep2 = json.loads((root2 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep2["checks"]["analogs_band_summary"]["pass"])

        with tempfile.TemporaryDirectory() as td:
            root3 = Path(td) / "run_empty_cold"
            _build_synthetic_run(root3, n_boot=200, cold_empty=True)
            self.assertEqual(cp.main(["--root", str(root3), "--n-boot", "200"]), 0)
            _mutate_csv(
                root3 / "analogs" / "band_summary.csv",
                lambda r: r["subset"] == "cold" and r["band"] == "2-23",
                "diff_truth",
                "0.0",
            )
            self.assertEqual(cp.main(["--root", str(root3), "--n-boot", "200"]), 1)
            rep3 = json.loads((root3 / "review" / "physics.json").read_text(encoding="utf-8"))
            self.assertFalse(rep3["checks"]["analogs_band_summary"]["pass"])

    def test_fail_primary_bootstrap_ci_and_missing_rows(self) -> None:
        cases = (
            (lambda r: r["model"] == "B" and r["band"] == "2-6", "partial_pred_lo", "0.99"),
            (lambda r: r["model"] == "B" and r["band"] == "13-23", "heat_gain_hi", "-0.99"),
            (lambda r: r["model"] == "B" and r["band"] == "19-23", "tilt_gain_lo", "0.99"),
            (lambda r: r["model"] == "B" and r["band"] == "2-23", "partial_obs_undefined", "1"),
        )
        for pred, col, val in cases:
            with self.subTest(col=col):
                root = self._clone_base()
                _mutate_csv(root / "diagnostics" / "bands.csv", pred, col, val)
                self.assertEqual(cp.main(["--root", str(root), "--n-boot", "200"]), 1)
                rep = json.loads((root / "review" / "physics.json").read_text(encoding="utf-8"))
                self.assertFalse(rep["pass"])
                self.assertFalse(rep["checks"]["primary_bootstrap_ci"]["pass"])

        # Deleting a primary band row must fail both diagnostics_bands and primary_bootstrap_ci.
        root_del = self._clone_base()
        b_path = root_del / "diagnostics" / "bands.csv"
        with b_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        kept = [rows[0]] + [r for r in rows[1:] if not (r[0] == "B" and r[1] == "13-23")]
        _write_csv(b_path, kept[0], kept[1:])
        self.assertEqual(cp.main(["--root", str(root_del), "--n-boot", "200"]), 1)
        rep_del = json.loads((root_del / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_del["checks"]["diagnostics_bands"]["pass"])
        self.assertFalse(rep_del["checks"]["primary_bootstrap_ci"]["pass"])

        # Corrupting bands.csv header must also fail primary_bootstrap_ci (not vacuous pass).
        root_hdr = self._clone_base()
        b_path2 = root_hdr / "diagnostics" / "bands.csv"
        with b_path2.open("r", encoding="utf-8", newline="") as fh:
            rows2 = list(csv.reader(fh))
        rows2[0][0] = "wrong"
        _write_csv(b_path2, rows2[0], rows2[1:])
        self.assertEqual(cp.main(["--root", str(root_hdr), "--n-boot", "200"]), 1)
        rep_hdr = json.loads((root_hdr / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_hdr["checks"]["diagnostics_bands"]["pass"])
        self.assertFalse(rep_hdr["checks"]["primary_bootstrap_ci"]["pass"])

    def test_fail_sidecar_metadata_and_path_sanitization(self) -> None:
        # Bad sidecar sha256 + bad perturbation metadata.
        root1 = self._clone_base()
        js_p = root1 / "physical" / "A" / "42.json"
        meta = json.loads(js_p.read_text(encoding="utf-8"))
        meta["sha256"] = "0" * 64
        meta["perturbations"]["delta"] = 0.3
        meta["checks"]["donor_year_shift"] = 16
        _write_json(js_p, meta)
        self.assertEqual(cp.main(["--root", str(root1), "--n-boot", "200"]), 1)
        rep1 = json.loads((root1 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep1["checks"]["physical_artifacts"]["pass"])

        # Unexpected physical/S when static_required is False.
        root2 = self._clone_base()
        (root2 / "physical" / "S").mkdir(parents=True, exist_ok=True)
        self.assertEqual(cp.main(["--root", str(root2), "--n-boot", "200"]), 1)
        rep2 = json.loads((root2 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep2["checks"]["physical_artifacts"]["pass"])

        # Missing selection.json still writes review/physics.json with pass=False.
        root3 = self._clone_base()
        (root3 / "selection.json").unlink()
        self.assertEqual(cp.main(["--root", str(root3), "--n-boot", "200"]), 1)
        rep3 = json.loads((root3 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep3["pass"])
        self.assertFalse(rep3["checks"]["metadata"]["pass"])
        _assert_no_paths_or_yearly_records(self, rep3, root3)

        # Path-like value injected into CSV model column must be sanitized out of physics.json.
        root4 = self._clone_base()
        _mutate_csv(
            root4 / "diagnostics" / "cells.csv",
            lambda r: r["model"] == "A" and r["season"] == "1" and r["lead"] == "2",
            "model",
            "D:/secret/leak",
        )
        self.assertEqual(cp.main(["--root", str(root4), "--n-boot", "200"]), 1)
        rep4 = json.loads((root4 / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep4["pass"])
        _assert_no_paths_or_yearly_records(self, rep4, root4)

    def test_independence_and_numpy121_compatibility(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "ocean" / "check_physics.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name == "ocean" or alias.name.startswith("ocean."))
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                mod = node.module or ""
                self.assertFalse(mod == "ocean" or mod.startswith("ocean."))
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("percentile", "quantile"):
                    kw_names = {kw.arg for kw in node.keywords}
                    self.assertNotIn("method", kw_names)
            self.assertNotEqual(node.__class__.__name__, "Match")

    def test_review_regressions_sidecar_summary_nan_overflow_and_chosen(self) -> None:
        # 1. Sidecar keys containing unhashable dict must not crash; must write report and return 1.
        root_k = self._clone_base()
        js_k = root_k / "physical" / "A" / "42.json"
        meta_k = json.loads(js_k.read_text(encoding="utf-8"))
        meta_k["keys"] = [{}]
        _write_json(js_k, meta_k)
        self.assertEqual(cp.main(["--root", str(root_k), "--n-boot", "200"]), 1)
        rep_k = json.loads((root_k / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_k["pass"])
        self.assertFalse(rep_k["checks"]["physical_artifacts"]["pass"])
        self.assertIn("meta_keys_mismatch", [f["reason"] for f in rep_k["checks"]["physical_artifacts"]["failures"]])
        _assert_no_paths_or_yearly_records(self, rep_k, root_k)

        # 2. Non-dict digests/checks/perturbations/masks and heat/tilt must fail.
        for field_name, bad_val in (
            ("digests", []),
            ("checks", "bad"),
            ("perturbations", None),
            ("masks", 123),
        ):
            with self.subTest(sidecar_field=field_name):
                root_nd = self._clone_base()
                js_nd = root_nd / "physical" / "A" / "42.json"
                meta_nd = json.loads(js_nd.read_text(encoding="utf-8"))
                meta_nd[field_name] = bad_val
                _write_json(js_nd, meta_nd)
                self.assertEqual(cp.main(["--root", str(root_nd), "--n-boot", "200"]), 1)
                rep_nd = json.loads((root_nd / "review" / "physics.json").read_text(encoding="utf-8"))
                self.assertFalse(rep_nd["checks"]["physical_artifacts"]["pass"])

        for sub_name in ("heat", "tilt"):
            with self.subTest(perturb_sub=sub_name):
                root_sub = self._clone_base()
                js_sub = root_sub / "physical" / "A" / "42.json"
                meta_sub = json.loads(js_sub.read_text(encoding="utf-8"))
                meta_sub["perturbations"][sub_name] = []
                _write_json(js_sub, meta_sub)
                self.assertEqual(cp.main(["--root", str(root_sub), "--n-boot", "200"]), 1)
                rep_sub = json.loads((root_sub / "review" / "physics.json").read_text(encoding="utf-8"))
                self.assertFalse(rep_sub["checks"]["physical_artifacts"]["pass"])

        # 3. eval/summary.json missing paths or ham_check={} must fail metadata.
        for case_name, mutate_fn in (
            ("missing_predictions_path", lambda d: d.pop("predictions_path", None)),
            ("missing_freeze_path", lambda d: d.pop("freeze_path", None)),
            ("empty_ham_check", lambda d: d.__setitem__("ham_check", {})),
        ):
            with self.subTest(eval_summary=case_name):
                root_es = self._clone_base()
                es_p = root_es / "eval" / "summary.json"
                es = json.loads(es_p.read_text(encoding="utf-8"))
                mutate_fn(es)
                _write_json(es_p, es)
                self.assertEqual(cp.main(["--root", str(root_es), "--n-boot", "200"]), 1)
                rep_es = json.loads((root_es / "review" / "physics.json").read_text(encoding="utf-8"))
                self.assertFalse(rep_es["checks"]["metadata"]["pass"])
                self.assertIn("eval_summary_mismatch", [f["reason"] for f in rep_es["checks"]["metadata"]["failures"]])

        # 4. _check_opt_float rejects raw="" vs exp=inf and marks diff_overflow with nonfinite_error.
        tr_inf = cp._Tracker()
        cp._check_opt_float(tr_inf, "diagnostics_cells", "", float("inf"), 1e-6)
        ok_i, _, mx_i, nf_i, ch_i = tr_inf.done()
        self.assertFalse(ok_i)
        self.assertTrue(nf_i)
        self.assertIsNone(mx_i)
        self.assertEqual(ch_i["diagnostics_cells"]["failures"][0]["reason"], "non_finite_expected")

        tr_ov = cp._Tracker()
        cp._check_opt_float(tr_ov, "diagnostics_cells", "1e308", -1e308, 1e-6)
        ok_o, _, mx_o, nf_o, ch_o = tr_ov.done()
        self.assertFalse(ok_o)
        self.assertTrue(nf_o)
        self.assertIsNone(mx_o)
        self.assertEqual(ch_o["diagnostics_cells"]["failures"][0]["reason"], "diff_overflow")

        # 5. End-to-end float64 overflow in consistency check must set nonfinite_error and max_abs_err=None.
        root_ov = self._clone_base()
        a42 = {k: v.copy() for k, v in self._base_info["phys_data"]["A"][0].items()}
        a43 = {k: v.copy() for k, v in self._base_info["phys_data"]["A"][1].items()}
        a42["H"] = np.full(a42["H"].shape, 1e308, dtype=np.float64)
        a43["H"] = np.full(a43["H"].shape, -1e308, dtype=np.float64)
        _rewrite_sidecar_sha(root_ov, "A", 42, a42)
        _rewrite_sidecar_sha(root_ov, "A", 43, a43)
        self.assertEqual(cp.main(["--root", str(root_ov), "--n-boot", "200"]), 1)
        rep_ov = json.loads((root_ov / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_ov["pass"])
        self.assertTrue(rep_ov["nonfinite_error"])
        self.assertIsNone(rep_ov["max_abs_err"])
        self.assertTrue(rep_ov["checks"]["consistency"]["nonfinite_error"])
        self.assertIsNone(rep_ov["checks"]["consistency"]["max_abs_err"])
        self.assertIn("diff_overflow", [f["reason"] for f in rep_ov["checks"]["consistency"]["failures"]])

        # 6. eval/predictions.npz containing NaN must fail and still write strictly finite JSON.
        root_nan = self._clone_base()
        nan_arrays = {k: v.copy() for k, v in self._base_info["eval_arrays"].items()}
        nan_arrays["truth"][0, 0, 0] = np.float32(np.nan)
        np.savez(root_nan / "eval" / "predictions.npz", **nan_arrays)
        self.assertEqual(cp.main(["--root", str(root_nan), "--n-boot", "200"]), 1)
        raw_nan = (root_nan / "review" / "physics.json").read_text(encoding="utf-8")

        def _reject_const(tok: str) -> Any:
            raise AssertionError(f"non-finite JSON constant: {tok}")

        rep_nan = json.loads(raw_nan, parse_constant=_reject_const)
        self.assertFalse(rep_nan["pass"])
        self.assertFalse(rep_nan["checks"]["metadata"]["pass"])
        _assert_no_paths_or_yearly_records(self, rep_nan, root_nan)

        # 7. selection.chosen vs freeze.chosen / refit / sidecar epoch/step mismatches must fail.
        def _sync_summary_freeze(run_dir: Path, frz_sha_new: str) -> None:
            es_path = run_dir / "eval" / "summary.json"
            es_obj = json.loads(es_path.read_text(encoding="utf-8"))
            es_obj["freeze_sha256"] = frz_sha_new
            _write_json(es_path, es_obj)

        root_fc = self._clone_base()
        frz_p = root_fc / "freeze.json"
        frz = json.loads(frz_p.read_text(encoding="utf-8"))
        frz["chosen"] = {m: {"epoch": 8, "step": 72, "rmse": 0.5} for m in ("A", "B", "C", "Hu")}
        frz["chosen"]["A"]["epoch"] = 4
        _sync_summary_freeze(root_fc, _write_json(frz_p, frz))
        self.assertEqual(cp.main(["--root", str(root_fc), "--n-boot", "200"]), 1)
        rep_fc = json.loads((root_fc / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_fc["checks"]["metadata"]["pass"])
        self.assertIn("freeze_mismatch", [f["reason"] for f in rep_fc["checks"]["metadata"]["failures"]])

        root_fr = self._clone_base()
        frz_p2 = root_fr / "freeze.json"
        frz2 = json.loads(frz_p2.read_text(encoding="utf-8"))
        frz2["refit"]["A"]["42"]["step"] = 24
        _sync_summary_freeze(root_fr, _write_json(frz_p2, frz2))
        self.assertEqual(cp.main(["--root", str(root_fr), "--n-boot", "200"]), 1)
        rep_fr = json.loads((root_fr / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_fr["checks"]["metadata"]["pass"])
        self.assertIn("freeze_mismatch", [f["reason"] for f in rep_fr["checks"]["metadata"]["failures"]])

        root_sc = self._clone_base()
        js_sc = root_sc / "physical" / "A" / "42.json"
        meta_sc = json.loads(js_sc.read_text(encoding="utf-8"))
        meta_sc["epoch"] = 12
        meta_sc["step"] = 72
        _write_json(js_sc, meta_sc)
        self.assertEqual(cp.main(["--root", str(root_sc), "--n-boot", "200"]), 1)
        rep_sc = json.loads((root_sc / "review" / "physics.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_sc["checks"]["physical_artifacts"]["pass"])
        self.assertIn("meta_epoch_mismatch", [f["reason"] for f in rep_sc["checks"]["physical_artifacts"]["failures"]])

        # 8. Negative --seed must be rejected by CLI and Python API.
        with self.assertRaises(ValueError):
            cp.check_physics(self._base_root, n_boot=200, seed=-1)
        with self.assertRaises(SystemExit) as ctx:
            cp.main(["--root", str(self._base_root), "--seed", "-1"])
        self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
