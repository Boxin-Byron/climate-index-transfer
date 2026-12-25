"""Independent replay for scripts/grid_aux.py (23 leads x 12 seasons).
Reconstructs windows, cutoffs, augmented-LS ridge fits, metrics, and circular
block bootstrap CIs. Lazily imports only ``scripts.grid_aux.load_sources``.
"""

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

FIRST_YEAR, LAST_YEAR, EVAL_FIRST, EVAL_LAST = 1984, 2017, 2000, 2017
N_LEADS, N_MONTHS, N_YEARS, N_EVAL, EVAL_OFFSET = 23, 12, 34, 18, 16
ATM_KEYS: Tuple[str, ...] = (
    "soi_mam",
    "slp_grad_mam",
    "olr_w_mam",
    "olr_c_mam",
    "olr_e_mam",
    "olr_idx_mam",
)
EXP_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("B0_raw", (), "raw"),
    ("B0_cal", ("ocean",), "ridge"),
    ("B1_soi", ("ocean", "soi_mam"), "ridge"),
    ("B2_slp", ("ocean", "slp_grad_mam"), "ridge"),
    ("B3_olr_boxes", ("ocean", "olr_w_mam", "olr_c_mam", "olr_e_mam"), "ridge"),
    ("B3_olr_index", ("ocean", "olr_idx_mam"), "ridge"),
    (
        "B4_joint",
        ("ocean", "soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam"),
        "ridge",
    ),
    (
        "B4_joint_negctrl",
        ("ocean", "soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam"),
        "negctrl",
    ),
    ("B12_pressure", ("ocean", "soi_mam", "slp_grad_mam"), "ridge"),
)
EXP_NAMES: Tuple[str, ...] = tuple(s[0] for s in EXP_SPECS)
N_EXP, RAW_IDX, CAL_IDX = len(EXP_SPECS), 0, 1
DEFAULT_ALPHA, DEFAULT_N_BOOT, DEFAULT_SEED = 0.1, 10000, 20260417
BLOCK_LEN, BOOT_CHUNK, NPZ_ATOL, CSV_ATOL = 3, 500, 1e-8, 1e-7
CELLS_HEADER = (
    "lead",
    "month",
    "experiment",
    "n",
    "rmse",
    "r",
    "mae",
    "bias",
    "delta_raw",
    "delta_cal",
)
LEADS_HEADER = (
    "lead",
    "experiment",
    "cells",
    "n_mean",
    "rmse",
    "delta_raw",
    "raw_lo",
    "raw_hi",
    "delta_cal",
    "cal_lo",
    "cal_hi",
)


def _np() -> Any:
    import numpy as np

    return np


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _is_int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, int)


def _load_sources(external_dir: Path, audit_csv: Path) -> Dict[str, Dict[int, Optional[float]]]:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from scripts.grid_aux import load_sources

        monthly, _ = load_sources(Path(external_dir), Path(audit_csv))
    except Exception:
        raise ValueError("Source loading or audit failed") from None
    return monthly


def ym_to_stamp(year: int, month: int) -> int:
    """Convert (year, month) to month index matching nino_auxiliary.stamp."""
    _need(
        _is_int(year) and _is_int(month) and 1 <= month <= 12,
        f"Invalid (year, month): {(year, month)!r}",
    )
    return 12 * year + (month - 1)


def shift_ym(year: int, month: int, delta: int) -> Tuple[int, int]:
    """Shift (year, month) by delta months across year boundaries."""
    ym_to_stamp(year, month)
    _need(_is_int(delta), f"Invalid month shift: {delta!r}")
    dy, m0 = divmod((month - 1) + delta, 12)
    return year + dy, m0 + 1


def build_cell_calendar(
    lead: int, month: int, year: int
) -> Tuple[Tuple[int, int], Tuple[Tuple[int, int], ...], Tuple[int, int]]:
    """Return (ocean_cutoff_ym, atm_window_3_yms, release_ym)."""
    _need(_is_int(lead) and 1 <= lead <= N_LEADS, f"Invalid lead: {lead!r}")
    ym_to_stamp(year, month)
    o = shift_ym(year, month, -max(1, lead - 1))
    return (
        o,
        (shift_ym(*o, -3), shift_ym(*o, -2), shift_ym(*o, -1)),
        shift_ym(year, month, 2 if lead == 1 else 3),
    )


def eligible_train_years(lead: int, month: int, eval_year: int) -> List[int]:
    """Training years in 1984..eval_year-2 released by eval ocean cutoff."""
    o, _, _ = build_cell_calendar(lead, month, eval_year)
    cut_st, n_t = ym_to_stamp(*o), (2 if lead == 1 else 3)
    return [
        y
        for y in range(FIRST_YEAR, eval_year - 1)
        if ym_to_stamp(*shift_ym(y, month, n_t)) <= cut_st
    ]


def build_features(monthly: Mapping[str, Mapping[int, Optional[float]]]) -> Any:
    """Build float64 [6, 23, 12, 34] window means prior to ocean cutoff."""
    np = _np()
    feats = np.full((len(ATM_KEYS), N_LEADS, N_MONTHS, N_YEARS), np.nan, dtype=np.float64)
    for j, key in enumerate(ATM_KEYS):
        _need(key in monthly, f"Missing atmospheric predictor: {key}")
        src = monthly[key]
        for li, k, yi in itertools.product(range(N_LEADS), range(N_MONTHS), range(N_YEARS)):
            _, win, _ = build_cell_calendar(li + 1, k + 1, FIRST_YEAR + yi)
            sts = [ym_to_stamp(wy, wm) for wy, wm in win]
            _need(all(st in src for st in sts), f"Month outside calendar for {key}")
            raws = [src[st] for st in sts]
            if all(
                r is not None and not isinstance(r, bool) and math.isfinite(float(r)) for r in raws
            ):
                feats[j, li, k, yi] = (float(raws[0]) + float(raws[1]) + float(raws[2])) / 3.0
    return feats


def solve_ridge_lstsq(
    x_train: Any, y_train: Any, x_test: Any, alpha: float = DEFAULT_ALPHA
) -> float:
    """Unpenalized-intercept ridge via augmented least squares."""
    np = _np()
    x_tr, y_tr, x_te = (
        np.asarray(x_train, np.float64),
        np.asarray(y_train, np.float64),
        np.asarray(x_test, np.float64),
    )
    _need(x_tr.ndim == 2 and y_tr.ndim == 1, "x_train must be 2D and y_train must be 1D")
    n, p = x_tr.shape
    _need(
        n >= 2 and p >= 1 and y_tr.shape == (n,) and x_te.shape == (p,),
        "Invalid ridge array shapes",
    )
    _need(
        not isinstance(alpha, bool) and math.isfinite(alpha) and alpha > 0.0,
        "alpha must be finite and positive",
    )
    _need(
        bool(np.all(np.isfinite(x_tr)) and np.all(np.isfinite(y_tr)) and np.all(np.isfinite(x_te))),
        "Non-finite ridge input",
    )
    mu, sd = np.mean(x_tr, axis=0, dtype=np.float64), np.std(x_tr, axis=0, ddof=0, dtype=np.float64)
    _need(
        bool(np.all(np.isfinite(sd)) and np.all(sd > 0.0)),
        "Zero or non-finite training std in ridge",
    )
    x_tr_s, x_te_s = (x_tr - mu) / sd, (x_te - mu) / sd
    a_mat = np.vstack(
        [
            np.hstack([np.ones((n, 1)), x_tr_s]),
            np.hstack([np.zeros((p, 1)), math.sqrt(n * float(alpha)) * np.eye(p)]),
        ]
    )
    theta, *_ = np.linalg.lstsq(a_mat, np.concatenate([y_tr, np.zeros(p)]), rcond=None)
    _need(bool(np.all(np.isfinite(theta))), "Non-finite ridge solution")
    pred = float(theta[0] + np.dot(x_te_s, theta[1:]))
    _need(math.isfinite(pred), "Non-finite ridge prediction")
    return pred


def recompute_grid(
    truth: Any, post: Any, feats: Any, alpha: float = DEFAULT_ALPHA
) -> Tuple[Any, Any, Any]:
    """Recompute pred [23,12,9,18], avail [23,12,18], and n_train [23,12,18]."""
    np = _np()
    _need(
        truth.shape == post.shape == (N_LEADS, N_MONTHS, N_YEARS)
        and feats.shape == (len(ATM_KEYS), N_LEADS, N_MONTHS, N_YEARS),
        "Invalid input shapes",
    )
    pred = np.full((N_LEADS, N_MONTHS, N_EXP, N_EVAL), np.nan, dtype=np.float64)
    avail, n_train = (
        np.zeros((N_LEADS, N_MONTHS, N_EVAL), bool),
        np.zeros((N_LEADS, N_MONTHS, N_EVAL), np.int64),
    )
    for li in range(N_LEADS):
        for k in range(N_MONTHS):
            valid = (
                np.isfinite(truth[li, k])
                & np.isfinite(post[li, k])
                & np.all(np.isfinite(feats[:, li, k, :]), axis=0)
            )
            pool = {
                "ocean": post[li, k],
                **{key: feats[j, li, k] for j, key in enumerate(ATM_KEYS)},
            }
            mats = {
                xi: np.column_stack([pool[c] for c in cols])
                for xi, (_, cols, mode) in enumerate(EXP_SPECS)
                if mode != "raw"
            }
            for ei in range(N_EVAL):
                year, yi = EVAL_FIRST + ei, EVAL_OFFSET + ei
                if not valid[yi]:
                    continue
                tr_idx = [
                    y - FIRST_YEAR
                    for y in eligible_train_years(li + 1, k + 1, year)
                    if valid[y - FIRST_YEAR]
                ]
                _need(
                    len(tr_idx) >= 2,
                    f"Fewer than 2 training samples at L={li + 1} M={k + 1} Y={year}",
                )
                avail[li, k, ei], n_train[li, k, ei], y_tr = True, len(tr_idx), truth[li, k, tr_idx]
                for xi, (_, _, mode) in enumerate(EXP_SPECS):
                    if mode == "raw":
                        pred[li, k, xi, ei] = post[li, k, yi]
                        continue
                    x_tr = mats[xi][tr_idx].copy()
                    if mode == "negctrl":
                        _need(x_tr.shape[1] >= 2, "Negative control needs >= 1 auxiliary column")
                        x_tr[:, 1:] = np.vstack([x_tr[-1:, 1:], x_tr[:-1, 1:]])
                    pred[li, k, xi, ei] = solve_ridge_lstsq(x_tr, y_tr, mats[xi][yi], alpha)
    return pred, avail, n_train


def compute_metrics(truth_eval: Any, pred: Any, avail: Any) -> Tuple[Any, Any]:
    """Return n_cell [23,12] and metrics [23,12,9,6] (rmse,r,mae,bias,d_raw,d_cal)."""
    np = _np()
    n_cell, metrics = (
        np.zeros((N_LEADS, N_MONTHS), np.int64),
        np.zeros((N_LEADS, N_MONTHS, N_EXP, 6), np.float64),
    )
    for li in range(N_LEADS):
        for k in range(N_MONTHS):
            mask = avail[li, k]
            _need(int(mask.sum()) >= 2, f"Fewer than 2 valid test years at L={li + 1} M={k + 1}")
            n_cell[li, k], t = int(mask.sum()), truth_eval[li, k, mask]
            tc = t - np.mean(t, dtype=np.float64)
            tt = float(np.sum(tc * tc, dtype=np.float64))
            for e in range(N_EXP):
                p = pred[li, k, e, mask]
                _need(bool(np.all(np.isfinite(p))), "Non-finite prediction on available test year")
                err, pc = p - t, p - np.mean(p, dtype=np.float64)
                den = float(np.sqrt(tt * float(np.sum(pc * pc, dtype=np.float64))))
                _need(
                    math.isfinite(den) and den > 0.0, "Zero or non-finite denominator for Pearson r"
                )
                metrics[li, k, e, :4] = (
                    float(np.sqrt(np.mean(err * err))),
                    float(np.sum(tc * pc) / den),
                    float(np.mean(np.abs(err))),
                    float(np.mean(err)),
                )
            rm = metrics[li, k, :, 0]
            metrics[li, k, :, 4], metrics[li, k, :, 5] = rm - rm[RAW_IDX], rm - rm[CAL_IDX]
            metrics[li, k, RAW_IDX, 4], metrics[li, k, CAL_IDX, 5] = 0.0, 0.0
    return n_cell, metrics


def compute_group_stats(n_cell: Any, rmse_cell: Any) -> List[Tuple[str, int, float, Any, Any, Any]]:
    """Equal-weight group summaries for leads 1..23 and overall 2-23."""
    np, out = _np(), []
    for label, sl in [(str(li + 1), slice(li, li + 1)) for li in range(N_LEADS)] + [
        ("2-23", slice(1, N_LEADS))
    ]:
        blk, rm = rmse_cell[sl], rmse_cell[sl].reshape(-1, N_EXP).mean(axis=0)
        d_raw, d_cal = rm - rm[RAW_IDX], rm - rm[CAL_IDX]
        d_raw[RAW_IDX], d_cal[CAL_IDX] = 0.0, 0.0
        out.append(
            (label, int(blk.shape[0] * blk.shape[1]), float(np.mean(n_cell[sl])), rm, d_raw, d_cal)
        )
    return out


def _delta_ci_block(rm: Any) -> Any:
    np = _np()
    out = np.empty((N_EXP, 2, 2), dtype=np.float64)
    for ri, ref in enumerate((RAW_IDX, CAL_IDX)):
        lo, hi = np.percentile(rm - rm[:, ref : ref + 1], [2.5, 97.5], axis=0)
        out[:, ri, 0], out[:, ri, 1], out[ref, ri, :] = lo, hi, 0.0
    return out


def bootstrap_cis(
    sq_err: Any,
    avail: Any,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    chunk: int = BOOT_CHUNK,
) -> Any:
    """Batched circular block bootstrap CIs [24, 9, 2, 2] matching RandomState([seed, 3])."""
    np = _np()
    _need(
        _is_int(n_boot)
        and n_boot >= 1
        and _is_int(chunk)
        and chunk >= 1
        and _is_int(seed)
        and 0 <= seed < 2**32,
        "Invalid bootstrap parameters",
    )
    rng, n_blocks = np.random.RandomState([seed, BLOCK_LEN]), (N_EVAL + BLOCK_LEN - 1) // BLOCK_LEN
    offsets, mask_f = (
        np.arange(BLOCK_LEN, dtype=np.int64)[None, None, :],
        np.asarray(avail, np.float64),
    )
    lead_rm, overall_rm = (
        np.empty((N_LEADS, n_boot, N_EXP), np.float64),
        np.zeros((n_boot, N_EXP), np.float64),
    )
    for s in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s)
        idx = ((rng.randint(0, N_EVAL, size=(b, n_blocks))[:, :, None] + offsets) % N_EVAL).reshape(
            b, -1
        )[:, :N_EVAL]
        for li in range(N_LEADS):
            den = mask_f[li][:, idx].sum(axis=-1)
            _need(not bool(np.any(den <= 0.0)), f"Bootstrap draw has no valid years at L={li + 1}")
            rm = np.sqrt(sq_err[li][:, :, idx].sum(axis=-1) / den[:, None, :]).mean(axis=0).T
            lead_rm[li, s : s + b] = rm
            if li >= 1:
                overall_rm[s : s + b] += rm
    ci = np.empty((N_LEADS + 1, N_EXP, 2, 2), dtype=np.float64)
    for li in range(N_LEADS):
        ci[li] = _delta_ci_block(lead_rm[li])
    ci[N_LEADS] = _delta_ci_block(overall_rm / float(N_LEADS - 1))
    return ci


def _parse_int(text: str, label: str) -> int:
    s = text.strip()
    try:
        val = int(s)
    except ValueError:
        raise ValueError(f"Invalid integer in {label}") from None
    _need(str(val) == s, f"Non-canonical integer in {label}")
    return val


def _parse_float(text: str, label: str) -> float:
    try:
        val = float(text.strip())
    except ValueError:
        raise ValueError(f"Invalid float in {label}") from None
    _need(math.isfinite(val), f"Non-finite float in {label}")
    return val


def _check_float_row(
    row: Sequence[str], start: int, exp_vals: Sequence[float], names: Sequence[str], label: str
) -> Tuple[float, int]:
    diffs = [
        abs(_parse_float(row[start + j], f"{label}.{names[start + j]}") - float(ev))
        for j, ev in enumerate(exp_vals)
    ]
    _need(
        all(math.isfinite(d) and d <= CSV_ATOL for d in diffs),
        f"{label} mismatch exceeds tolerance",
    )
    return max(diffs, default=0.0), len(diffs)


def _check_arrays(npz_path: Path, truth_eval: Any, pred: Any, avail: Any, n_train: Any) -> float:
    np = _np()
    with np.load(str(npz_path), allow_pickle=False) as d:
        _need(
            set(d.files) == {"truth", "pred", "avail", "n_train", "eval_years", "experiments"},
            "Unexpected keys in yearly_arrays.npz",
        )
        got_t, got_p, got_a, got_nt, got_ey, got_ex = (
            d["truth"],
            d["pred"],
            d["avail"],
            d["n_train"],
            d["eval_years"],
            d["experiments"],
        )
    _need(
        got_ey.ndim == 1
        and bool(np.issubdtype(got_ey.dtype, np.integer))
        and bool(np.array_equal(got_ey, np.arange(EVAL_FIRST, EVAL_LAST + 1))),
        "eval_years mismatch",
    )
    names = (
        tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in got_ex.tolist())
        if got_ex.ndim == 1 and got_ex.dtype.kind in ("U", "S")
        else ()
    )
    _need(names == EXP_NAMES, "experiments mismatch")
    _need(
        got_t.dtype == np.float64
        and got_t.shape == truth_eval.shape
        and bool(np.all(np.isfinite(got_t))),
        "Invalid truth array",
    )
    _need(
        got_a.dtype == np.bool_
        and got_a.shape == avail.shape
        and bool(np.array_equal(got_a, avail)),
        "avail mismatch",
    )
    _need(
        bool(np.issubdtype(got_nt.dtype, np.integer))
        and got_nt.shape == n_train.shape
        and bool(np.array_equal(got_nt, n_train))
        and bool(np.all(got_nt[~avail] == 0)),
        "n_train mismatch",
    )
    _need(got_p.dtype == np.float64 and got_p.shape == pred.shape, "Invalid pred dtype or shape")
    mask4 = np.broadcast_to(avail[:, :, None, :], got_p.shape)
    _need(
        bool(np.all(np.isnan(got_p[~mask4])) and np.all(np.isfinite(got_p[mask4]))),
        "pred finite/NaN mask mismatch",
    )
    max_d = max(
        float(np.max(np.abs(got_t - truth_eval))),
        float(np.max(np.abs(got_p[mask4] - pred[mask4]))) if np.any(mask4) else 0.0,
    )
    _need(
        math.isfinite(max_d) and max_d <= NPZ_ATOL,
        "yearly_arrays.npz numeric mismatch exceeds tolerance",
    )
    return max_d


def _check_csvs(
    scores_dir: Path,
    n_cell: Any,
    metrics: Any,
    groups: Sequence[Tuple[str, int, float, Any, Any, Any]],
    ci: Any,
) -> Tuple[float, int]:
    max_d, items = 0.0, 0
    for name, header, n_rows in (
        ("cells.csv", CELLS_HEADER, N_LEADS * N_MONTHS * N_EXP),
        ("leads.csv", LEADS_HEADER, (N_LEADS + 1) * N_EXP),
    ):
        with (scores_dir / name).open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        _need(
            bool(rows) and tuple(rows[0]) == header and len(rows) - 1 == n_rows,
            f"{name} header or row count mismatch",
        )
        for ri, row in enumerate(rows[1:]):
            _need(len(row) == len(header), f"{name} column count mismatch")
            if name == "cells.csv":
                li, k, e = ri // (N_MONTHS * N_EXP), (ri // N_EXP) % N_MONTHS, ri % N_EXP
                _need(
                    (_parse_int(row[0], "cells.lead"), _parse_int(row[1], "cells.month"), row[2])
                    == (li + 1, k + 1, EXP_NAMES[e])
                    and _parse_int(row[3], "cells.n") == int(n_cell[li, k]),
                    "cells.csv key or n mismatch",
                )
                d_row, n_row = _check_float_row(
                    row, 4, metrics[li, k, e], CELLS_HEADER, "cells.csv"
                )
            else:
                gi, e = ri // N_EXP, ri % N_EXP
                label, cells, n_mean, rm, d_raw, d_cal = groups[gi]
                _need(
                    row[0] == label
                    and row[1] == EXP_NAMES[e]
                    and _parse_int(row[2], "leads.cells") == cells,
                    "leads.csv key mismatch",
                )
                d_row, n_row = _check_float_row(
                    row,
                    3,
                    (
                        n_mean,
                        rm[e],
                        d_raw[e],
                        ci[gi, e, 0, 0],
                        ci[gi, e, 0, 1],
                        d_cal[e],
                        ci[gi, e, 1, 0],
                        ci[gi, e, 1, 1],
                    ),
                    LEADS_HEADER,
                    "leads.csv",
                )
            max_d, items = max(max_d, d_row), items + n_row
    return max_d, items


def verify_run(
    grid_path: Path,
    scores_dir: Path,
    external_dir: Optional[Path] = None,
    audit_csv: Optional[Path] = None,
    monthly: Optional[Mapping[str, Mapping[int, Optional[float]]]] = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    chunk: int = BOOT_CHUNK,
) -> Dict[str, Any]:
    """Independently replay and verify yearly_arrays.npz, cells.csv, and leads.csv."""
    np, grid_path, scores_dir = _np(), Path(grid_path), Path(scores_dir)
    with np.load(str(grid_path), allow_pickle=False) as g:
        _need("truth" in g.files and "post" in g.files, "grid.npz missing truth or post")
        truth, post = g["truth"], g["post"]
    for name, arr in (("truth", truth), ("post", post)):
        _need(
            arr.dtype == np.float64
            and arr.shape == (N_LEADS, N_MONTHS, N_YEARS)
            and bool(np.all(np.isfinite(arr))),
            f"Invalid grid.npz array: {name}",
        )
    _need(float(np.ptp(truth)) > 0.0, "grid.npz truth is constant")
    if monthly is None:
        monthly = _load_sources(
            Path("data/external") if external_dir is None else Path(external_dir),
            Path("results/nino34/source_audit.csv") if audit_csv is None else Path(audit_csv),
        )
    pred, avail, n_train = recompute_grid(truth, post, build_features(monthly), DEFAULT_ALPHA)
    truth_eval = truth[:, :, EVAL_OFFSET:]
    d_npz = _check_arrays(scores_dir / "yearly_arrays.npz", truth_eval, pred, avail, n_train)
    n_cell, metrics = compute_metrics(truth_eval, pred, avail)
    groups = compute_group_stats(n_cell, metrics[:, :, :, 0])
    ci = bootstrap_cis(
        np.where(avail[:, :, None, :], (pred - truth_eval[:, :, None, :]) ** 2, 0.0),
        avail,
        n_boot=n_boot,
        seed=seed,
        chunk=chunk,
    )
    d_csv, items = _check_csvs(scores_dir, n_cell, metrics, groups, ci)
    max_d, valid_cy = max(d_npz, d_csv), int(avail.sum())
    _need(math.isfinite(max_d), "Non-finite max_abs_diff")
    return {
        "cells": N_LEADS * N_MONTHS,
        "valid_cell_years": valid_cy,
        "missing_cell_years": int(avail.size - valid_cy),
        "predictions": valid_cy * N_EXP,
        "max_abs_diff": max_d,
        "score_items": items,
        "status": "PASS",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Independent replay verifier for grid_aux outputs.")
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--external-dir", type=Path, default=Path("data/external"))
    p.add_argument("--audit-csv", type=Path, default=Path("results/nino34/source_audit.csv"))
    args = p.parse_args(argv)
    try:
        res = verify_run(args.grid, args.scores, args.external_dir, args.audit_csv)
    except OSError:
        print("FAIL: io_error")
        return 1
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"FAIL: {exc}")
        return 1
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}")
        return 1
    print(
        f"cells={res['cells']} valid_cell_years={res['valid_cell_years']} missing_cell_years={res['missing_cell_years']} predictions={res['predictions']} max_abs_diff={res['max_abs_diff']:.3e} score_items={res['score_items']} status=PASS"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
