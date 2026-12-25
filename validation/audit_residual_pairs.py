"""Read-only audit of residual paired.csv and interaction.csv contrasts."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from validation.audit_joint_contrasts import (  # noqa: E402
    ADAPTER_SEEDS,
    BOOTSTRAP_SEED,
    DEFAULT_DRAWS,
    OCEAN_SEEDS,
    PRED_HEADER,
    PRIMARY_STEP,
    RAW_TOL,
    SEASONS,
    STAT_TOL,
    TRUTH_TOL,
    YEARS,
    _parse_float,
    _parse_int,
    _read_csv_checked,
    block_weights,
    weighted_rmse_r,
)

DRAWS, SEED, TOL, BLOCK_YEARS = DEFAULT_DRAWS, BOOTSTRAP_SEED, STAT_TOL, 3
SEASON_LABELS = SEASONS + ("ALL",)
RESIDUAL_VARIANTS = ("ocean", "joint", "both", "shift", "both_shift")
POOLED_VARIANTS = ("ocean", "joint", "both")
PAIRED_PAIRS = (
    ("joint", "ocean"),
    ("both", "joint"),
    ("both", "ocean"),
    ("ocean", "raw"),
    ("joint", "raw"),
    ("both", "raw"),
    ("joint", "shift"),
    ("both", "both_shift"),
)
INTERACTION_PAIRS = PAIRED_PAIRS[:3]
PAIRED_HEADER = [
    "a",
    "b",
    "season",
    "block_years",
    "delta_rmse",
    "rmse_low",
    "rmse_high",
    "delta_r",
    "r_low",
    "r_high",
]
INTERACTION_HEADER = [
    "a",
    "b",
    "season",
    "block_years",
    "residual_delta_rmse",
    "pooled_delta_rmse",
    "delta_rmse",
    "rmse_low",
    "rmse_high",
]
_Key = Tuple[str, str, str, int]


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _read_table(
    path: Path, header: Sequence[str], keys: Set[_Key], label: str, opt: Sequence[int] = ()
) -> Dict[_Key, Tuple[float, ...]]:
    opt_set, out = frozenset(opt), {}
    for row in _read_csv_checked(path, header, label):
        key = (row[0], row[1], row[2], _parse_int(row[3], f"{label} block_years"))
        _req(key in keys and key not in out, f"{label}: unexpected or duplicate key")
        out[key] = tuple(
            math.nan if (v == "" and i in opt_set) else _parse_float(v, f"{label} {header[4 + i]}")
            for i, v in enumerate(row[4:])
        )
    _req(len(out) == len(keys), f"{label}: missing {len(keys) - len(out)} rows")
    return out


def _check_row(
    act: Sequence[float], exp: Sequence[float], cols: Sequence[str], label: str, tol: float
) -> float:
    worst = 0.0
    for c, a, e in zip(cols, act, exp):
        if math.isnan(a) and math.isnan(e):
            continue
        _req(
            math.isnan(a) == math.isnan(e) and math.isfinite(a) and math.isfinite(e),
            f"{label} {c}: NaN/non-finite",
        )
        err = abs(a - e)
        _req(err <= tol, f"{label} {c}: err={err:.3e} > {tol:.3e}")
        worst = max(worst, err)
    return worst


def _diff(
    pa: np.ndarray, pb: np.ndarray, ba: np.ndarray, bb: np.ndarray, k: int
) -> Tuple[float, np.ndarray]:
    return (
        (float(pa[k] - pb[k]), ba[:, k] - bb[:, k])
        if k < 12
        else (float(pa.mean() - pb.mean()), (ba - bb).mean(axis=1))
    )


def load_batch(
    root: Path,
    variants: Sequence[str],
    include_raw: bool = False,
    years: Sequence[int] = YEARS,
    ocean_seeds: Sequence[int] = OCEAN_SEEDS,
    adapter_seeds: Sequence[int] = ADAPTER_SEEDS,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    root, var_set = Path(root), frozenset(variants)
    if not root.is_dir():
        raise FileNotFoundError(f"missing batch dir: {root}")
    _req(
        bool(variants and years and ocean_seeds and adapter_seeds)
        and "raw" not in var_set
        and len(var_set) == len(variants)
        and len(set(years)) == len(years)
        and len(set(ocean_seeds)) == len(ocean_seeds)
        and len(set(adapter_seeds)) == len(adapter_seeds),
        "invalid batch axes",
    )
    ny, no, na = len(years), len(ocean_seeds), len(adapter_seeds)
    want = 12 * (len(variants) + int(include_raw))
    t_min, t_max, t_sum = np.full((12, ny), np.inf), np.full((12, ny), -np.inf), np.zeros((12, ny))
    raw = np.full((12, ny, no, na), np.nan) if include_raw else None
    data = {v: np.full((12, ny, no, na), np.nan) for v in variants}
    for yi, year in enumerate(years):
        for si, oseed in enumerate(ocean_seeds):
            for ai, aseed in enumerate(adapter_seeds):
                tname, seen = f"Y{year}-S{oseed}-A{aseed}", set()
                label = f"{tname}/predictions.csv"
                for row in _read_csv_checked(root / tname / "predictions.csv", PRED_HEADER, label):
                    ry, rm, ro, ra = (
                        _parse_int(row[i], f"{label} {PRED_HEADER[i]}") for i in range(4)
                    )
                    rv, rs = row[4], _parse_int(row[5], f"{label} step")
                    _req(
                        (ry, ro, ra) == (year, oseed, aseed) and 1 <= rm <= 12,
                        f"{label}: metadata mismatch",
                    )
                    is_raw = include_raw and rv == "raw" and rs == 0
                    if not (is_raw or (rv in var_set and rs == PRIMARY_STEP)):
                        continue
                    rt, rp = (
                        _parse_float(row[6], f"{label} truth"),
                        _parse_float(row[7], f"{label} pred"),
                    )
                    key = (rm, rv, rs)
                    _req(key not in seen, f"{label}: duplicate key")
                    seen.add(key)
                    mi = rm - 1
                    t_min[mi, yi], t_max[mi, yi], t_sum[mi, yi] = (
                        min(t_min[mi, yi], rt),
                        max(t_max[mi, yi], rt),
                        t_sum[mi, yi] + rt,
                    )
                    (raw if is_raw and raw is not None else data[rv])[mi, yi, si, ai] = rp
                _req(len(seen) == want, f"{label}: expected {want} selected rows, got {len(seen)}")
    truth = t_sum / float(no * na * (len(variants) + int(include_raw)))
    _req(
        bool(np.isfinite(t_min).all() and np.isfinite(t_max).all() and np.isfinite(truth).all())
        and float((t_max - t_min).max()) <= TRUTH_TOL,
        "non-finite or mismatched truth across batch",
    )
    ens: Dict[str, np.ndarray] = {}
    if raw is not None:
        _req(
            bool(np.isfinite(raw).all())
            and float((raw.max(axis=3) - raw.min(axis=3)).max()) <= RAW_TOL,
            "invalid raw step 0 array or adapter divergence",
        )
        ens["raw"] = raw.mean(axis=3).mean(axis=2)
    for v, arr in data.items():
        _req(bool(np.isfinite(arr).all()), f"non-finite forecast for {v}")
        ens[v] = arr.mean(axis=(2, 3))
    return ens, truth


def verify_tables(
    res_ens: Mapping[str, np.ndarray],
    res_truth: np.ndarray,
    pool_ens: Mapping[str, np.ndarray],
    pool_truth: np.ndarray,
    scores: Path,
    draws: int = DRAWS,
    seed: int = SEED,
    tol: float = TOL,
) -> Dict[str, Any]:
    _req(
        not any(isinstance(x, bool) for x in (draws, seed, tol))
        and math.isfinite(tol)
        and tol >= 0.0,
        "invalid audit parameters",
    )
    scores = Path(scores)
    p_keys = {(a, b, s, BLOCK_YEARS) for a, b in PAIRED_PAIRS for s in SEASON_LABELS}
    i_keys = {(a, b, s, BLOCK_YEARS) for a, b in INTERACTION_PAIRS for s in SEASON_LABELS}
    p_tbl = _read_table(scores / "paired.csv", PAIRED_HEADER, p_keys, "paired.csv", (3, 4, 5))
    i_tbl = _read_table(scores / "interaction.csv", INTERACTION_HEADER, i_keys, "interaction.csv")
    rt, pt = np.asarray(res_truth, dtype=np.float64), np.asarray(pool_truth, dtype=np.float64)
    _req(
        rt.ndim == 2
        and rt.shape[0] == 12
        and rt.shape == pt.shape
        and rt.shape[1] >= BLOCK_YEARS
        and bool(np.isfinite(rt).all() and np.isfinite(pt).all())
        and float(np.abs(rt - pt).max()) <= TRUTH_TOL,
        "invalid or mismatched residual/pooled truth",
    )
    ny = rt.shape[1]
    w_full, w_boot = np.full((1, ny), 1.0 / float(ny)), block_weights(ny, BLOCK_YEARS, draws, seed)
    r_st: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    p_st: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for tag, dst, src, truth, keys in (
        ("residual", r_st, res_ens, rt, RESIDUAL_VARIANTS + ("raw",)),
        ("pooled", p_st, pool_ens, pt, POOLED_VARIANTS),
    ):
        for m in keys:
            _req(m in src, f"missing {tag} key: {m}")
            arr = np.asarray(src[m], dtype=np.float64)
            _req(
                arr.shape == truth.shape and bool(np.isfinite(arr).all()),
                f"invalid {tag} array for {m}",
            )
            (rp, rmp), (rb, rmb) = (
                weighted_rmse_r(arr, truth, w_full),
                weighted_rmse_r(arr, truth, w_boot),
            )
            dst[m] = (rp[0], rmp[0], rb, rmb)
    max_err = 0.0
    for a, b in PAIRED_PAIRS:
        for k, s in enumerate(SEASON_LABELS):
            dm, md = _diff(r_st[a][1], r_st[b][1], r_st[a][3], r_st[b][3], k)
            dr_pt, rd = _diff(r_st[a][0], r_st[b][0], r_st[a][2], r_st[b][2], k)
            ml, mh = (float(x) for x in np.percentile(md, [2.5, 97.5]))
            _req(
                all(math.isfinite(x) for x in (dm, ml, mh)),
                f"non-finite paired RMSE for {a}-{b} {s}",
            )
            if math.isnan(dr_pt) or np.isnan(rd).any():
                dr = rl = rh = math.nan
            else:
                rl, rh = (float(x) for x in np.percentile(rd, [2.5, 97.5]))
                dr = dr_pt
                _req(
                    all(math.isfinite(x) for x in (dr, rl, rh)),
                    f"non-finite paired r for {a}-{b} {s}",
                )
            max_err = max(
                max_err,
                _check_row(
                    p_tbl[(a, b, s, BLOCK_YEARS)],
                    (dm, ml, mh, dr, rl, rh),
                    PAIRED_HEADER[4:],
                    f"paired {a}-{b} {s}",
                    tol,
                ),
            )
    for a, b in INTERACTION_PAIRS:
        for k, s in enumerate(SEASON_LABELS):
            rd_pt, r_dr = _diff(r_st[a][1], r_st[b][1], r_st[a][3], r_st[b][3], k)
            pd_pt, p_dr = _diff(p_st[a][1], p_st[b][1], p_st[a][3], p_st[b][3], k)
            il, ih = (float(x) for x in np.percentile(r_dr - p_dr, [2.5, 97.5]))
            exp = (rd_pt, pd_pt, rd_pt - pd_pt, il, ih)
            _req(all(math.isfinite(x) for x in exp), f"non-finite interaction for {a}-{b} {s}")
            max_err = max(
                max_err,
                _check_row(
                    i_tbl[(a, b, s, BLOCK_YEARS)],
                    exp,
                    INTERACTION_HEADER[4:],
                    f"interaction {a}-{b} {s}",
                    tol,
                ),
            )
    return {"paired_rows": len(p_keys), "interaction_rows": len(i_keys), "max_err": max_err}


def audit_pairs(
    runs_root: Path,
    pooled_runs: Path,
    scores: Path,
    draws: int = DRAWS,
    seed: int = SEED,
    tol: float = TOL,
) -> Dict[str, Any]:
    res_ens, res_truth = load_batch(Path(runs_root), RESIDUAL_VARIANTS, include_raw=True)
    pool_ens, pool_truth = load_batch(Path(pooled_runs), POOLED_VARIANTS, include_raw=False)
    return verify_tables(res_ens, res_truth, pool_ens, pool_truth, Path(scores), draws, seed, tol)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit residual paired/interaction tables.")
    for flag in ("--runs-root", "--pooled-runs", "--scores"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        res = audit_pairs(args.runs_root, args.pooled_runs, args.scores)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"PASS paired={res['paired_rows']} interaction={res['interaction_rows']} max_err={res['max_err']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
