"""Matched lead-7 (2000-2017, 208/216 mask) diagnostic across 17 forecasts."""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.grid_aux import EXP_NAMES, block_bootstrap_indices, counts_from_indices  # noqa: E402
from validation.audit_residual_pairs import SEASONS, YEARS, load_batch  # noqa: E402

LEAD7_IDX, N_LEADS, N_MONTHS, N_YEARS = 6, 23, 12, 18
MISSING_YEAR_IDX, MISSING_MONTHS = YEARS.index(2010), 8
EXPECTED_AVAIL = np.ones((N_MONTHS, N_YEARS), dtype=bool)
EXPECTED_AVAIL[:MISSING_MONTHS, MISSING_YEAR_IDX] = False
COUPLED_VARIANTS = ("ocean", "joint", "both")
BOOTSTRAP_SEED, BLOCK_LEN, DEFAULT_DRAWS, TOL, TINY = 20260417, 3, 10000, 1e-6, 1e-12
MATCHED_HEADER = ["method", "season", "valid_windows", "rmse", "r", "mae", "bias"]
PAIRS_HEADER = ["a", "b", "season", "delta_rmse", "rmse_low", "rmse_high"]
PAIR_SEASONS, DJF_IDX = ("ALL", "DJF"), SEASONS.index("DJF")
PAIRS: Tuple[Tuple[str, str], ...] = (
    ("B4_joint", "B0_raw"),
    ("B4_joint", "B0_cal"),
    ("pooled_joint", "pooled_ocean"),
    ("pooled_both", "pooled_joint"),
    ("residual_joint", "residual_ocean"),
    ("residual_both", "residual_joint"),
    ("pooled_joint", "B4_joint"),
    ("residual_joint", "B4_joint"),
    ("residual_both", "B4_joint"),
)
PROTECTED_DIRS = ("data", "scripts", "models", "tests", ".git", "results", "validation", "docs")


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_boot_params(draws: int, seed: int) -> None:
    _req(not isinstance(draws, bool) and isinstance(draws, int) and draws >= 1, "invalid draws")
    _req(not isinstance(seed, bool) and isinstance(seed, int) and 0 <= seed < 2**32, "invalid seed")


def _decode_experiments(arr: np.ndarray) -> Tuple[str, ...]:
    _req(arr.ndim == 1 and arr.dtype.kind in ("U", "S"), "invalid experiments array")
    if arr.dtype.kind == "S":
        try:
            return tuple(x.decode("utf-8") for x in arr)
        except UnicodeDecodeError as exc:
            raise ValueError("experiments bytes are not valid UTF-8") from exc
    return tuple(str(x) for x in arr)


def load_atmosphere(path: Path) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load lead-7 atmospheric forecasts, truth, and exact 208/216 mask."""
    path = Path(path)
    try:
        st = path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"missing atmosphere npz: {path}") from exc
    _req(
        not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode) and st.st_size > 0,
        "invalid atmosphere npz",
    )
    with np.load(str(path), allow_pickle=False) as data:
        for key in ("truth", "pred", "avail", "eval_years", "experiments"):
            _req(key in data.files, f"atmosphere npz missing key: {key}")
        eval_years, exps_raw = np.asarray(data["eval_years"]), np.asarray(data["experiments"])
        truth_all, pred_all, avail_all = (np.asarray(data[k]) for k in ("truth", "pred", "avail"))
    _req(
        eval_years.ndim == 1
        and eval_years.dtype.kind in ("i", "u")
        and tuple(int(x) for x in eval_years) == YEARS,
        "atmosphere eval_years mismatch",
    )
    exps = _decode_experiments(exps_raw)
    _req(exps == EXP_NAMES, "atmosphere experiments mismatch")
    _req(
        truth_all.shape == (N_LEADS, N_MONTHS, N_YEARS) and truth_all.dtype.kind == "f",
        "truth mismatch",
    )
    _req(
        pred_all.shape == (N_LEADS, N_MONTHS, len(EXP_NAMES), N_YEARS)
        and pred_all.dtype.kind == "f",
        "pred mismatch",
    )
    _req(
        avail_all.shape == (N_LEADS, N_MONTHS, N_YEARS) and avail_all.dtype == np.bool_,
        "avail mismatch",
    )
    truth, pred, avail = (
        truth_all[LEAD7_IDX].astype(np.float64, copy=True),
        pred_all[LEAD7_IDX].astype(np.float64, copy=True),
        avail_all[LEAD7_IDX].astype(bool, copy=True),
    )
    _req(
        bool(np.isfinite(truth).all()) and bool(np.array_equal(avail, EXPECTED_AVAIL)),
        "invalid lead-7 truth or mask",
    )
    methods = {name: pred[:, i, :].copy() for i, name in enumerate(exps)}
    _req(
        all(bool(np.isfinite(arr[avail]).all()) for arr in methods.values()),
        "non-finite available atmospheric pred",
    )
    return methods, truth, avail


def score_methods(
    methods: Mapping[str, np.ndarray], truth: np.ndarray, avail: np.ndarray
) -> Tuple[List[List[Any]], Dict[str, np.ndarray]]:
    """Score each method per season on valid entries and equal-weight ALL mean."""
    rows, pt_rmse, valid_total = [], {}, int(avail.sum())
    for method, pred in methods.items():
        stats: List[Tuple[float, float, float, float]] = []
        for k, season in enumerate(SEASONS):
            m = avail[k]
            n_k = int(m.sum())
            _req(n_k >= 2, f"fewer than 2 valid years for {method} {season}")
            p, t = (
                np.asarray(pred[k, m], dtype=np.float64),
                np.asarray(truth[k, m], dtype=np.float64),
            )
            _req(
                bool(np.isfinite(p).all() and np.isfinite(t).all()),
                f"non-finite values for {method} {season}",
            )
            err = p - t
            rmse = math.sqrt(float(np.mean(err * err, dtype=np.float64)))
            mae, bias = (
                float(np.mean(np.abs(err), dtype=np.float64)),
                float(np.mean(err, dtype=np.float64)),
            )
            dp, dt = (
                p - float(np.mean(p, dtype=np.float64)),
                t - float(np.mean(t, dtype=np.float64)),
            )
            sp, st = (
                math.sqrt(float(np.mean(dp * dp, dtype=np.float64))),
                math.sqrt(float(np.mean(dt * dt, dtype=np.float64))),
            )
            _req(sp > TINY and st > TINY, f"undefined r for {method} {season}")
            r = float(np.mean(dp * dt, dtype=np.float64) / (sp * st))
            vals = (rmse, r, mae, bias)
            _req(all(math.isfinite(x) for x in vals), f"non-finite metric for {method} {season}")
            stats.append(vals)
            rows.append([method, season, n_k, *vals])
        pt_rmse[method] = np.asarray([s[0] for s in stats], dtype=np.float64)
        rows.append([method, "ALL", valid_total, *(float(np.mean(col)) for col in zip(*stats))])
    return rows, pt_rmse


def bootstrap_pairs(
    methods: Mapping[str, np.ndarray],
    pt_rmse: Mapping[str, np.ndarray],
    truth: np.ndarray,
    avail: np.ndarray,
    pairs: Sequence[Tuple[str, str]] = PAIRS,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> List[List[Any]]:
    """Compute paired RMSE differences and 18-position masked block-bootstrap CIs."""
    _check_boot_params(draws, seed)
    counts = counts_from_indices(
        block_bootstrap_indices(draws, seed, n=N_YEARS, block_len=BLOCK_LEN), n=N_YEARS
    )
    den = counts @ avail.astype(np.float64).T
    _req(bool(np.all(den > 0.0)), "bootstrap draw without valid years")
    boot_rmse: Dict[str, np.ndarray] = {}
    for m in sorted({m for pair in pairs for m in pair}):
        sq = np.zeros_like(truth, dtype=np.float64)
        sq[avail] = (methods[m][avail] - truth[avail]) ** 2
        boot_rmse[m] = np.sqrt(np.maximum((counts @ sq.T) / den, 0.0))
    rows: List[List[Any]] = []
    for a, b in pairs:
        for season in PAIR_SEASONS:
            if season == "ALL":
                delta, diffs = (
                    float(pt_rmse[a].mean() - pt_rmse[b].mean()),
                    (boot_rmse[a] - boot_rmse[b]).mean(axis=1),
                )
            else:
                delta, diffs = (
                    float(pt_rmse[a][DJF_IDX] - pt_rmse[b][DJF_IDX]),
                    boot_rmse[a][:, DJF_IDX] - boot_rmse[b][:, DJF_IDX],
                )
            lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
            _req(
                all(math.isfinite(x) for x in (delta, lo, hi)),
                f"non-finite pair stat for {a}-{b} {season}",
            )
            rows.append([a, b, season, delta, lo, hi])
    return rows


def _csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(
            [
                repr(0.0 if v == 0.0 else float(v))
                if isinstance(v, (float, np.floating))
                else str(v)
                for v in row
            ]
        )
    return buf.getvalue()


def _validate_out_dir(out: Path, inputs: Sequence[Path], repo_root: Path) -> Path:
    out_path = Path(out)
    _req(bool(out_path.name) and out_path.name not in (".", ".."), "invalid output directory name")
    if out_path.is_symlink():
        raise FileExistsError("output directory already exists as symlink")
    resolved = out_path.resolve()
    partial = resolved.with_name(resolved.name + ".partial")
    if resolved.exists() or resolved.is_symlink() or partial.exists() or partial.is_symlink():
        raise FileExistsError("output or .partial directory already exists")
    repo_resolved = Path(repo_root).resolve()
    _req(resolved != repo_resolved, "output directory must not be the repository root")
    for name in PROTECTED_DIRS:
        target = repo_resolved / name
        _req(
            resolved != target and target not in resolved.parents, f"output directory inside {name}"
        )
    for inp in inputs:
        inp_res = Path(inp).resolve()
        _req(
            resolved != inp_res
            and inp_res not in resolved.parents
            and resolved not in inp_res.parents,
            "output directory overlaps input",
        )
    return resolved


def run_match(
    atmosphere: Path,
    pooled_runs: Path,
    residual_runs: Path,
    out: Path,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, int]:
    """Run matched lead-7 diagnostic and atomically write matched.csv and matched_pairs.csv."""
    _check_boot_params(draws, seed)
    atm_path, pool_path, res_path = Path(atmosphere), Path(pooled_runs), Path(residual_runs)
    out_path = _validate_out_dir(Path(out), (atm_path, pool_path, res_path), repo_root)
    atm_methods, atm_truth, avail = load_atmosphere(atm_path)
    pool_ens, pool_truth = load_batch(pool_path, COUPLED_VARIANTS, include_raw=True)
    res_ens, res_truth = load_batch(res_path, COUPLED_VARIANTS, include_raw=True)
    for tag, a, b in (
        ("pooled vs residual", pool_truth, res_truth),
        ("atmosphere vs residual", atm_truth, res_truth),
        ("atmosphere vs pooled", atm_truth, pool_truth),
    ):
        _req(float(np.abs(a - b).max()) <= TOL, f"{tag} truth mismatch")
    _req(
        float(np.abs(res_ens["raw"][avail] - atm_methods["B0_raw"][avail]).max()) <= TOL,
        "residual_raw vs B0_raw mismatch",
    )
    methods: Dict[str, np.ndarray] = dict(atm_methods)
    for prefix, ens in (("pooled", pool_ens), ("residual", res_ens)):
        for key in ("raw",) + COUPLED_VARIANTS:
            methods[f"{prefix}_{key}"] = ens[key]
    matched_rows, pt_rmse = score_methods(methods, atm_truth, avail)
    pair_rows = bootstrap_pairs(methods, pt_rmse, atm_truth, avail, PAIRS, draws, seed)
    outputs = (
        ("matched.csv", _csv_text(MATCHED_HEADER, matched_rows)),
        ("matched_pairs.csv", _csv_text(PAIRS_HEADER, pair_rows)),
    )
    partial = out_path.with_name(out_path.name + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        for fname, text in outputs:
            with (partial / fname).open("x", encoding="utf-8", newline="") as fh:
                fh.write(text)
        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError("output directory appeared during scoring")
        os.rename(str(partial), str(out_path))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return {
        "methods": len(methods),
        "matched_rows": len(matched_rows),
        "pair_rows": len(pair_rows),
        "valid_windows": int(avail.sum()),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Matched lead-7 scoring diagnostic.")
    for flag in ("--atmosphere", "--pooled-runs", "--residual-runs", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        res = run_match(args.atmosphere, args.pooled_runs, args.residual_runs, args.out)
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(
        f"PASS methods={res['methods']} matched_rows={res['matched_rows']} pair_rows={res['pair_rows']} valid_windows={res['valid_windows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
