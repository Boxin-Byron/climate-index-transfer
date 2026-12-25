"""FNO+Transformer DJF Niño3.4 atmospheric auxiliary increment (3-seed mean).

Reuses the frozen M4 protocol in ``nino_auxiliary`` unchanged (MAM 3-5 predictors,
AMJ->DJF lead 7, 2000..2017 evaluation, ridge fitted on 1984..Y-2 only,
alpha=0.1, population-std standardization) but replaces the ocean backbone by the
fixed FNO+Transformer ``post`` forecasts of seeds 42/43/44 taken from the sealed
``score_djf.load_factorial_runs`` manifest.

Main result: seed forecasts are averaged first, then corrected and scored once.
Per-seed results are written as a sensitivity.  Nine experiments (the original
eight plus ``B12_pressure`` = ocean + SOI + HadSLP2r gradient).

Outputs (new or empty --out only): metrics.csv, paired.csv,
yearly_predictions.csv (the only file holding per-year values), run_meta.json.

Python 3.9 compatible.
"""

import argparse
import math
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

if __package__:
    from . import nino_auxiliary as aux
    from . import score_djf
else:
    import nino_auxiliary as aux
    import score_djf

SCHEMA_VERSION = "fno_winter_aux_v1"

SPATIAL = "fno"
TEMPORAL = "transformer"
STAGE = "post"
SEEDS: Tuple[int, ...] = tuple(aux.SEEDS)  # (42, 43, 44)
MAIN_MEMBER = "ens3_mean"

EXTRA_EXPERIMENT = ("B12_pressure", ("ocean", "soi_mam", "slp_grad_mam"), "ridge")
EXPERIMENTS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = tuple(aux.EXPERIMENTS) + (
    EXTRA_EXPERIMENT,
)
BASELINES: Tuple[str, ...] = ("B0_raw", "B0_cal")
EXTRA_PAIRS: Tuple[Tuple[str, str], ...] = (("B4_joint", "B4_joint_negctrl"),)
ATM_KEYS: Tuple[str, ...] = (
    "soi_mam",
    "slp_grad_mam",
    "olr_w_mam",
    "olr_c_mam",
    "olr_e_mam",
    "olr_idx_mam",
)

LOO_EXCLUDED_YEAR = 2015

METRICS_HEADER: Tuple[str, ...] = (
    "member",
    "member_type",
    "seeds",
    "experiment",
    "n_test",
    "eval_start",
    "eval_end",
    "n_features",
    "rmse",
    "r",
    "mae",
    "bias",
    "std_ratio",
    "rmse_2000_2008",
    "rmse_2009_2017",
)
PAIRED_HEADER: Tuple[str, ...] = (
    "member",
    "experiment",
    "compare",
    "n_test",
    "rmse_diff",
    "rmse_ci95_low",
    "rmse_ci95_high",
    "crosses_zero",
    "rmse_b2_ci95_low",
    "rmse_b2_ci95_high",
    "rmse_b5_ci95_low",
    "rmse_b5_ci95_high",
    "r_diff",
    "mae_diff",
    "rmse_diff_excl_2015",
    "loo_rmse_diff_min",
    "loo_min_omitted_year",
    "loo_rmse_diff_max",
    "loo_max_omitted_year",
)
YEARLY_HEADER: Tuple[str, ...] = (
    "member",
    "experiment",
    "year",
    "truth",
    "pred",
    "error",
)


def _require_numpy() -> Any:
    if np is None:
        raise RuntimeError("numpy is required")
    return np


def _validate_registry() -> None:
    names = [name for name, _, _ in EXPERIMENTS]
    if len(names) != 9 or len(set(names)) != 9:
        raise ValueError(f"Expected 9 unique experiments, got {names}")
    if names[-1] != "B12_pressure":
        raise ValueError("B12_pressure must be the appended 9th experiment")


def select_fno_transformer_post(
    sealed: Mapping[str, Any],
) -> Tuple[List[float], Dict[int, List[float]]]:
    """Return (truth, {seed: 34-year post forecast}) for FNO+Transformer only.

    ``sealed`` is the dict from ``score_djf.load_factorial_runs`` (which already
    enforces years 1984..2017 and identical truth); here we only pick
    predictions[("fno","transformer")]["post"][seed] and re-check structure.
    """
    if tuple(score_djf.YEARS) != tuple(aux.FULL_YEARS):
        raise ValueError("score_djf.YEARS does not match nino_auxiliary.FULL_YEARS")
    if not (tuple(aux.SEEDS) == tuple(score_djf.SEEDS) == tuple(SEEDS) == (42, 43, 44)):
        raise ValueError("Seed sets of nino_auxiliary/score_djf are not (42, 43, 44)")
    n = aux.N_FULL_YEARS
    try:
        by_seed = sealed["predictions"][(SPATIAL, TEMPORAL)][STAGE]
        truth_raw = sealed["truth"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Sealed manifest lacks predictions[({SPATIAL!r}, {TEMPORAL!r})][{STAGE!r}]"
        ) from exc
    truth = [float(v) for v in truth_raw]
    if len(truth) != n or not all(math.isfinite(v) for v in truth):
        raise ValueError(f"truth must be {n} finite values for 1984..2017")
    members: Dict[int, List[float]] = {}
    for seed in SEEDS:
        if seed not in by_seed:
            raise ValueError(f"Missing seed {seed} for {SPATIAL}-{TEMPORAL} {STAGE}")
        series = [float(v) for v in by_seed[seed]]
        if len(series) != n:
            raise ValueError(
                f"Seed {seed} has {len(series)} years, expected {n} (1984..2017)"
            )
        if not all(math.isfinite(v) for v in series):
            raise ValueError(f"Seed {seed} contains non-finite forecast values")
        members[seed] = series
    return truth, members


def build_members(
    seed_preds: Mapping[int, Sequence[float]],
) -> List[Tuple[str, str, str, List[float]]]:
    """(member, member_type, seeds, ocean series): 3-seed mean first, then seeds."""
    mean = score_djf.compute_ensemble([seed_preds[s] for s in SEEDS])
    out = [(MAIN_MEMBER, "ensemble_mean", "+".join(str(s) for s in SEEDS), mean)]
    for s in SEEDS:
        out.append((f"seed_{s}", "single_seed", str(s), [float(v) for v in seed_preds[s]]))
    return out


def check_atm_features(atm: Mapping[str, Sequence[float]]) -> None:
    for key in ATM_KEYS:
        if key not in atm:
            raise ValueError(f"Missing atmospheric feature {key!r}")
        vals = list(atm[key])
        if len(vals) != aux.N_FULL_YEARS or not all(math.isfinite(float(v)) for v in vals):
            raise ValueError(f"Feature {key!r} must be {aux.N_FULL_YEARS} finite values")


def run_experiments(
    truth_full: Sequence[float],
    ocean: Sequence[float],
    atm: Mapping[str, Sequence[float]],
    alpha: float = aux.DEFAULT_RIDGE_ALPHA,
) -> Dict[str, Any]:
    """Run all 9 experiments with the original expanding-window routine."""
    _require_numpy()
    check_atm_features(atm)
    pool: Dict[str, Sequence[float]] = {"ocean": ocean}
    pool.update(atm)
    preds: Dict[str, Any] = {}
    for name, feats, mode in EXPERIMENTS:
        mat = (
            None
            if mode == "raw"
            else np.column_stack([np.asarray(pool[f], dtype=np.float64) for f in feats])
        )
        preds[name] = aux.run_expanding_experiment(
            years=aux.FULL_YEARS,
            truth=truth_full,
            ocean_pred=ocean,
            feature_matrix=mat,
            mode=mode,
            eval_years=aux.EVAL_YEARS,
            alpha=alpha,
        )
    return preds


def loo_rmse_diffs(err_exp: Any, err_base: Any) -> Any:
    """RMSE(exp)-RMSE(base) with each winter omitted in turn (fixed errors)."""
    n = len(err_exp)
    sq_e = np.asarray(err_exp, dtype=np.float64) ** 2
    sq_b = np.asarray(err_base, dtype=np.float64) ** 2
    return np.sqrt((sq_e.sum() - sq_e) / (n - 1)) - np.sqrt((sq_b.sum() - sq_b) / (n - 1))


def omit_year_rmse_diff(err_exp: Any, err_base: Any, year: int) -> float:
    keep = np.asarray([y != year for y in aux.EVAL_YEARS])
    e = np.asarray(err_exp, dtype=np.float64)[keep]
    b = np.asarray(err_base, dtype=np.float64)[keep]
    return float(np.sqrt(np.mean(e * e)) - np.sqrt(np.mean(b * b)))


def _f(value: float) -> str:
    return aux._fmt_float(float(value))


def paired_row(
    member: str,
    exp: str,
    comp: str,
    truth_eval: Any,
    preds: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, float]],
    n_boot: int,
    boot_seed: int,
) -> List[Any]:
    pe, pb = preds[exp], preds[comp]
    primary = aux.PRIMARY_BLOCK_LEN
    diff, lo, hi = aux.paired_circular_block_bootstrap(
        truth_eval, pe, pb, primary, n_boot, boot_seed
    )
    b2, b5 = aux.SENSITIVITY_BLOCK_LENS
    _, lo2, hi2 = aux.paired_circular_block_bootstrap(
        truth_eval, pe, pb, b2, n_boot, boot_seed + b2
    )
    _, lo5, hi5 = aux.paired_circular_block_bootstrap(
        truth_eval, pe, pb, b5, n_boot, boot_seed + b5
    )
    err_e = np.asarray(pe, dtype=np.float64) - truth_eval
    err_b = np.asarray(pb, dtype=np.float64) - truth_eval
    loo = loo_rmse_diffs(err_e, err_b)
    i_min, i_max = int(np.argmin(loo)), int(np.argmax(loo))
    return [
        member,
        exp,
        comp,
        aux.N_EVAL_YEARS,
        _f(diff),
        _f(lo),
        _f(hi),
        "true" if lo <= 0.0 <= hi else "false",
        _f(lo2),
        _f(hi2),
        _f(lo5),
        _f(hi5),
        _f(metrics[exp]["r"] - metrics[comp]["r"]),
        _f(metrics[exp]["mae"] - metrics[comp]["mae"]),
        _f(omit_year_rmse_diff(err_e, err_b, LOO_EXCLUDED_YEAR)),
        _f(loo[i_min]),
        aux.EVAL_YEARS[i_min],
        _f(loo[i_max]),
        aux.EVAL_YEARS[i_max],
    ]


def pair_list() -> List[Tuple[str, str]]:
    names = [name for name, _, _ in EXPERIMENTS]
    pairs: List[Tuple[str, str]] = []
    for comp in BASELINES:
        for exp in names:
            if exp == comp:
                continue
            if comp == "B0_raw" or exp != "B0_raw":
                pairs.append((exp, comp))
    pairs.extend(EXTRA_PAIRS)
    return pairs


def compute_all(
    truth_full: Sequence[float],
    seed_preds: Mapping[int, Sequence[float]],
    atm: Mapping[str, Sequence[float]],
    alpha: float = aux.DEFAULT_RIDGE_ALPHA,
    n_boot: int = aux.DEFAULT_BOOTSTRAP_N,
    boot_seed: int = aux.DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    _require_numpy()
    _validate_registry()
    start = aux.FULL_YEARS.index(aux.EVAL_FIRST_YEAR)
    truth_eval = np.asarray(truth_full[start:], dtype=np.float64)
    if len(truth_eval) != aux.N_EVAL_YEARS:
        raise ValueError("Unexpected evaluation truth length")

    metrics_rows: List[List[Any]] = []
    paired_rows: List[List[Any]] = []
    yearly_rows: List[List[Any]] = []
    by_member: Dict[str, Dict[str, Any]] = {}
    for member, mtype, seeds, ocean in build_members(seed_preds):
        preds = run_experiments(truth_full, ocean, atm, alpha)
        by_member[member] = preds
        metrics: Dict[str, Dict[str, float]] = {}
        for name, feats, _ in EXPERIMENTS:
            m = aux.compute_metrics(aux.EVAL_YEARS, truth_eval, preds[name])
            metrics[name] = m
            metrics_rows.append(
                [
                    member,
                    mtype,
                    seeds,
                    name,
                    aux.N_EVAL_YEARS,
                    aux.EVAL_FIRST_YEAR,
                    aux.EVAL_LAST_YEAR,
                    len(feats),
                    _f(m["rmse"]),
                    _f(m["r"]),
                    _f(m["mae"]),
                    _f(m["bias"]),
                    _f(m["std_ratio"]),
                    _f(m["rmse_2000_2008"]),
                    _f(m["rmse_2009_2017"]),
                ]
            )
            for i, yr in enumerate(aux.EVAL_YEARS):
                t, p = float(truth_eval[i]), float(preds[name][i])
                yearly_rows.append([member, name, yr, _f(t), _f(p), _f(p - t)])
        for exp, comp in pair_list():
            paired_rows.append(
                paired_row(member, exp, comp, truth_eval, preds, metrics, n_boot, boot_seed)
            )
    return {
        "metrics_rows": metrics_rows,
        "paired_rows": paired_rows,
        "yearly_rows": yearly_rows,
        "preds": by_member,
    }


def build_run_meta(
    input_sha256: Mapping[str, str],
    audit_csv_sha256: str,
    alpha: float,
    n_boot: int,
    boot_seed: int,
) -> Dict[str, Any]:
    """Non-sensitive metadata only: no paths, user names, credentials or env."""
    return {
        "schema_version": SCHEMA_VERSION,
        "backbone": {
            "spatial": SPATIAL,
            "temporal": TEMPORAL,
            "stage": STAGE,
            "seeds": list(SEEDS),
            "main_member": MAIN_MEMBER,
            "main_rule": "average seed forecasts first, then correct and score",
        },
        "full_years": [aux.FULL_FIRST_YEAR, aux.FULL_LAST_YEAR],
        "eval_years": [aux.EVAL_FIRST_YEAR, aux.EVAL_LAST_YEAR],
        "n_test": aux.N_EVAL_YEARS,
        "lead_months": 7,
        "train_cutoff_rule": "1984..Y-2",
        "atmospheric_window": "MAM (months 3-5 of year Y)",
        "ocean_window": "AMJ (months 4-6 of year Y)",
        "target_season": "DJF (Dec Y to Feb Y+1)",
        "ridge_alpha": float(alpha),
        "experiments": {
            name: {"features": list(feats), "mode": mode} for name, feats, mode in EXPERIMENTS
        },
        "paired_baselines": list(BASELINES),
        "extra_pairs": [list(p) for p in EXTRA_PAIRS],
        "bootstrap": {
            "method": "paired_circular_block",
            "n_resamples": int(n_boot),
            "block_len": aux.PRIMARY_BLOCK_LEN,
            "sensitivity_block_lens": list(aux.SENSITIVITY_BLOCK_LENS),
            "seed": int(boot_seed),
            "seed_rule": "seed + block_len for sensitivity block lengths",
            "ci_percentiles": [2.5, 97.5],
        },
        "fixed_error_sensitivity": {
            "excluded_year": LOO_EXCLUDED_YEAR,
            "leave_one_winter_out": True,
            "refit": False,
        },
        "input_sha256": dict(input_sha256),
        "audit_csv_sha256": audit_csv_sha256,
        "code_sha256": {
            "fno_winter_aux.py": aux.sha256_file(Path(__file__).resolve()),
            "nino_auxiliary.py": aux.sha256_file(Path(aux.__file__).resolve()),
            "score_djf.py": aux.sha256_file(Path(score_djf.__file__).resolve()),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__) if np is not None else None,
        },
        "outputs": ["metrics.csv", "paired.csv", "yearly_predictions.csv", "run_meta.json"],
    }


def run_pipeline(
    runs_root: Path,
    out_dir: Path,
    data_dir: Path = Path("data/external"),
    audit_csv: Path = Path("results/nino34/source_audit.csv"),
    alpha: float = aux.DEFAULT_RIDGE_ALPHA,
    n_boot: int = aux.DEFAULT_BOOTSTRAP_N,
    boot_seed: int = aux.DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    aux.check_output_dir(out_dir)
    sealed = score_djf.load_factorial_runs(Path(runs_root))
    truth_full, seed_preds = select_fno_transformer_post(sealed)
    atm, input_sha = aux.load_atmospheric_features(
        Path(data_dir), Path(audit_csv), years=aux.FULL_YEARS
    )
    audit_sha = aux.sha256_file(Path(audit_csv))
    res = compute_all(truth_full, seed_preds, atm, alpha, n_boot, boot_seed)
    meta = build_run_meta(input_sha, audit_sha, alpha, n_boot, boot_seed)
    texts = {
        "metrics.csv": aux.format_csv_text(METRICS_HEADER, res["metrics_rows"]),
        "paired.csv": aux.format_csv_text(PAIRED_HEADER, res["paired_rows"]),
        "yearly_predictions.csv": aux.format_csv_text(YEARLY_HEADER, res["yearly_rows"]),
    }
    aux.check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        aux.atomic_write_text(out_dir / name, text)
    aux.atomic_write_json(out_dir / "run_meta.json", meta)
    return res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FNO+Transformer DJF Niño3.4 auxiliary increment (3-seed mean first)."
    )
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New or empty directory.")
    p.add_argument("--data-dir", type=Path, default=Path("data/external"))
    p.add_argument("--audit-csv", type=Path, default=Path("results/nino34/source_audit.csv"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    res = run_pipeline(args.runs_root, args.out, args.data_dir, args.audit_csv)
    print(
        "FNO_WINTER_AUX_OK metrics=%d paired=%d yearly=%d"
        % (len(res["metrics_rows"]), len(res["paired_rows"]), len(res["yearly_rows"]))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
