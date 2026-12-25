"""FNO+Transformer DJF Nino3.4: bounded meteorological modulation before the temporal module.

Implements the six comparison groups of ``docs/feature-fusion.md`` on the three frozen
fine-tuned ``post.pt`` members (seeds 42/43/44) of the FNO + Transformer cell.
The backbone is never trained.  Per target winter Y (2000..2017) one tiny gate is fitted
from zero on the winters 1984..Y-2 only:

    g_m = 1 + 0.20 * tanh(b + w . a_{m-1}),     z~_sm = g_m * z_sm

with z_sm the 32-d monthly FNO encoder output of seed s for ocean month m in (Apr, May,
Jun) and a_{m-1} the standardised atmospheric vector of the previous month (Mar, Apr,
May).  The modulation sits between ``model.encoder`` and ``model.temporal_module``; the
positional embedding, Transformer and regression head are the frozen originals.  b and w
are shared by the three months and the three seeds.

Groups (names used in the outputs)
  G1_raw           original network (archived ensemble mean, zero-gate recomputed and checked)
  G2_bias_only     b only (1 coefficient)
  G3_pressure      b + SOI + equatorial SLP gradient (3 coefficients)
  G4_olr           b + OLR west/central/east (4 coefficients)
  G5_joint         b + all five (6 coefficients)          -> primary vs G1 and G2
  G6_joint_shift1  as G5, auxiliary columns shifted by one year inside the training fold

Fixed (never tuned on test years): full-batch Adam, lr 0.03, 100 steps, from all-zero
coefficients; loss = MSE of the 3-seed mean forecast + 0.01 * (b^2 + sum w^2).  Auxiliary
variables are standardised per fold, per calendar month and per variable, with the
training winters' mean and population std (never the full period).

Outputs (new or empty --out only, mode 0700/0600 where the OS allows): metrics.csv,
paired.csv (publishable summaries), yearly_predictions.csv and run_meta.json
(server only).  Python 3.9 compatible.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore
try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

if __package__:
    from . import fno_winter_aux as fwa
    from . import grid_aux
    from . import nino_auxiliary as aux
    from . import score_djf
    from . import train_djf
else:
    import fno_winter_aux as fwa
    import grid_aux
    import nino_auxiliary as aux
    import score_djf
    import train_djf

SCHEMA_VERSION = "fno_feature_fusion_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]

SPATIAL = "fno"
TEMPORAL = "transformer"
STAGE = "post"
SEEDS: Tuple[int, ...] = (42, 43, 44)
MONTHS = 3
FEATURE_DIM = 32

# Pre-fixed engineering constants of the design (not tuned on test years).
GATE_SCALE = 0.20
L2_WEIGHT = 0.01
LEARNING_RATE = 0.03
N_STEPS = 100
ZERO_GATE_TOL = 1e-5
ENCODE_BATCH_ROWS = 20  # same row batching as the archived GODAS prediction pass
MIN_TRAIN_WINTERS = 3
N_MEMBERS = len(SEEDS)

OCEAN_MONTHS: Tuple[int, ...] = (4, 5, 6)  # input slice 27:30 of the 36-month record
AUX_MONTHS: Tuple[int, ...] = (3, 4, 5)  # one calendar month earlier than each ocean month
AUX_KEYS: Tuple[str, ...] = (
    "soi_mam",
    "slp_grad_mam",
    "olr_w_mam",
    "olr_c_mam",
    "olr_e_mam",
)
AUX_COLUMN_NAMES: Tuple[str, ...] = ("soi", "slp_grad", "olr_w", "olr_c", "olr_e")
N_AUX = len(AUX_KEYS)

RAW = "G1_raw"
BIAS = "G2_bias_only"
PRESSURE = "G3_pressure"
OLR = "G4_olr"
JOINT = "G5_joint"
JOINT_SHIFT = "G6_joint_shift1"
# (name, auxiliary column indices or None for the untrained original, shift train fold by 1 year)
SCHEMES: Tuple[Tuple[str, Optional[Tuple[int, ...]], bool], ...] = (
    (RAW, None, False),
    (BIAS, (), False),
    (PRESSURE, (0, 1), False),
    (OLR, (2, 3, 4), False),
    (JOINT, (0, 1, 2, 3, 4), False),
    (JOINT_SHIFT, (0, 1, 2, 3, 4), True),
)
SCHEME_NAMES: Tuple[str, ...] = tuple(s[0] for s in SCHEMES)
PRIMARY_PAIRS = ((JOINT, RAW), (JOINT, BIAS))

MEMBER = fwa.MAIN_MEMBER
SEED_LABEL = "+".join(str(s) for s in SEEDS)

# fwa header kept intact; n_coefficients appended (n_features alone cannot tell G1 from G2).
METRICS_HEADER: Tuple[str, ...] = tuple(fwa.METRICS_HEADER) + ("n_coefficients",)
PAIRED_HEADER: Tuple[str, ...] = tuple(fwa.PAIRED_HEADER) + ("primary",)
YEARLY_HEADER: Tuple[str, ...] = (
    "scheme", "year", "truth", "pred", "error", "n_train", "loss_first",
    "loss_step100_pre_update", "loss_final", "b", "w_soi", "w_slp_grad", "w_olr_w", "w_olr_c", "w_olr_e",
)
OUTPUT_FILES: Tuple[str, ...] = (
    "metrics.csv", "paired.csv", "yearly_predictions.csv", "run_meta.json",
)


def _require_deps() -> None:
    if np is None or torch is None:
        raise RuntimeError("numpy and torch are required")


def validate_constants() -> None:
    """Cheap structural checks of the frozen design against the reused modules."""
    if tuple(grid_aux.ATM_KEYS[:N_AUX]) != AUX_KEYS:
        raise ValueError("AUX_KEYS no longer match grid_aux.ATM_KEYS[:5]")
    if tuple(aux.SEEDS) != SEEDS or tuple(score_djf.SEEDS) != SEEDS:
        raise ValueError("Seed set differs from (42, 43, 44)")
    spec = train_djf.derive_djf_window_spec()
    if tuple(spec["input_months_in_year"]) != OCEAN_MONTHS:
        raise ValueError("DJF ocean input months are not (4, 5, 6)")
    if tuple(spec["input_slice"]) != (27, 30) or int(spec["months"]) != MONTHS:
        raise ValueError("DJF input slice is not 27:30 with 3 months")
    if tuple(m + 1 for m in AUX_MONTHS) != OCEAN_MONTHS:
        raise ValueError("Auxiliary months must be exactly one month before ocean months")
    names = [s[0] for s in SCHEMES]
    if len(set(names)) != 6 or names[0] != RAW:
        raise ValueError("Scheme registry must hold six unique groups, raw first")
    if len(aux.FULL_YEARS) != 34 or len(aux.EVAL_YEARS) != 18:
        raise ValueError("Unexpected year ranges")


# ----------------------------------------------------------------------------
# Auxiliary monthly features
# ----------------------------------------------------------------------------
def build_aux_array(
    monthly: Mapping[str, Mapping[int, Optional[float]]],
    years: Sequence[int],
) -> Any:
    """float64 [n_years, 3, 5]: index [i, j, v] = variable v in calendar month 3+j of year i.

    Variables follow AUX_KEYS (SOI, SLP gradient, OLR west/central/east).  Any missing,
    sentinel or non-finite month aborts: nothing is filled or interpolated.
    """
    _require_deps()
    out = np.empty((len(years), len(AUX_MONTHS), N_AUX), dtype=np.float64)
    for i, year in enumerate(years):
        for j, month in enumerate(AUX_MONTHS):
            st = aux.stamp(int(year), month)
            for v, key in enumerate(AUX_KEYS):
                series = monthly[key]
                if st not in series:
                    raise ValueError(f"{key} has no month {year:04d}-{month:02d}")
                val = series[st]
                if val is None or not np.isfinite(val):
                    raise ValueError(f"{key} invalid at {year:04d}-{month:02d}")
                out[i, j, v] = float(val)
    return out


# ----------------------------------------------------------------------------
# Frozen backbone helpers
# ----------------------------------------------------------------------------
def import_factorial() -> Tuple[Any, Any]:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.factorial import SeasonalForecaster, count_parameters

    return SeasonalForecaster, count_parameters


def freeze(model: Any) -> Any:
    model.eval()
    model.requires_grad_(False)
    return model


def assert_frozen(models: Sequence[Any]) -> None:
    for model in models:
        if model.training:
            raise RuntimeError("Backbone must stay in eval() mode")
        for param in model.parameters():
            if param.requires_grad or param.grad is not None:
                raise RuntimeError("Backbone parameter is trainable or holds a gradient")


def load_frozen_model(run_dir: Path) -> Any:
    """Build the FNO+Transformer network and load its sealed post.pt (weights only)."""
    _require_deps()
    seasonal_forecaster, _ = import_factorial()
    model = seasonal_forecaster(SPATIAL, TEMPORAL, months=MONTHS)
    state = torch.load(str(Path(run_dir) / "post.pt"), weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return freeze(model)


def encode_months(model: Any, x: Any, batch_rows: int = ENCODE_BATCH_ROWS) -> Any:
    """Monthly FNO encodings [N, 3, 32] of x [N, 3, 2, 24, 72] (constants, no autograd).

    Only this precomputation is run under no_grad.  The modulation -> temporal module ->
    head path used for fitting is fully differentiable.
    """
    n = int(x.shape[0])
    outs: List[Any] = []
    with torch.no_grad():
        for idx in torch.arange(n).split(int(batch_rows)):
            xb = x[idx]
            bs = int(xb.shape[0])
            frames = xb.reshape(bs * MONTHS, *tuple(xb.shape[2:]))
            outs.append(model.encoder(frames).reshape(bs, MONTHS, FEATURE_DIM))
    return torch.cat(outs, dim=0).detach().clone()


def forward_from_modulated(model: Any, h: Any) -> Any:
    """Original network tail: temporal module (position embedding + Transformer) and head."""
    return model.head(model.temporal_module(h)).squeeze(-1)


def gate_factors(b: Any, w: Optional[Any], a: Any) -> Any:
    """g = 1 + 0.20 tanh(b + a @ w) for a [B, 3, k]; returns [B, 3] in [0.8, 1.2]."""
    batch, months = int(a.shape[0]), int(a.shape[1])
    logit = b.reshape(1, 1).expand(batch, months)
    if w is not None:
        logit = logit + a @ w
    return 1.0 + GATE_SCALE * torch.tanh(logit)


def modulate(z: Any, g: Any) -> Any:
    """z [B, 3, 32] * g [B, 3] (same factor for all 32 channels of a month)."""
    return z * g.unsqueeze(-1)


def ensemble_forward(models: Sequence[Any], zs: Sequence[Any], g: Any) -> Any:
    """Mean over the seed members of the modulated forward pass -> [B]."""
    if not (len(models) == len(zs) == N_MEMBERS):
        raise ValueError(
            f"Expected {N_MEMBERS} models and encodings, got {len(models)} and {len(zs)}"
        )
    outs = [forward_from_modulated(m, modulate(z, g)) for m, z in zip(models, zs)]
    return torch.stack(outs, dim=0).mean(dim=0)


def check_zero_gate(
    models: Sequence[Any],
    z_by_seed: Sequence[Any],
    archived: Mapping[int, Sequence[float]],
    seeds: Sequence[int] = SEEDS,
    tol: float = ZERO_GATE_TOL,
    batch_rows: int = ENCODE_BATCH_ROWS,
) -> Dict[str, float]:
    """All-zero coefficients must reproduce every archived per-seed post prediction.

    Numerics: the archived predictions came from an eval()/inference_mode pass, where
    PyTorch may use the fused Transformer fast path; the fitting path (inputs that need
    grad) is forced onto the slow path.  The two agree to float32 round-off (~1e-7), hence
    the 1e-5 tolerance.  This check itself runs under no_grad, like the archived pass.
    Also returns max |recomputed 3-seed mean - archived 3-seed mean| under key 'ensemble'.
    """
    if not (len(models) == len(z_by_seed) == len(seeds) == N_MEMBERS):
        raise ValueError(f"Expected {N_MEMBERS} models, encodings and seeds")
    report: Dict[str, float] = {}
    recomputed: List[Any] = []
    for model, z, seed in zip(models, z_by_seed, seeds):
        n = int(z.shape[0])
        b0 = torch.zeros((), dtype=torch.float32)
        w0 = torch.zeros(N_AUX, dtype=torch.float32)
        outs: List[Any] = []
        with torch.no_grad():
            for idx in torch.arange(n).split(int(batch_rows)):
                zb = z[idx]
                g = gate_factors(b0, w0, torch.zeros(int(zb.shape[0]), MONTHS, N_AUX))
                outs.append(forward_from_modulated(model, modulate(zb, g)))
        pred = torch.cat(outs).double().numpy()
        ref = np.asarray([float(v) for v in archived[seed]], dtype=np.float64)
        if pred.shape != ref.shape:
            raise ValueError(f"Zero-gate shape mismatch for seed {seed}")
        err = np.abs(pred - ref)
        worst = float(err.max())
        if not np.all(np.isfinite(err)) or worst > tol:
            raise ValueError(
                f"Zero-gate recovery failed for seed {seed}: max |err| = {worst:.3e} > {tol:.0e}"
            )
        report[f"seed_{seed}"] = worst
        recomputed.append(pred)
    ens_ref = np.asarray(
        score_djf.compute_ensemble([archived[s] for s in seeds]), dtype=np.float64
    )
    ens_err = float(np.abs(np.mean(np.stack(recomputed, axis=0), axis=0) - ens_ref).max())
    if not np.isfinite(ens_err) or ens_err > tol:
        raise ValueError(f"Zero-gate ensemble mismatch: max |err| = {ens_err:.3e} > {tol:.0e}")
    report["ensemble"] = ens_err
    return report


# ----------------------------------------------------------------------------
# Fold-local preprocessing and gate fitting
# ----------------------------------------------------------------------------
def training_years(test_year: int, years: Sequence[int]) -> List[int]:
    """Winters 1984..Y-2 (the first year of the calendar up to test_year - 2)."""
    return [int(y) for y in years if int(y) <= int(test_year) - 2]


def fold_statistics(aux_train: Any) -> Tuple[Any, Any]:
    """Mean and population std (ddof=0) per calendar month and variable, training rows only."""
    arr = np.asarray(aux_train, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (len(AUX_MONTHS), N_AUX):
        raise ValueError(f"aux_train must be [n, 3, 5], got {arr.shape}")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=0)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0.0)):
        raise ValueError("Zero or non-finite training std in an auxiliary month/variable")
    return mean, std


def shift_training_years(a_train: Any, shift: int = 1) -> Any:
    """Negative control: roll the whole [3, 5] auxiliary block by ``shift`` winters.

    ``a_train`` holds the training winters in ascending order only; the roll is circular
    inside that block, months and variables move together, ocean features and labels do not.
    """
    return np.roll(np.asarray(a_train), int(shift), axis=0)


def fit_gate(
    models: Sequence[Any],
    z_train: Sequence[Any],
    a_train: Any,
    y_train: Any,
    steps: int = N_STEPS,
    lr: float = LEARNING_RATE,
    l2: float = L2_WEIGHT,
) -> Dict[str, Any]:
    """Full-batch Adam from all-zero coefficients; backbone frozen, gradient reaches b, w.

    a_train [n, 3, k] (k may be 0), y_train [n], z_train one [n, 3, 32] tensor per seed.
    Loss = MSE(mean over seeds of the modulated forecast, y) + l2 * (b^2 + sum w^2).
    """
    assert_frozen(models)
    k = int(a_train.shape[2])
    b = torch.zeros((), dtype=torch.float32, requires_grad=True)
    w = torch.zeros(k, dtype=torch.float32, requires_grad=True) if k > 0 else None
    params = [b] + ([w] if w is not None else [])
    opt = torch.optim.Adam(params, lr=float(lr))
    history: List[float] = []
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        g = gate_factors(b, w, a_train)
        pred = ensemble_forward(models, z_train, g)
        penalty = b * b
        if w is not None:
            penalty = penalty + (w * w).sum()
        loss = torch.mean((pred - y_train) ** 2) + float(l2) * penalty
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"Non-finite fusion loss at step {step + 1}")
        loss.backward()
        for p in params:
            if p.grad is None or not bool(torch.isfinite(p.grad).all().item()):
                raise RuntimeError("Gradient did not reach the modulation coefficients")
        history.append(float(loss.detach().item()))
        opt.step()
    n_steps = int(float(opt.state[b]["step"])) if steps > 0 else 0
    # loss_history[i] is the loss BEFORE update i+1; evaluate once more at the final
    # coefficients (no_grad, reporting only) so the post-100-update loss is recorded too.
    with torch.no_grad():
        g_fin = gate_factors(b, w, a_train)
        pen_fin = b * b
        if w is not None:
            pen_fin = pen_fin + (w * w).sum()
        loss_final = float(
            (torch.mean((ensemble_forward(models, z_train, g_fin) - y_train) ** 2)
             + float(l2) * pen_fin).item()
        )
    assert_frozen(models)
    return {
        "b": b.detach().clone(),
        "w": None if w is None else w.detach().clone(),
        "loss_history": history,
        "loss_final": loss_final,
        "n_steps": n_steps,
    }


def run_fold(
    models: Sequence[Any],
    z_all: Sequence[Any],
    aux_all: Any,
    truth: Any,
    test_year: int,
    years: Optional[Sequence[int]] = None,
    scheme_names: Optional[Sequence[str]] = None,
    steps: int = N_STEPS,
) -> Dict[str, Dict[str, Any]]:
    """Fit and predict test_year for the trained schemes using winters <= test_year - 2 only.

    z_all: one [N, 3, 32] tensor per seed; aux_all [N, 3, 5]; truth [N]; rows follow
    ``years``.  Only the training rows enter statistics, targets and the fit; the test row
    contributes its features to the prediction only.
    """
    year_list = [int(y) for y in (aux.FULL_YEARS if years is None else years)]
    if int(test_year) not in year_list:
        raise ValueError(f"test year {test_year} not in calendar")
    ti = year_list.index(int(test_year))
    train_years = training_years(test_year, year_list)
    if len(train_years) < MIN_TRAIN_WINTERS:
        raise ValueError(f"Fewer than {MIN_TRAIN_WINTERS} training winters for {test_year}")
    train_idx = np.asarray([year_list.index(y) for y in train_years], dtype=np.int64)
    if int(train_idx.max()) >= ti - 1 or list(train_idx) != sorted(train_idx):
        raise ValueError("Training rows must be ascending and end at test_year - 2")
    aux_arr = np.asarray(aux_all, dtype=np.float64)
    truth_arr = np.asarray(truth, dtype=np.float64)
    n = len(year_list)
    if aux_arr.shape != (n, len(AUX_MONTHS), N_AUX) or truth_arr.shape != (n,):
        raise ValueError("aux_all / truth do not match the calendar")
    for z in z_all:
        if tuple(z.shape) != (n, MONTHS, FEATURE_DIM):
            raise ValueError("z_all entries must be [N, 3, 32]")

    mean, std = fold_statistics(aux_arr[train_idx])
    a_train_all = (aux_arr[train_idx] - mean) / std
    a_test_all = (aux_arr[ti:ti + 1] - mean) / std
    idx_t = torch.as_tensor(train_idx)
    z_train = [z[idx_t] for z in z_all]
    z_test = [z[ti:ti + 1] for z in z_all]
    y_train = torch.as_tensor(truth_arr[train_idx].astype(np.float32))

    wanted = set(SCHEME_NAMES if scheme_names is None else scheme_names)
    out: Dict[str, Dict[str, Any]] = {}
    for name, cols, shifted in SCHEMES:
        if cols is None or name not in wanted:
            continue
        col_idx = np.asarray(cols, dtype=np.int64)
        a_tr = a_train_all[:, :, col_idx]
        if shifted:
            a_tr = shift_training_years(a_tr, 1)
        a_te = a_test_all[:, :, col_idx]
        fit = fit_gate(
            models, z_train,
            torch.as_tensor(np.ascontiguousarray(a_tr).astype(np.float32)),
            y_train, steps=steps,
        )
        with torch.no_grad():
            g_test = gate_factors(
                fit["b"], fit["w"],
                torch.as_tensor(np.ascontiguousarray(a_te).astype(np.float32)),
            )
            pred = float(ensemble_forward(models, z_test, g_test).reshape(-1)[0].item())
        w_val = [] if fit["w"] is None else [float(v) for v in fit["w"].tolist()]
        out[name] = {
            "pred": pred,
            "b": float(fit["b"].item()),
            "w": w_val,
            "cols": tuple(cols),
            "n_train": int(train_idx.size),
            "n_steps": int(fit["n_steps"]),
            "loss_first": float(fit["loss_history"][0]),
            "loss_step100_pre_update": float(fit["loss_history"][-1]),
            "loss_final": float(fit["loss_final"]),
            "loss_history": list(fit["loss_history"]),
        }
    return out


def run_all_folds(
    models: Sequence[Any],
    z_all: Sequence[Any],
    aux_all: Any,
    truth: Any,
    years: Optional[Sequence[int]] = None,
    eval_years: Sequence[int] = aux.EVAL_YEARS,
    steps: int = N_STEPS,
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {
        s[0]: [] for s in SCHEMES if s[1] is not None
    }
    for year in eval_years:
        fold = run_fold(models, z_all, aux_all, truth, int(year), years=years, steps=steps)
        for name, rec in fold.items():
            results[name].append(rec)
    return results


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def pair_list() -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = [(BIAS, RAW)]
    for exp in (PRESSURE, OLR, JOINT, JOINT_SHIFT):
        pairs.append((exp, RAW))
        pairs.append((exp, BIAS))
    pairs.append((JOINT, JOINT_SHIFT))
    return pairs


def assemble_outputs(
    truth_eval: Any,
    preds: Mapping[str, Any],
    details: Mapping[str, Sequence[Mapping[str, Any]]],
    n_boot: int = aux.DEFAULT_BOOTSTRAP_N,
    boot_seed: int = aux.DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, List[List[Any]]]:
    """metrics / paired (summaries) and yearly rows (server only) from 18 predictions each."""
    truth_arr = np.asarray(truth_eval, dtype=np.float64)
    metrics: Dict[str, Dict[str, float]] = {}
    metrics_rows: List[List[Any]] = []
    for name, cols, _ in SCHEMES:
        pred = np.asarray(preds[name], dtype=np.float64)
        if pred.shape != (aux.N_EVAL_YEARS,):
            raise ValueError(f"{name}: expected {aux.N_EVAL_YEARS} predictions")
        m = aux.compute_metrics(aux.EVAL_YEARS, truth_arr, pred)
        metrics[name] = m
        metrics_rows.append([
            MEMBER, "ensemble_mean", SEED_LABEL, name, aux.N_EVAL_YEARS,
            aux.EVAL_FIRST_YEAR, aux.EVAL_LAST_YEAR, 0 if cols is None else len(cols),
            fwa._f(m["rmse"]), fwa._f(m["r"]), fwa._f(m["mae"]), fwa._f(m["bias"]),
            fwa._f(m["std_ratio"]), fwa._f(m["rmse_2000_2008"]), fwa._f(m["rmse_2009_2017"]),
            0 if cols is None else 1 + len(cols),
        ])
    paired_rows: List[List[Any]] = []
    np_preds = {k: np.asarray(v, dtype=np.float64) for k, v in preds.items()}
    for exp, comp in pair_list():
        row = fwa.paired_row(MEMBER, exp, comp, truth_arr, np_preds, metrics, n_boot, boot_seed)
        row.append("true" if (exp, comp) in PRIMARY_PAIRS else "false")
        paired_rows.append(row)
    yearly_rows: List[List[Any]] = []
    for name, cols, _ in SCHEMES:
        for i, year in enumerate(aux.EVAL_YEARS):
            t = float(truth_arr[i])
            p = float(np_preds[name][i])
            tail: List[Any] = [""] * (len(YEARLY_HEADER) - 5)
            if cols is not None:
                rec = details[name][i]
                coefs = [""] * N_AUX
                for c, val in zip(rec["cols"], rec["w"]):
                    coefs[c] = fwa._f(val)
                tail = [
                    rec["n_train"], fwa._f(rec["loss_first"]),
                    fwa._f(rec["loss_step100_pre_update"]), fwa._f(rec["loss_final"]),
                    fwa._f(rec["b"]),
                ] + coefs
            yearly_rows.append([name, year, fwa._f(t), fwa._f(p), fwa._f(p - t)] + tail)
    return {"metrics": metrics_rows, "paired": paired_rows, "yearly": yearly_rows}


# ----------------------------------------------------------------------------
# Sealed verification and pipeline
# ----------------------------------------------------------------------------
def check_code_digests(sealed: Mapping[str, Any], repo_root: Path) -> Dict[str, str]:
    """Current train_djf.py / factorial.py must equal the digests sealed in all 18 runs."""
    current = train_djf.compute_code_sha256(Path(repo_root), strict=True)
    recorded = sealed["train_code_sha256"]
    for key in score_djf.EXPECTED_CODE_HASH_KEYS:
        if current.get(key) != recorded.get(key):
            raise ValueError(f"Script digest of {key} differs from the sealed training runs")
    return {k: str(current[k]) for k in score_djf.EXPECTED_CODE_HASH_KEYS}


def member_file_digests(runs_root: Path) -> Dict[str, str]:
    """SHA256 (relative names) of run.json and predictions.csv of all 18 members, plus
    post.pt of only the 3 FNO+Transformer seeds that are actually loaded."""
    out: Dict[str, str] = {}
    for _tid, spatial, temporal, seed in score_djf.canonical_run_specs():
        name = f"{spatial}-{temporal}-{seed}"
        files = ["run.json", "predictions.csv"]
        if spatial == SPATIAL and temporal == TEMPORAL and seed in SEEDS:
            files.append("post.pt")
        for fname in files:
            out[f"{name}/{fname}"] = aux.sha256_file(Path(runs_root) / name / fname)
    return out


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(str(path), mode)
    except OSError:
        pass


def write_outputs(out_dir: Path, texts: Mapping[str, str], meta: Mapping[str, Any]) -> None:
    json.dumps(meta, allow_nan=False)  # fail before touching the disk
    old_umask = os.umask(0o077)
    try:
        aux.check_output_dir(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _chmod(out_dir, 0o700)
        for name, text in texts.items():
            aux.atomic_write_text(out_dir / name, text)
            _chmod(out_dir / name, 0o600)
        aux.atomic_write_json(out_dir / "run_meta.json", meta)
        _chmod(out_dir / "run_meta.json", 0o600)
    finally:
        os.umask(old_umask)


def _version(module_name: str) -> Optional[str]:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", None))
    except ImportError:
        return None


def build_run_meta(
    zero_gate: Mapping[str, float],
    code_digests: Mapping[str, str],
    member_digests: Mapping[str, str],
    input_sha256: Mapping[str, str],
    audit_csv_sha256: str,
    threads: int,
    n_boot: int,
    boot_seed: int,
    params_total: int,
) -> Dict[str, Any]:
    """Server-only metadata: no absolute paths, user names or credentials."""
    modules = {
        "fno_feature_fusion.py": Path(__file__),
        "fno_winter_aux.py": Path(fwa.__file__),
        "grid_aux.py": Path(grid_aux.__file__),
        "nino_auxiliary.py": Path(aux.__file__),
        "score_djf.py": Path(score_djf.__file__),
        "train_djf.py": Path(train_djf.__file__),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "backbone": {
            "spatial": SPATIAL, "temporal": TEMPORAL, "stage": STAGE, "seeds": list(SEEDS),
            "frozen": True, "mode": "eval", "requires_grad": False,
            "parameters_real_equivalent_per_member": int(params_total),
        },
        "design": {
            "gate": "g = 1 + 0.20 * tanh(b + w . a_{m-1}); z_tilde = g * z (per month)",
            "gate_scale": GATE_SCALE, "gate_range": [1.0 - GATE_SCALE, 1.0 + GATE_SCALE],
            "ocean_months": list(OCEAN_MONTHS), "aux_months": list(AUX_MONTHS),
            "aux_variables": list(AUX_COLUMN_NAMES),
            "coefficients_shared_over": ["months", "seeds"],
            "loss": "MSE(3-seed mean forecast, truth) + 0.01 * (b^2 + sum w^2)",
            "l2_weight": L2_WEIGHT, "optimizer": "Adam full batch", "learning_rate": LEARNING_RATE,
            "steps": N_STEPS, "initial_coefficients": "all zero",
            "train_years": "1984..Y-2", "eval_years": [aux.EVAL_FIRST_YEAR, aux.EVAL_LAST_YEAR],
            "standardisation": "per fold, per calendar month and variable, training mean and population std",
            "negative_control": "all auxiliary columns rolled by one winter inside the training fold",
            "early_stopping": False, "per_year_hyperparameter_selection": False,
            "raw_reference": "archived 3-seed post mean (zero-gate recomputed and checked)",
        },
        "schemes": {
            name: {"aux_columns": None if cols is None else [AUX_COLUMN_NAMES[c] for c in cols],
                   "n_coefficients": None if cols is None else 1 + len(cols),
                   "shifted_training_years": bool(shifted)}
            for name, cols, shifted in SCHEMES
        },
        "zero_gate_check": {"tolerance": ZERO_GATE_TOL, "max_abs_error": dict(zero_gate)},
        "bootstrap": {
            "n_resamples": int(n_boot), "block_len": aux.PRIMARY_BLOCK_LEN,
            "sensitivity_block_lens": list(aux.SENSITIVITY_BLOCK_LENS), "seed": int(boot_seed),
            "seed_rule": "seed for block 3; seed + 2 for block 2; seed + 5 for block 5",
            "leave_one_winter_out": True, "refit": False,
            "inherited_non_prespecified": [
                "rmse_diff_excl_2015 (paired.csv column, inherited from fno_winter_aux; "
                "not defined in docs/feature-fusion.md)"
            ],
        },
        "sealed_train_code_sha256": dict(code_digests),
        "member_file_sha256": dict(member_digests),
        "input_sha256": dict(input_sha256),
        "audit_csv_sha256": audit_csv_sha256,
        "code_sha256": {k: aux.sha256_file(v.resolve()) for k, v in modules.items()},
        "versions": {
            "python": platform.python_version(), "torch": _version("torch"),
            "numpy": _version("numpy"), "scipy": _version("scipy"),
            "netCDF4": _version("netCDF4"),
        },
        "threads": int(threads),
        "outputs": list(OUTPUT_FILES),
        "notes": "yearly_predictions.csv and run_meta.json are server-only.",
    }


def run_pipeline(
    runs_root: Path,
    out_dir: Path,
    data_dir: Path,
    threads: int = 1,
    external_dir: Optional[Path] = None,
    audit_csv: Path = Path("results/nino34/source_audit.csv"),
    n_boot: int = aux.DEFAULT_BOOTSTRAP_N,
    boot_seed: int = aux.DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    _require_deps()
    validate_constants()
    runs_root, out_dir, data_dir = Path(runs_root), Path(out_dir), Path(data_dir)
    external_dir = Path(external_dir) if external_dir is not None else data_dir / "external"
    audit_csv = Path(audit_csv)
    aux.check_output_dir(out_dir)

    torch.set_num_threads(int(threads))
    torch.use_deterministic_algorithms(True)

    # 1. Sealed verification of the 18 runs, current script digests, member-file digests.
    sealed = score_djf.load_factorial_runs(runs_root)
    code_digests = check_code_digests(sealed, REPO_ROOT)
    digests_before = member_file_digests(runs_root)
    truth_full, seed_preds = fwa.select_fno_transformer_post(sealed)
    truth_arr = np.asarray(truth_full, dtype=np.float64)

    # 2. Atmospheric months (SHA256-verified sources).
    monthly, input_sha = grid_aux.load_sources(external_dir, audit_csv)
    aux_all = build_aux_array(monthly, aux.FULL_YEARS)

    # 3. GODAS inputs exactly as in training/evaluation (skip 2 rows, slice 27:30, SST + t300).
    backend = train_djf.TorchBackend(repo_root=REPO_ROOT)
    x, y, n_rows = backend.load_source(data_dir, "GODAS", smoke=False, synthetic=False, seed=0)
    if int(n_rows) != aux.N_FULL_YEARS or tuple(x.shape) != (aux.N_FULL_YEARS, MONTHS, 2, 24, 72):
        raise ValueError(f"Unexpected GODAS input shape {tuple(x.shape)}")
    y_np = np.asarray([float(v) for v in y.tolist()], dtype=np.float64)
    if float(np.max(np.abs(y_np - truth_arr))) > score_djf.TRUTH_ABS_TOL:
        raise ValueError("GODAS labels differ from the archived truth")

    # 4. Frozen models and per-seed monthly encodings; zero-gate recovery per year.
    _, count_parameters = import_factorial()
    models = [load_frozen_model(runs_root / f"{SPATIAL}-{TEMPORAL}-{s}") for s in SEEDS]
    params_total = int(count_parameters(models[0], real_equivalent=True))
    expected_params = int(sealed["parameters_by_method"][f"{SPATIAL}_{TEMPORAL}"])
    if params_total != expected_params:
        raise ValueError("Loaded network parameter count differs from run.json")
    assert_frozen(models)
    z_all = [encode_months(m, x) for m in models]
    zero_gate = check_zero_gate(models, z_all, seed_preds)

    # 5. Fits and predictions for 2000..2017.
    details = run_all_folds(models, z_all, aux_all, truth_arr)
    ens_full = np.asarray(score_djf.compute_ensemble([seed_preds[s] for s in SEEDS]))
    start = aux.FULL_YEARS.index(aux.EVAL_FIRST_YEAR)
    truth_eval = truth_arr[start:]
    preds: Dict[str, Any] = {RAW: ens_full[start:]}
    for name, recs in details.items():
        preds[name] = np.asarray([r["pred"] for r in recs], dtype=np.float64)
        if any(r["n_steps"] != N_STEPS for r in recs):
            raise RuntimeError("A fold did not take exactly the fixed number of steps")
    assert_frozen(models)

    rows = assemble_outputs(truth_eval, preds, details, n_boot, boot_seed)

    # 6. Frozen inputs must be unchanged by the run.
    if member_file_digests(runs_root) != digests_before:
        raise RuntimeError("A sealed member file changed during the run")

    texts = {
        "metrics.csv": aux.format_csv_text(METRICS_HEADER, rows["metrics"]),
        "paired.csv": aux.format_csv_text(PAIRED_HEADER, rows["paired"]),
        "yearly_predictions.csv": aux.format_csv_text(YEARLY_HEADER, rows["yearly"]),
    }
    meta = build_run_meta(
        zero_gate, code_digests, digests_before, input_sha, aux.sha256_file(audit_csv),
        threads, n_boot, boot_seed, params_total,
    )
    write_outputs(out_dir, texts, meta)
    return {"metrics_rows": len(rows["metrics"]), "paired_rows": len(rows["paired"]),
            "yearly_rows": len(rows["yearly"])}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bounded atmospheric modulation of the frozen FNO+Transformer DJF features."
    )
    p.add_argument("--runs-root", type=Path, required=True, help="Sealed 18-run factorial root.")
    p.add_argument("--out", type=Path, required=True,
                   help="New or empty directory; a failed partial run needs a fresh --out.")
    p.add_argument("--data", type=Path, required=True,
                   help="Directory that directly holds the archived GODAS NetCDF input and "
                        "label files (not a parent of them).")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--external-dir", type=Path, default=None,
                   help="Atmospheric source files (default: <data>/external).")
    p.add_argument("--audit-csv", type=Path, default=Path("results/nino34/source_audit.csv"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    res = run_pipeline(args.runs_root, args.out, args.data, args.threads,
                       args.external_dir, args.audit_csv)
    print("FNO_FEATURE_FUSION_OK metrics=%d paired=%d yearly=%d"
          % (res["metrics_rows"], res["paired_rows"], res["yearly_rows"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
