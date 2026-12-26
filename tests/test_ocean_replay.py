"""Unit and upstream contract tests for ocean.replay."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    from scipy.io import netcdf_file

    HAS_SCIPY = True
except ImportError:
    netcdf_file = None  # type: ignore[assignment]
    HAS_SCIPY = False

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

from ocean import replay

BASE_MODELS = ("A", "B", "C", "Hu")
ABC_MODELS = ("A", "B", "C")
SEEDS = (42, 43, 44, 45, 46)
EPOCHS = (4, 8, 12)
STEPS = (0, 24, 72, 144, 240)
DEV_SHAPE = (23, 12, 22)
EVAL_SHAPE = (34, 12, 22)
CSV_COLUMNS = (
    "model",
    "epoch",
    "step",
    "mean_seed_rmse",
    "ensemble_r",
    "ensemble_rmse",
    "long_r",
    "long_rmse",
    "selected",
)
CORE_CODE_RELPATHS = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
EXTRA_PKG_FILES = (
    "ocean/select.py",
    "ocean/evaluate.py",
    "ocean/replay.py",
)
ARCHIVE_ARRAY_KEYS = ("fields", "labels", "wet", "lat", "lon")
MODEL_PARAMS = {
    "A": (120000, 120000),
    "B": (125000, 125000),
    "C": (118000, 118000),
    "Hu": (210000, 210000),
    "S": (124500, 124500),
}
SEASON_LABELS = (
    "JFM",
    "FMA",
    "MAM",
    "AMJ",
    "MJJ",
    "JJA",
    "JAS",
    "ASO",
    "SON",
    "OND",
    "NDJ",
    "DJF",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_code_digest(code_map: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for key in sorted(code_map):
        h.update(f"{key}:{code_map[key]}\n".encode("utf-8"))
    return h.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _default_config() -> Dict[str, Any]:
    return {
        "months": 3,
        "pre_epochs": 12,
        "pre_checkpoints": [4, 8, 12],
        "ft_steps": [0, 24, 72, 144, 240],
        "batch_size": 32,
        "pre_lr": 0.0004,
        "ft_lr": 0.0001,
        "weight_decay": 0.001,
        "grad_clip": 1.0,
        "cmip5_train_range": [2, 141],
        "soda_dev_train_range": [2, 72],
        "soda_dev_val_range": [77, 100],
        "soda_refit_range": [2, 100],
    }


def _make_archive_digest(name: str, rows: int, members: int, salt: str = "std") -> Dict[str, Any]:
    specs = {
        "fields": ([members, 12 * rows + 24, 2, 24, 72], "float32"),
        "labels": ([members, rows, 12], "float32"),
        "wet": ([members, 2, 24, 72], "bool"),
        "lat": ([24], "float32"),
        "lon": ([72], "float32"),
    }
    arrays: Dict[str, Dict[str, Any]] = {}
    hasher = hashlib.sha256()
    hasher.update(f"archive={name}\n".encode("utf-8"))
    for attr in ARCHIVE_ARRAY_KEYS:
        shape, dtype = specs[attr]
        digest = _sha256_bytes(f"{salt}:{name}:{attr}:{shape}:{dtype}".encode("utf-8"))
        arrays[attr] = {"shape": shape, "dtype": dtype, "sha256": digest}
        hasher.update(f"{attr}:{shape}:{dtype}:{digest}\n".encode("utf-8"))
    return {"name": name, "arrays": arrays, "sha256": hasher.hexdigest()}


def _make_data_digest(
    archives: Mapping[str, Mapping[str, Any]],
    issue_counts: Mapping[str, int],
) -> Dict[str, Any]:
    combined = hashlib.sha256()
    for name in sorted(archives):
        combined.update(f"archive:{name}:{archives[name]['sha256']}\n".encode("utf-8"))
    for key in sorted(issue_counts):
        combined.update(f"issues:{key}:{int(issue_counts[key])}\n".encode("utf-8"))
    return {
        "archives": {k: dict(v) for k, v in archives.items()},
        "issue_counts": {k: int(v) for k, v in issue_counts.items()},
        "sha256": combined.hexdigest(),
    }


def _create_fake_pkg_dir(root: Path) -> Path:
    pkg_dir = root / "ocean"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for rel in CORE_CODE_RELPATHS + EXTRA_PKG_FILES:
        target = root.joinpath(*rel.split("/"))
        target.write_text(f"# synthetic {rel}\n", encoding="utf-8")
    return pkg_dir


def _build_synthetic_dev_truth(rng: Any) -> Any:
    years = np.linspace(-1.5, 1.5, 23, dtype=np.float32)[:, None, None]
    seasons = np.linspace(0.6, 1.4, 12, dtype=np.float32)[None, :, None]
    leads = np.linspace(0.8, 1.2, 22, dtype=np.float32)[None, None, :]
    noise = rng.normal(0.0, 0.25, size=DEV_SHAPE).astype(np.float32)
    return np.ascontiguousarray(years * seasons * leads + noise, dtype=np.float32)


def _rmse_cells(pred: Any, truth: Any) -> Any:
    diff = pred.astype(np.float64) - truth.astype(np.float64)
    return np.sqrt(np.mean(diff * diff, axis=0))


def _pearson_r_cells(pred: Any, truth: Any, *, allow_undefined: bool = False) -> Any:
    p = pred.astype(np.float64)
    t = truth.astype(np.float64)
    p_const = np.all(p == p[0:1], axis=0)
    pc = p - np.mean(p, axis=0, keepdims=True)
    tc = t - np.mean(t, axis=0, keepdims=True)
    p_ss = np.sum(pc * pc, axis=0)
    t_ss = np.sum(tc * tc, axis=0)
    if not allow_undefined:
        return np.clip(np.sum(pc * tc, axis=0) / (np.sqrt(p_ss) * np.sqrt(t_ss)), -1.0, 1.0)
    out = np.full(p.shape[1:], np.nan, dtype=np.float64)
    mask = (p_ss > 0.0) & (~p_const)
    if bool(np.any(mask)):
        out[mask] = np.clip(
            np.sum(pc * tc, axis=0)[mask] / (np.sqrt(p_ss[mask]) * np.sqrt(t_ss[mask])),
            -1.0,
            1.0,
        )
    return out


def _eval_metrics(pred: Any, truth: Any) -> Dict[str, float]:
    p = pred.astype(np.float64)
    t = truth.astype(np.float64)
    err = p - t
    rmse_grid = np.sqrt(np.mean(err * err, axis=0))
    bias_grid = np.mean(err, axis=0)
    dp = p - np.mean(p, axis=0, keepdims=True)
    dt = t - np.mean(t, axis=0, keepdims=True)
    sp = np.sqrt(np.mean(dp * dp, axis=0))
    st = np.sqrt(np.mean(dt * dt, axis=0))
    r_grid = np.mean(dp * dt, axis=0) / (sp * st)
    amp_grid = sp / st
    return {
        "mean_r": float(np.mean(r_grid)),
        "mean_rmse": float(np.mean(rmse_grid)),
        "mean_bias": float(np.mean(bias_grid)),
        "mean_amp_ratio": float(np.mean(amp_grid)),
        "long_r": float(np.mean(r_grid[:, 11:22])),
        "long_rmse": float(np.mean(rmse_grid[:, 11:22])),
    }


def _make_dev_run(
    run_dir: Path,
    *,
    pkg_dir: Optional[Path] = None,
    trigger_s: bool = False,
    exact_tie_model: Optional[str] = None,
    exact_tie_abc: bool = False,
    exact_tie_bc: bool = False,
    boundary_exact_ab_copy: bool = False,
    boundary_b_equal_r_better_rmse: bool = False,
    unselected_constant_cell: bool = False,
) -> Dict[str, Any]:
    """Create a complete synthetic dev run, dev_summary.csv, and hardened selection.json."""
    rng = np.random.default_rng(12345)
    truth = _build_synthetic_dev_truth(rng)
    models = BASE_MODELS + ("S",) if trigger_s else BASE_MODELS
    cfg = _default_config()

    if pkg_dir is None:
        select_py_sha = _sha256_file(REPO_ROOT / "ocean" / "select.py")
        core_code_map = {
            rel: _sha256_file(REPO_ROOT.joinpath(*rel.split("/")))
            for rel in CORE_CODE_RELPATHS
        }
    else:
        select_py_sha = _sha256_file(pkg_dir / "select.py")
        core_code_map = {
            rel: _sha256_file(pkg_dir.parent.joinpath(*rel.split("/")))
            for rel in CORE_CODE_RELPATHS
        }
    core_code_digest = _canonical_code_digest(core_code_map)
    selection_code_map = dict(core_code_map)
    selection_code_map["ocean/select.py"] = select_py_sha

    cmip5_arch = _make_archive_digest("CMIP5", rows=141, members=21, salt="replay-test")
    soda_arch = _make_archive_digest("SODA", rows=100, members=1, salt="replay-test")
    dev_data_digest = _make_data_digest(
        {"CMIP5": cmip5_arch, "SODA": soda_arch},
        {"cmip5_train": 100, "soda_dev_train": 50, "soda_dev_val": 23},
    )

    dev_digests: Dict[str, str] = {}
    all_rows: List[Dict[str, Any]] = []
    chosen: Dict[str, Dict[str, Any]] = {}

    base_noise_a = rng.normal(0.0, 0.35, size=(len(SEEDS),) + DEV_SHAPE).astype(np.float32)
    base_noise_b = rng.normal(0.0, 0.35, size=(len(SEEDS),) + DEV_SHAPE).astype(np.float32)
    # Zero-mean centered basis so power-of-2 scaling preserves exact IEEE-754 Pearson r.
    centered_base = (truth - np.mean(truth, axis=0, keepdims=True)).astype(np.float32)
    # Ensure exact zero-mean float32 array near truth so B beats C and 2.0*B preserves exact IEEE-754 Pearson r while worsening RMSE.
    tied_base_pred = np.ascontiguousarray(
        centered_base + 0.3 * (base_noise_a[0] - np.mean(base_noise_a[0], axis=0, keepdims=True)),
        dtype=np.float32,
    )
    tied_worse_rmse_pred = np.ascontiguousarray(
        tied_base_pred * np.float32(2.0),
        dtype=np.float32,
    )

    for m_idx, model in enumerate(models):
        seed_preds = np.empty((len(SEEDS), len(EPOCHS), len(STEPS)) + DEV_SHAPE, dtype=np.float32)
        for s_idx, seed in enumerate(SEEDS):
            for e_idx, epoch in enumerate(EPOCHS):
                for st_idx, step in enumerate(STEPS):
                    if boundary_exact_ab_copy and model in ("A", "B", "C"):
                        if model in ("A", "B"):
                            # Bit-for-bit identical copy -> exact tie in both long_r and long_rmse.
                            pred = tied_base_pred.copy()
                        else:
                            pred = (truth + base_noise_b[s_idx] * np.float32(1.2)).astype(np.float32)
                    elif boundary_b_equal_r_better_rmse and model in ("A", "B", "C"):
                        if model == "B":
                            pred = tied_base_pred.copy()
                        elif model == "A":
                            # Exact power-of-2 scale -> bit-for-bit equal Pearson r, strictly larger RMSE.
                            pred = tied_worse_rmse_pred.copy()
                        else:
                            pred = (truth + base_noise_b[s_idx] * np.float32(1.2)).astype(np.float32)
                    elif exact_tie_bc and model in ("A", "B", "C"):
                        if model == "A":
                            pred = (truth + base_noise_b[s_idx] * np.float32(1.3)).astype(np.float32)
                        else:
                            pred = (truth + base_noise_a[s_idx] * np.float32(0.5)).astype(np.float32)
                    elif exact_tie_abc and model in ABC_MODELS:
                        if (epoch, step) in ((4, 24), (8, 72)):
                            pred = (truth + base_noise_a[s_idx] * np.float32(0.8)).astype(np.float32)
                        else:
                            pred = (truth + base_noise_a[s_idx] * np.float32(1.4)).astype(np.float32)
                    elif exact_tie_model == model and (epoch, step) in ((4, 24), (4, 72), (8, 0)):
                        pred = (truth + base_noise_a[s_idx] * np.float32(0.5)).astype(np.float32)
                    else:
                        if model == "B" and trigger_s:
                            short_scale = 0.65
                            long_scale = 0.35
                        elif model == "A":
                            short_scale = 0.55 if not trigger_s else 0.70
                            long_scale = 0.65 if not trigger_s else 0.85
                        elif model == "C":
                            short_scale = 0.60 if not trigger_s else 0.72
                            long_scale = 0.72 if not trigger_s else 0.90
                        elif model == "Hu":
                            short_scale = 0.75
                            long_scale = 0.80
                        else:
                            short_scale = 0.62
                            long_scale = 0.68
                        ep_adj = 0.04 * (e_idx - 1) ** 2
                        st_adj = 0.03 * (st_idx - 2) ** 2
                        noise = rng.normal(
                            0.0,
                            0.45 + 0.05 * m_idx,
                            size=DEV_SHAPE,
                        ).astype(np.float32)
                        scale = np.full(DEV_SHAPE, short_scale + ep_adj + st_adj, dtype=np.float32)
                        scale[:, :, 11:22] = long_scale + ep_adj + st_adj
                        pred = truth + scale * noise
                        if model == "B" and trigger_s:
                            pred[:, :, 11:22] = truth[:, :, 11:22] * np.float32(0.98) + np.float32(
                                0.12
                            ) * rng.normal(0.0, 1.0, size=(23, 12, 11)).astype(np.float32)
                        elif trigger_s and model in ("A", "C"):
                            pred[:, :, 11:22] = truth[:, :, 11:22] * np.float32(0.70) + np.float32(
                                0.80
                            ) * rng.normal(0.0, 1.0, size=(23, 12, 11)).astype(np.float32)
                    seed_preds[s_idx, e_idx, st_idx] = pred.astype(np.float32, copy=False)

        if unselected_constant_cell and model == "A":
            # Make unselected (epoch=4, step=0) and (epoch=12, step=240) much worse and constant.
            seed_preds[:, 0, 0] = truth + np.float32(3.0)
            seed_preds[:, 0, 0, :, 2, 3] = np.float32(0.1)  # short-lead non-dyadic constant
            seed_preds[:, 2, 4] = truth + np.float32(3.0)
            seed_preds[:, 2, 4, :, 4, 15] = np.float32(0.1)  # long-lead non-dyadic constant

        p_total, p_train = MODEL_PARAMS[model]
        for s_idx, seed in enumerate(SEEDS):
            seed_dir = run_dir / "dev" / model / str(seed)
            seed_dir.mkdir(parents=True, exist_ok=True)
            pre_shas: Dict[str, str] = {}
            for epoch in EPOCHS:
                pt_path = seed_dir / f"pre{epoch:02d}.pt"
                pt_bytes = f"synthetic-pre-{model}-{seed}-{epoch}".encode("utf-8")
                pt_path.write_bytes(pt_bytes)
                pt_sha = _sha256_bytes(pt_bytes)
                pre_shas[str(epoch)] = pt_sha
                dev_digests[f"dev/{model}/{seed}/pre{epoch:02d}.pt"] = pt_sha

            npz_path = seed_dir / "dev.npz"
            np.savez(str(npz_path), pred=seed_preds[s_idx], truth=truth)
            npz_sha = _sha256_file(npz_path)
            dev_digests[f"dev/{model}/{seed}/dev.npz"] = npz_sha

            dev_rmse: Dict[str, Dict[str, float]] = {}
            for e_idx, epoch in enumerate(EPOCHS):
                dev_rmse[str(epoch)] = {}
                for st_idx, step in enumerate(STEPS):
                    dev_rmse[str(epoch)][str(step)] = float(
                        np.mean(_rmse_cells(seed_preds[s_idx, e_idx, st_idx], truth))
                    )

            done_payload: Dict[str, Any] = {
                "stage": "develop",
                "model": model,
                "seed": int(seed),
                "sha256": npz_sha,
                "pre_sha256": pre_shas,
                "config": dict(cfg),
                "threads": 4,
                "resumed": False,
                "params_total": p_total,
                "params_trainable": p_train,
                "elapsed_sec": 10.0,
                "cmip5_sec": 7.0,
                "soda_sec": 3.0,
                "pred_shape": [3, 5, 23, 12, 22],
                "truth_shape": [23, 12, 22],
                "dev_rmse": dev_rmse,
                "code_sha256": dict(core_code_map),
                "code_digest": core_code_digest,
                "data_digest": dev_data_digest,
            }
            done_sha = _write_json(seed_dir / "done.json", done_payload)
            dev_digests[f"dev/{model}/{seed}/done.json"] = done_sha

        model_rows: List[Dict[str, Any]] = []
        for e_idx, epoch in enumerate(EPOCHS):
            for st_idx, step in enumerate(STEPS):
                cand = seed_preds[:, e_idx, st_idx]
                mean_seed_rmse = float(
                    np.mean([float(np.mean(_rmse_cells(cand[i], truth))) for i in range(len(SEEDS))])
                )
                ens = np.mean(cand.astype(np.float64), axis=0)
                er = _pearson_r_cells(ens, truth, allow_undefined=True)
                ermse = _rmse_cells(ens, truth)
                ens_r = float(np.mean(er)) if bool(np.all(np.isfinite(er))) else None
                lr_slice = er[:, 11:22]
                long_r = float(np.mean(lr_slice)) if bool(np.all(np.isfinite(lr_slice))) else None
                model_rows.append(
                    {
                        "model": model,
                        "epoch": int(epoch),
                        "step": int(step),
                        "mean_seed_rmse": mean_seed_rmse,
                        "ensemble_r": ens_r,
                        "ensemble_rmse": float(np.mean(ermse)),
                        "long_r": long_r,
                        "long_rmse": float(np.mean(ermse[:, 11:22])),
                        "selected": False,
                    }
                )
        best = min(model_rows, key=lambda r: (r["mean_seed_rmse"], r["epoch"], r["step"]))
        for row in model_rows:
            if row["epoch"] == best["epoch"] and row["step"] == best["step"]:
                row["selected"] = True
        all_rows.extend(model_rows)
        chosen[model] = {
            "epoch": int(best["epoch"]),
            "step": int(best["step"]),
            "rmse": float(best["mean_seed_rmse"]),
            "ensemble_r": float(best["ensemble_r"]),
            "ensemble_rmse": float(best["ensemble_rmse"]),
            "long_r": float(best["long_r"]),
            "long_rmse": float(best["long_rmse"]),
        }

    rank = {"A": 0, "B": 1, "C": 2}
    primary = min(ABC_MODELS, key=lambda m: (chosen[m]["rmse"], rank[m]))
    static_req = bool(
        chosen["B"]["long_r"] > chosen["A"]["long_r"]
        and chosen["B"]["long_r"] > chosen["C"]["long_r"]
        and chosen["B"]["long_rmse"] < chosen["A"]["long_rmse"]
        and chosen["B"]["long_rmse"] < chosen["C"]["long_rmse"]
    )
    if trigger_s:
        assert static_req, "Fixture failed to trigger static control S"
    if boundary_exact_ab_copy or boundary_b_equal_r_better_rmse:
        assert chosen["B"]["long_r"] == chosen["A"]["long_r"], "Expected exact IEEE-754 tie in long_r"
        assert not static_req, "Boundary tie must not trigger S"

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in all_rows:
        writer.writerow(
            [
                row["model"],
                row["epoch"],
                row["step"],
                repr(float(row["mean_seed_rmse"])),
                "" if row["ensemble_r"] is None else repr(float(row["ensemble_r"])),
                repr(float(row["ensemble_rmse"])),
                "" if row["long_r"] is None else repr(float(row["long_r"])),
                repr(float(row["long_rmse"])),
                "true" if row["selected"] else "false",
            ]
        )
    csv_bytes = csv_buf.getvalue().encode("utf-8")
    csv_path = run_dir / "dev_summary.csv"
    csv_path.write_bytes(csv_bytes)
    csv_sha = _sha256_bytes(csv_bytes)

    truth_sha = _sha256_bytes(np.ascontiguousarray(truth, dtype="<f4").tobytes())
    selection_payload: Dict[str, Any] = {
        "primary": primary,
        "static_required": static_req,
        "models": list(models),
        "seeds": list(SEEDS),
        "epochs": list(EPOCHS),
        "steps": list(STEPS),
        "chosen": chosen,
        "static_gate": {
            m: {"long_r": chosen[m]["long_r"], "long_rmse": chosen[m]["long_rmse"]}
            for m in ABC_MODELS
        },
        "truth_sha256": truth_sha,
        "digests": {
            "dev": dev_digests,
            "dev_summary_csv": csv_sha,
            "code": selection_code_map,
            "code_digest": core_code_digest,
            "data": dev_data_digest,
        },
    }
    selection_payload["static_gate"]["triggered"] = static_req
    sel_sha = _write_json(run_dir / "selection.json", selection_payload)

    return {
        "selection": selection_payload,
        "selection_sha": sel_sha,
        "csv_sha": csv_sha,
        "dev_digests": dev_digests,
        "core_code_map": core_code_map,
        "core_code_digest": core_code_digest,
        "soda_arch": soda_arch,
        "models": models,
        "primary": primary,
        "static_required": static_req,
        "chosen": chosen,
    }


def _rewrite_selection(run_dir: Path, selection: Mapping[str, Any]) -> str:
    return _write_json(run_dir / "selection.json", selection)


if HAS_TORCH:

    class _TinyReplayNet(nn.Module):
        """Compact deterministic model using x, month, and wet for fast replay tests."""

        def __init__(self, model_name: str, months: int = 3) -> None:
            super().__init__()
            self.model_name = model_name
            self.months = months
            self.proj = nn.Linear(months * 2 + 2, 22)
            self.month_emb = nn.Embedding(12, 22)

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            x_clean = torch.where(wet[:, None, :, :, :], x, x.new_zeros(()))
            b = x_clean.shape[0]
            spatial_mean = x_clean.mean(dim=(-2, -1)).reshape(b, self.months * 2)
            wet_frac = wet.to(dtype=x_clean.dtype).mean(dim=(-2, -1))
            feat = torch.cat([spatial_mean, wet_frac], dim=1)
            return self.proj(feat) + self.month_emb(torch.remainder(month, 12))

    class _ProbeCoordNet(nn.Module):
        """Diagnostic network exposing exact probe-cell values, dry-cell mask, and month."""

        def __init__(self, model_name: str = "A", months: int = 3) -> None:
            super().__init__()
            self.model_name = model_name
            self.months = months
            self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            b = x.shape[0]
            out = torch.zeros((b, 22), dtype=torch.float32, device=x.device)
            out[:, 0:3] = x[:, :, 0, 10, 20] * self.scale
            out[:, 3:6] = x[:, :, 1, 10, 20] * self.scale
            out[:, 6:9] = x[:, :, 0, 0, 0]
            out[:, 9] = month.to(dtype=torch.float32)
            out[:, 10] = wet[:, 0, 10, 20].to(dtype=torch.float32)
            out[:, 11] = wet[:, 0, 0, 0].to(dtype=torch.float32)
            return out


def _write_netcdf_pair(
    data_dir: Path,
    sst_blocks: Any,
    t300_blocks: Any,
    pr_raw: Any,
) -> Any:
    data_dir.mkdir(parents=True, exist_ok=True)
    nc_in = netcdf_file(str(data_dir / "GODAS.input.36mon.1980_2015.nc"), "w")
    try:
        nc_in.createDimension("time", 36)
        nc_in.createDimension("lev", 36)
        nc_in.createDimension("lat", 24)
        nc_in.createDimension("lon", 72)
        nc_in.createVariable("lev", "f", ("lev",))[:] = np.arange(1.0, 37.0, 1.0, dtype=np.float32)
        nc_in.createVariable("lat", "f", ("lat",))[:] = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
        nc_in.createVariable("lon", "f", ("lon",))[:] = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
        nc_in.createVariable("sst", "f", ("time", "lev", "lat", "lon"))[:] = sst_blocks
        nc_in.createVariable("t300", "f", ("time", "lev", "lat", "lon"))[:] = t300_blocks
    finally:
        nc_in.close()

    nc_lb = netcdf_file(str(data_dir / "GODAS.label.12mn_3mv.1982_2017.nc"), "w")
    try:
        nc_lb.createDimension("time", 36)
        nc_lb.createDimension("lev", 12)
        nc_lb.createDimension("lat", 1)
        nc_lb.createDimension("lon", 1)
        nc_lb.createVariable("lev", "f", ("lev",))[:] = np.arange(1.0, 13.0, 1.0, dtype=np.float32)
        nc_lb.createVariable("pr", "f", ("time", "lev", "lat", "lon"))[:] = pr_raw[:, :, None, None]
    finally:
        nc_lb.close()

    return np.ascontiguousarray(np.broadcast_to(pr_raw[2:36, :, None], EVAL_SHAPE), dtype=np.float32)


def _write_synthetic_godas(data_dir: Path) -> Tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(777)
    n_months = 12 * 36 + 24  # 456

    wet = np.ones((2, 24, 72), dtype=bool)
    wet[0, :3, :10] = False
    wet[1, -3:, -10:] = False

    sst_tl = rng.normal(0.0, 0.8, size=(n_months, 24, 72)).astype(np.float32)
    t300_tl = rng.normal(0.0, 0.8, size=(n_months, 24, 72)).astype(np.float32)
    sst_tl[:12, wet[0]] = np.where(sst_tl[:12, wet[0]] == 0.0, 0.1, sst_tl[:12, wet[0]])
    t300_tl[:12, wet[1]] = np.where(t300_tl[:12, wet[1]] == 0.0, 0.1, t300_tl[:12, wet[1]])
    sst_tl[:, ~wet[0]] = 0.0
    t300_tl[:, ~wet[1]] = 0.0

    sst_blocks = np.empty((36, 36, 24, 72), dtype=np.float32)
    t300_blocks = np.empty((36, 36, 24, 72), dtype=np.float32)
    for r in range(36):
        sst_blocks[r] = sst_tl[12 * r : 12 * r + 36]
        t300_blocks[r] = t300_tl[12 * r : 12 * r + 36]

    pr_raw = rng.normal(0.0, 1.0, size=(36, 12)).astype(np.float32)
    truth_cube = _write_netcdf_pair(data_dir, sst_blocks, t300_blocks, pr_raw)
    return sst_blocks, t300_blocks, wet, truth_cube


def _write_synthetic_ham(ham_dir: Path) -> Any:
    rng = np.random.default_rng(888)
    ham_cube = np.empty(EVAL_SHAPE, dtype=np.float32)
    for lead in range(2, 24):
        for season in range(1, 13):
            out_dir = ham_dir / "CNN" / "output" / f"nino34_{lead}month_{season}"
            out_dir.mkdir(parents=True, exist_ok=True)
            vals = rng.normal(0.0, 0.9, size=(36,)).astype("<f4")
            (out_dir / "combination.gdat").write_bytes(vals.tobytes())
            ham_cube[:, season - 1, lead - 2] = vals[2:].astype(np.float32)
    return np.ascontiguousarray(ham_cube, dtype=np.float32)


def _write_ham_refs(ham_cube: Any, truth_cube: Any, ref_path: Path, cells_path: Path) -> None:
    corr = _pearson_r_cells(ham_cube, truth_cube)
    per_season = [[0.0] * 12] + [[float(corr[s, li]) for s in range(12)] for li in range(22)]
    _write_json(ref_path, {"per_season": per_season})

    rows = [
        ["1", "1", "JF", "2", "ham", "34", "0.95", "0.33", "0.27", "0.07", "0.91"],
        ["2", "1", "JFM", "3", "zero", "34", "", "0.98", "0.77", "0.04", "0.0"],
    ]
    for li in range(22):
        lead = li + 2
        for si in range(12):
            month = si + 1
            x = ham_cube[:, si, li].astype(np.float64)
            y = truth_cube[:, si, li].astype(np.float64)
            err = x - y
            rmse = math.sqrt(float(np.mean(err * err)))
            rows.append(
                [
                    str(lead),
                    str(month),
                    SEASON_LABELS[si],
                    "3",
                    "ham",
                    "34",
                    repr(float(corr[si, li])),
                    repr(rmse),
                    repr(float(np.mean(np.abs(err)))),
                    repr(float(np.mean(err))),
                    repr(float(np.std(x) / np.std(y))),
                ]
            )
    cells_path.parent.mkdir(parents=True, exist_ok=True)
    with cells_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["lead", "month", "season", "target_months", "method", "n", "r", "rmse", "mae", "bias", "sd_ratio"]
        )
        writer.writerows(rows)


def _make_full_final_run(
    base_dir: Path,
    *,
    trigger_s: bool = False,
    ham_ref_path: Optional[Path] = None,
    ham_cells_path: Optional[Path] = None,
    omit_from_freeze_code: Sequence[str] = (),
) -> Dict[str, Any]:
    pkg_dir = _create_fake_pkg_dir(base_dir / "repo")
    run_dir = base_dir / "run"
    data_dir = base_dir / "data"
    ham_dir = base_dir / "ham"

    dev_info = _make_dev_run(run_dir, pkg_dir=pkg_dir, trigger_s=trigger_s)
    sst_blocks, t300_blocks, wet, truth_cube = _write_synthetic_godas(data_dir)
    ham_cube = _write_synthetic_ham(ham_dir)

    if ham_ref_path is not None:
        c_path = ham_cells_path if ham_cells_path is not None else ham_ref_path.with_name("cells.csv")
        _write_ham_refs(ham_cube, truth_cube, ham_ref_path, c_path)

    active_models: Tuple[str, ...] = dev_info["models"]
    chosen = dev_info["chosen"]
    cfg = _default_config()

    refit_data_digest = _make_data_digest({"SODA": dev_info["soda_arch"]}, {"soda_refit": 98})

    ref_x_list: List[Any] = []
    ref_m_list: List[int] = []
    key_to_uid: Dict[int, int] = {}
    cell_uid = np.empty(EVAL_SHAPE, dtype=np.int64)
    for y in range(34):
        row = 2 + y
        for k in range(12):
            for li in range(22):
                lead = li + 2
                start = 23 - lead + k
                abs_start = 12 * row + start
                if abs_start not in key_to_uid:
                    key_to_uid[abs_start] = len(ref_x_list)
                    win = np.stack(
                        [sst_blocks[row, start : start + 3], t300_blocks[row, start : start + 3]],
                        axis=1,
                    ).astype(np.float32)
                    win = np.where(wet[None], win, np.float32(0.0))
                    ref_x_list.append(win)
                    ref_m_list.append((start + 2) % 12)
                cell_uid[y, k, li] = key_to_uid[abs_start]
    ref_x = torch.from_numpy(np.ascontiguousarray(np.stack(ref_x_list, axis=0), dtype=np.float32))
    ref_m = torch.from_numpy(np.ascontiguousarray(np.asarray(ref_m_list, dtype=np.int64)))
    ref_w = torch.from_numpy(
        np.ascontiguousarray(np.broadcast_to(wet[None], (ref_x.shape[0], 2, 24, 72)), dtype=bool)
    )
    lead_grid = np.broadcast_to(np.arange(22, dtype=np.int64)[None, None, :], EVAL_SHAPE)

    freeze_refit: Dict[str, Dict[str, Dict[str, Any]]] = {}
    pred_arrays: Dict[str, Any] = {"truth": truth_cube, "Ham": ham_cube}

    for model_name in active_models:
        freeze_refit[model_name] = {}
        seed_cubes = []
        ep = int(chosen[model_name]["epoch"])
        st = int(chosen[model_name]["step"])
        p_total, p_train = MODEL_PARAMS[model_name]
        for seed in SEEDS:
            seed_dir = run_dir / "refit" / model_name / str(seed)
            seed_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(1000 + seed + 100 * active_models.index(model_name))
            net = _TinyReplayNet(model_name, months=3)
            net.eval()
            model_path = seed_dir / "model.pt"
            torch.save(net.state_dict(), str(model_path))
            model_sha = _sha256_file(model_path)

            with torch.inference_mode():
                out = net(ref_x, ref_m, ref_w).numpy().astype(np.float32)
            seed_cubes.append(np.ascontiguousarray(out[cell_uid, lead_grid], dtype=np.float32))

            pre_sha = dev_info["dev_digests"][f"dev/{model_name}/{seed}/pre{ep:02d}.pt"]
            dev_done_sha = dev_info["dev_digests"][f"dev/{model_name}/{seed}/done.json"]
            dev_npz_sha = dev_info["dev_digests"][f"dev/{model_name}/{seed}/dev.npz"]

            done_payload = {
                "stage": "refit",
                "model": model_name,
                "seed": int(seed),
                "epoch": ep,
                "step": st,
                "sha256": model_sha,
                "pre_sha256": pre_sha,
                "selection_sha256": dev_info["selection_sha"],
                "dev_done_sha256": dev_done_sha,
                "dev_npz_sha256": dev_npz_sha,
                "config": dict(cfg),
                "threads": 4,
                "params_total": p_total,
                "params_trainable": p_train,
                "elapsed_sec": 3.5,
                "code_sha256": dict(dev_info["core_code_map"]),
                "code_digest": dev_info["core_code_digest"],
                "data_digest": refit_data_digest,
            }
            done_sha = _write_json(seed_dir / "done.json", done_payload)
            freeze_refit[model_name][str(seed)] = {
                "epoch": ep,
                "step": st,
                "model_path": f"refit/{model_name}/{seed}/model.pt",
                "model_sha256": model_sha,
                "done_path": f"refit/{model_name}/{seed}/done.json",
                "done_sha256": done_sha,
                "selection_sha256": dev_info["selection_sha"],
                "dev_done_sha256": dev_done_sha,
                "dev_npz_sha256": dev_npz_sha,
                "pre_sha256": pre_sha,
            }
        pred_arrays[model_name] = np.ascontiguousarray(np.stack(seed_cubes, axis=0), dtype=np.float32)

    omit_set = set(omit_from_freeze_code)
    pkg_code_map = {
        f"ocean/{p.name}": _sha256_file(p)
        for p in sorted(pkg_dir.iterdir(), key=lambda x: x.name)
        if p.is_file() and p.suffix == ".py" and f"ocean/{p.name}" not in omit_set
    }
    freeze_payload = {
        "version": 1,
        "primary": dev_info["primary"],
        "static_required": dev_info["static_required"],
        "models": list(active_models),
        "seeds": list(SEEDS),
        "chosen": {
            m: {
                "epoch": int(chosen[m]["epoch"]),
                "step": int(chosen[m]["step"]),
                "rmse": float(chosen[m]["rmse"]),
            }
            for m in active_models
        },
        "selection": {"path": "selection.json", "sha256": dev_info["selection_sha"]},
        "dev_summary": {"path": "dev_summary.csv", "sha256": dev_info["csv_sha"]},
        "refit": freeze_refit,
        "code": pkg_code_map,
    }
    freeze_sha = _write_json(run_dir / "freeze.json", freeze_payload)

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pred_path = eval_dir / "predictions.npz"
    np.savez(str(pred_path), **pred_arrays)
    pred_sha = _sha256_file(pred_path)

    metrics = {"Ham": _eval_metrics(pred_arrays["Ham"], truth_cube)}
    for m in active_models:
        metrics[m] = _eval_metrics(np.mean(pred_arrays[m].astype(np.float64), axis=0), truth_cube)

    summary_payload = {
        "predictions_path": "eval/predictions.npz",
        "predictions_sha256": pred_sha,
        "freeze_path": "freeze.json",
        "freeze_sha256": freeze_sha,
        "primary": dev_info["primary"],
        "static_required": dev_info["static_required"],
        "models": list(active_models),
        "seeds": list(SEEDS),
        "shapes": {k: list(v.shape) for k, v in pred_arrays.items()},
        "ham_check": {
            "tolerance": 2e-6,
            "max_abs_diff": 0.0,
            "cells_checked": 264,
            "rmse_tolerance": 2e-6,
            "rmse_max_abs_diff": 0.0,
            "rmse_cells_checked": 264,
            "passed": True,
        },
        "metrics": metrics,
    }
    _write_json(eval_dir / "summary.json", summary_payload)

    return {
        "pkg_dir": pkg_dir,
        "run_dir": run_dir,
        "data_dir": data_dir,
        "ham_dir": ham_dir,
        "dev_info": dev_info,
        "freeze": freeze_payload,
        "pred_arrays": pred_arrays,
        "summary": summary_payload,
        "unique_windows": int(ref_x.shape[0]),
    }


def _recompute_selection_and_freeze_for_dev_edit(
    run_dir: Path,
    dev_done_rel: str,
    mutate_done: Any,
    *,
    update_selection_data: bool = False,
) -> Tuple[str, str]:
    done_path = run_dir.joinpath(*dev_done_rel.split("/"))
    done_obj = json.loads(done_path.read_text(encoding="utf-8"))
    mutate_done(done_obj)
    new_dev_done_sha = _write_json(done_path, done_obj)

    sel_path = run_dir / "selection.json"
    sel_obj = json.loads(sel_path.read_text(encoding="utf-8"))
    sel_obj["digests"]["dev"][dev_done_rel] = new_dev_done_sha
    if update_selection_data:
        sel_obj["digests"]["data"] = done_obj["data_digest"]
    new_sel_sha = _write_json(sel_path, sel_obj)

    parts = dev_done_rel.split("/")
    model, seed = parts[1], parts[2]
    freeze_path = run_dir / "freeze.json"
    freeze_obj = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_obj["selection"]["sha256"] = new_sel_sha

    for m_name, seeds_map in freeze_obj["refit"].items():
        for s_key, rec in seeds_map.items():
            rd_path = run_dir / "refit" / m_name / s_key / "done.json"
            rd_obj = json.loads(rd_path.read_text(encoding="utf-8"))
            rd_obj["selection_sha256"] = new_sel_sha
            rec["selection_sha256"] = new_sel_sha
            if m_name == model and s_key == seed:
                rd_obj["dev_done_sha256"] = new_dev_done_sha
                rec["dev_done_sha256"] = new_dev_done_sha
            rec["done_sha256"] = _write_json(rd_path, rd_obj)
    new_freeze_sha = _write_json(freeze_path, freeze_obj)

    sum_path = run_dir / "eval" / "summary.json"
    sum_obj = json.loads(sum_path.read_text(encoding="utf-8"))
    sum_obj["freeze_sha256"] = new_freeze_sha
    _write_json(sum_path, sum_obj)
    return new_sel_sha, new_freeze_sha


def _run_cli(args: Sequence[str]) -> Tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = replay.main(list(args))
    return rc, out.getvalue(), err.getvalue()


def _try_symlink(target: Path, link_path: Path, test_case: unittest.TestCase) -> None:
    try:
        os.symlink(str(target), str(link_path), target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        test_case.skipTest(f"Symlink creation unavailable in this environment: {exc}")


class TestOceanReplayImports(unittest.TestCase):
    def test_module_imports_and_constants(self) -> None:
        self.assertEqual(replay.BASE_MODELS, ("A", "B", "C", "Hu"))
        self.assertIn("ocean/evaluate.py", replay.REQUIRED_FREEZE_CODE_FILES)
        self.assertIn("ocean/select.py", replay.SELECTION_CODE_RELPATHS)
        self.assertTrue(issubclass(replay.ReplayError, ValueError))


@unittest.skipUnless(HAS_NUMPY, "NumPy is required")
class TestOceanReplaySelection(unittest.TestCase):
    def test_selection_cli_pass_and_report_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _make_dev_run(run_dir, trigger_s=False)
            rc, stdout, stderr = _run_cli(["--root", str(run_dir), "--stage", "selection"])
            self.assertEqual(rc, 0, stderr)
            self.assertIn("stage=selection", stdout)
            self.assertIn("status=passed", stdout)
            report_path = run_dir / "review" / "selection.json"
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertFalse(report["godas_accessed"])
            self.assertEqual(report["months"], 3)
            self.assertTrue(report["checks"]["selection_code_digest_verified"])
            self.assertTrue(report["checks"]["selection_data_digest_verified"])
            self.assertNotIn("pred", report)

    def test_selection_forbids_godas_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _make_dev_run(run_dir)
            for flag in ("--data", "--ham", "--ham-ref", "--ham-cells-ref"):
                rc, _, stderr = _run_cli(
                    ["--root", str(run_dir), "--stage", "selection", flag, str(tmp)]
                )
                self.assertNotEqual(rc, 0)
                self.assertIn("forbidden", stderr.lower())
            self.assertFalse((run_dir / "review" / "selection.json").exists())

    def test_selection_tiebreak_epoch_step_abc_and_bc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            run_model_tie = base / "model_tie"
            _make_dev_run(run_model_tie, exact_tie_model="A", exact_tie_abc=False)
            rep_model_tie = replay.verify_selection(run_model_tie)
            self.assertEqual(rep_model_tie["chosen"]["A"]["epoch"], 4)
            self.assertEqual(rep_model_tie["chosen"]["A"]["step"], 24)

            run_dir = base / "abc_tie"
            _make_dev_run(run_dir, exact_tie_model="A", exact_tie_abc=True)
            report = replay.verify_selection(run_dir)
            self.assertEqual(report["primary"], "A")
            self.assertEqual(report["chosen"]["A"]["epoch"], 4)
            self.assertEqual(report["chosen"]["A"]["step"], 24)

            sel_path = run_dir / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["primary"] = "B"
            _rewrite_selection(run_dir, sel)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run_dir)

            run_bc = base / "bc_tie"
            _make_dev_run(run_bc, exact_tie_bc=True)
            rep_bc = replay.verify_selection(run_bc)
            self.assertEqual(rep_bc["primary"], "B")
            self.assertFalse(rep_bc["static_required"])

    def test_selection_static_gate_exact_ties_and_stale_need_static(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Bit-for-bit identical A and B copy must NOT trigger S.
            run_copy = base / "copy_tie"
            _make_dev_run(run_copy, boundary_exact_ab_copy=True)
            rep_copy = replay.verify_selection(run_copy)
            self.assertFalse(rep_copy["static_required"])
            self.assertFalse(rep_copy["static_gate"]["triggered"])
            self.assertEqual(
                rep_copy["static_gate"]["B"]["long_r"],
                rep_copy["static_gate"]["A"]["long_r"],
            )

            # 2. Exact power-of-2 scaling -> bit-for-bit equal long_r, strictly better long_rmse -> must NOT trigger S.
            run_boundary = base / "boundary"
            _make_dev_run(run_boundary, boundary_b_equal_r_better_rmse=True)
            rep = replay.verify_selection(run_boundary)
            self.assertFalse(rep["static_required"])
            self.assertFalse(rep["static_gate"]["triggered"])
            self.assertEqual(rep["static_gate"]["B"]["long_r"], rep["static_gate"]["A"]["long_r"])
            self.assertLess(
                rep["static_gate"]["B"]["long_rmse"], rep["static_gate"]["A"]["long_rmse"]
            )
            self.assertNotIn("S", rep["models"])

            _write_json(run_boundary / "need_static.json", {"static_required": True})
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run_boundary)

    def test_selection_unselected_constant_prediction_r_blank_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "const_unsel"
            _make_dev_run(run_dir, unselected_constant_cell=True)
            report = replay.verify_selection(run_dir)
            self.assertTrue(report["passed"])
            csv_rows = list(
                csv.DictReader(io.StringIO((run_dir / "dev_summary.csv").read_text(encoding="utf-8")))
            )
            row_short = [
                r for r in csv_rows if r["model"] == "A" and r["epoch"] == "4" and r["step"] == "0"
            ][0]
            self.assertEqual(row_short["ensemble_r"], "")
            self.assertTrue(math.isfinite(float(row_short["long_r"])))
            row_long = [
                r for r in csv_rows if r["model"] == "A" and r["epoch"] == "12" and r["step"] == "240"
            ][0]
            self.assertEqual(row_long["ensemble_r"], "")
            self.assertEqual(row_long["long_r"], "")

            # Tampering an empty r cell to "0.0" (with CSV digest updated) must be rejected.
            csv_path = run_dir / "dev_summary.csv"
            orig_csv = csv_path.read_text(encoding="utf-8")
            bad_csv = orig_csv.replace(
                "A,4,0," + row_short["mean_seed_rmse"] + ",,",
                "A,4,0," + row_short["mean_seed_rmse"] + ",0.0,",
                1,
            )
            self.assertNotEqual(bad_csv, orig_csv)
            csv_path.write_text(bad_csv, encoding="utf-8")
            sel = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
            sel["digests"]["dev_summary_csv"] = _sha256_file(csv_path)
            _rewrite_selection(run_dir, sel)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run_dir)

    def test_selection_static_control_triggered_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _make_dev_run(run_dir, trigger_s=True)
            report = replay.verify_selection(run_dir)
            self.assertTrue(report["static_required"])
            self.assertIn("S", report["models"])
            self.assertTrue(report["static_gate"]["triggered"])

    def test_selection_empty_dir_rejected_and_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "empty"
            run_dir.mkdir()
            rc, _, stderr = _run_cli(["--root", str(run_dir), "--stage", "selection"])
            self.assertNotEqual(rc, 0)
            self.assertFalse((run_dir / "review" / "selection.json").exists())
            failed_path = run_dir / "review" / "selection.failed.json"
            self.assertTrue(failed_path.is_file())
            failed_text = failed_path.read_text(encoding="utf-8")
            self.assertNotIn(str(run_dir), failed_text)
            self.assertNotIn(str(tmp), failed_text)
            self.assertNotIn(str(tmp), stderr)

    def test_selection_rejects_tampered_digests_schema_months_seed_and_truth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Extra key in selection.json
            run1 = base / "r1"
            _make_dev_run(run1)
            sel1 = json.loads((run1 / "selection.json").read_text(encoding="utf-8"))
            sel1["unexpected_extra"] = 1
            _rewrite_selection(run1, sel1)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run1)

            # 2. Tampered pre checkpoint bytes
            run2 = base / "r2"
            _make_dev_run(run2)
            (run2 / "dev" / "A" / "42" / "pre04.pt").write_bytes(b"tampered")
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run2)

            # 3. Tampered config.months != 3 (even with updated digests)
            run3 = base / "r3"
            info3 = _make_dev_run(run3)
            done_path = run3 / "dev" / "A" / "42" / "done.json"
            done3 = json.loads(done_path.read_text(encoding="utf-8"))
            done3["config"]["months"] = 6
            done3_sha = _write_json(done_path, done3)
            sel3 = info3["selection"]
            sel3["digests"]["dev"]["dev/A/42/done.json"] = done3_sha
            _rewrite_selection(run3, sel3)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run3)

            # 4. Tampered seed list
            run4 = base / "r4"
            _make_dev_run(run4)
            sel4 = json.loads((run4 / "selection.json").read_text(encoding="utf-8"))
            sel4["seeds"] = [42, 43, 44, 45, 47]
            _rewrite_selection(run4, sel4)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run4)

            # 5. Misaligned truth across seeds (even with matching SHA digests)
            run5 = base / "r5"
            info5 = _make_dev_run(run5)
            npz_path = run5 / "dev" / "B" / "43" / "dev.npz"
            with np.load(str(npz_path), allow_pickle=False) as z:
                p5 = z["pred"].copy()
                t5 = z["truth"].copy()
            t5[0, 0, 0] += np.float32(0.25)
            np.savez(str(npz_path), pred=p5, truth=t5)
            new_npz_sha = _sha256_file(npz_path)
            done5_path = run5 / "dev" / "B" / "43" / "done.json"
            done5 = json.loads(done5_path.read_text(encoding="utf-8"))
            done5["sha256"] = new_npz_sha
            new_done_sha = _write_json(done5_path, done5)
            sel5 = info5["selection"]
            sel5["digests"]["dev"]["dev/B/43/dev.npz"] = new_npz_sha
            sel5["digests"]["dev"]["dev/B/43/done.json"] = new_done_sha
            _rewrite_selection(run5, sel5)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run5)

            # 6. Tampered chosen epoch with boolean type
            run6 = base / "r6"
            _make_dev_run(run6)
            sel6 = json.loads((run6 / "selection.json").read_text(encoding="utf-8"))
            sel6["chosen"]["A"]["epoch"] = True
            _rewrite_selection(run6, sel6)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run6)

            # 7. Tampered selection.digests.code_digest
            run7 = base / "r7"
            _make_dev_run(run7)
            sel7 = json.loads((run7 / "selection.json").read_text(encoding="utf-8"))
            sel7["digests"]["code_digest"] = "0" * 64
            _rewrite_selection(run7, sel7)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run7)

            # 8. Missing core file from selection.digests.code
            run8 = base / "r8"
            _make_dev_run(run8)
            sel8 = json.loads((run8 / "selection.json").read_text(encoding="utf-8"))
            del sel8["digests"]["code"]["ocean/train.py"]
            _rewrite_selection(run8, sel8)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run8)

            # 9. Forged archive sha256 inside selection.digests.data
            run9 = base / "r9"
            _make_dev_run(run9)
            sel9 = json.loads((run9 / "selection.json").read_text(encoding="utf-8"))
            sel9["digests"]["data"]["archives"]["SODA"]["sha256"] = "a" * 64
            _rewrite_selection(run9, sel9)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run9)

            # 10. Forbidden GODAS archive in dev data_digest
            run10 = base / "r10"
            info10 = _make_dev_run(run10)
            d10_path = run10 / "dev" / "A" / "42" / "done.json"
            d10 = json.loads(d10_path.read_text(encoding="utf-8"))
            d10["data_digest"]["archives"]["GODAS"] = _make_archive_digest("GODAS", 36, 1)
            d10_sha = _write_json(d10_path, d10)
            sel10 = info10["selection"]
            sel10["digests"]["dev"]["dev/A/42/done.json"] = d10_sha
            _rewrite_selection(run10, sel10)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run10)

            # 11. Missing required config.grad_clip and missing dev_rmse
            run11 = base / "r11"
            info11 = _make_dev_run(run11)
            d11_path = run11 / "dev" / "A" / "42" / "done.json"
            d11 = json.loads(d11_path.read_text(encoding="utf-8"))
            del d11["config"]["grad_clip"]
            sel11 = info11["selection"]
            sel11["digests"]["dev"]["dev/A/42/done.json"] = _write_json(d11_path, d11)
            _rewrite_selection(run11, sel11)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run11)

            run12 = base / "r12"
            info12 = _make_dev_run(run12)
            d12_path = run12 / "dev" / "A" / "42" / "done.json"
            d12 = json.loads(d12_path.read_text(encoding="utf-8"))
            del d12["dev_rmse"]
            sel12 = info12["selection"]
            sel12["digests"]["dev"]["dev/A/42/done.json"] = _write_json(d12_path, d12)
            _rewrite_selection(run12, sel12)
            with self.assertRaises(replay.ReplayError):
                replay.verify_selection(run12)

    def test_selection_failure_preserves_previous_pass_and_sanitizes_out_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _make_dev_run(run_dir)
            rc1, _, stderr1 = _run_cli(["--root", str(run_dir), "--stage", "selection"])
            self.assertEqual(rc1, 0, stderr1)
            report_path = run_dir / "review" / "selection.json"
            original_bytes = report_path.read_bytes()

            sel = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
            sel["primary"] = "Hu"
            _rewrite_selection(run_dir, sel)

            rc2, _, stderr2 = _run_cli(["--root", str(run_dir), "--stage", "selection"])
            self.assertNotEqual(rc2, 0)
            self.assertEqual(report_path.read_bytes(), original_bytes)
            failed_path = run_dir / "review" / "selection.failed.json"
            self.assertTrue(failed_path.is_file())
            failed = json.loads(failed_path.read_text(encoding="utf-8"))
            self.assertTrue(failed["preserved_previous_pass"])
            self.assertFalse(failed["passed"])
            self.assertNotIn(str(run_dir), json.dumps(failed))
            self.assertNotIn(str(run_dir), stderr2)

            bad_out = Path(tmp) / "custom_out_dir"
            bad_out.mkdir()
            rc3, _, stderr3 = _run_cli(
                ["--root", str(run_dir), "--stage", "selection", "--out", str(bad_out)]
            )
            self.assertNotEqual(rc3, 0)
            self.assertNotIn(str(bad_out), stderr3)

    def test_selection_rejects_symlinked_review_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir = base / "run"
            outside_dir = base / "outside"
            outside_dir.mkdir()
            _make_dev_run(run_dir)
            _try_symlink(outside_dir, run_dir / "review", self)

            rc, _, stderr = _run_cli(["--root", str(run_dir), "--stage", "selection"])
            self.assertNotEqual(rc, 0)
            self.assertIn("symlink", stderr.lower())
            self.assertEqual(list(outside_dir.iterdir()), [])


@unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and HAS_TORCH, "NumPy, SciPy, and PyTorch required")
class TestOceanReplayFinal(unittest.TestCase):
    def _counting_builder(self, counts: Dict[str, int]):
        def _build(name: str, months: int = 3) -> nn.Module:
            net = _TinyReplayNet(name, months=months)
            orig_forward = net.forward

            def _wrapped(x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
                counts["rows"] += int(x.shape[0])
                counts["calls"] += 1
                return orig_forward(x, month, wet)

            net.forward = _wrapped  # type: ignore[assignment]
            return net

        return _build

    def test_final_pass_with_dedup_and_ham_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ham_ref = base / "Ham_scores.json"
            ham_cells = base / "cells.csv"
            fx = _make_full_final_run(
                base, trigger_s=False, ham_ref_path=ham_ref, ham_cells_path=ham_cells
            )
            counts = {"rows": 0, "calls": 0}
            with mock.patch("ocean.models.build", side_effect=self._counting_builder(counts)):
                report = replay.verify_final(
                    fx["run_dir"],
                    fx["data_dir"],
                    fx["ham_dir"],
                    threads=1,
                    batch_size=64,
                    ham_ref=ham_ref,
                    ham_cells_ref=ham_cells,
                    package_dir=fx["pkg_dir"],
                )
            self.assertTrue(report["passed"])
            self.assertTrue(report["godas_accessed"])
            self.assertEqual(report["unfrozen_package_files"], [])
            self.assertTrue(report["checks"]["freeze_code_exact_match"])
            self.assertEqual(report["replay"]["unique_windows"], 429)
            self.assertEqual(report["replay"]["model_seed_states_replayed"], 20)
            self.assertEqual(report["replay"]["total_cells_verified"], 20 * 34 * 12 * 22)
            self.assertEqual(counts["rows"], 20 * 429)
            self.assertLessEqual(report["replay"]["max_abs_err"], 1e-4)
            self.assertLessEqual(report["labels"]["godas_truth_max_abs_err"], 1e-6)
            self.assertLessEqual(report["labels"]["ham_gdat_max_abs_err"], 1e-6)
            self.assertTrue(report["checks"]["ham_scores_ref_checked"])
            self.assertTrue(report["checks"]["ham_cells_ref_checked"])
            self.assertTrue(report["checks"]["summary_metrics_verified"])

    def test_godas_window_month_and_wet_mapping_independent_probes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data_dir = base / "data"
            n_months = 12 * 36 + 24  # 456

            t_axis = (0.1 * (np.arange(n_months, dtype=np.float32) + 1.0))[:, None, None]
            sst_tl = np.broadcast_to(t_axis, (n_months, 24, 72)).copy()
            t300_tl = np.broadcast_to(-t_axis, (n_months, 24, 72)).copy()
            sst_tl[:12, 0, 0] = 0.0
            sst_tl[12:, 0, 0] = np.float32(9.9)
            t300_tl[:12, 23, 71] = 0.0
            t300_tl[12:, 23, 71] = np.float32(-8.8)

            sst_blocks = np.empty((36, 36, 24, 72), dtype=np.float32)
            t300_blocks = np.empty((36, 36, 24, 72), dtype=np.float32)
            for r in range(36):
                sst_blocks[r] = sst_tl[12 * r : 12 * r + 36]
                t300_blocks[r] = t300_tl[12 * r : 12 * r + 36]

            pr_raw = np.linspace(-1.0, 1.0, 36 * 12, dtype=np.float32).reshape(36, 12)
            _write_netcdf_pair(data_dir, sst_blocks, t300_blocks, pr_raw)

            sst_raw, t300_raw, wet, _ = replay._read_godas_raw(data_dir)
            self.assertFalse(bool(wet[0, 0, 0]))
            self.assertTrue(bool(wet[0, 10, 20]))
            self.assertFalse(bool(wet[1, 23, 71]))

            x_u, m_u, cell_uid = replay._build_deduplicated_windows(sst_raw, t300_raw, wet)
            self.assertEqual(x_u.shape, (429, 3, 2, 24, 72))

            probes = [
                (0, 0, 23, [24, 25, 26], 2),
                (0, 0, 2, [45, 46, 47], 11),
                (33, 11, 2, [452, 453, 454], 10),
                (5, 7, 16, [98, 99, 100], 4),
            ]
            for y, k, lead, exp_t, exp_m in probes:
                uid = int(cell_uid[y, k, lead - 2])
                exp_sst = np.array([0.1 * (t + 1) for t in exp_t], dtype=np.float32)
                exp_t300 = -exp_sst
                np.testing.assert_allclose(x_u[uid, :, 0, 10, 20], exp_sst, rtol=0.0, atol=1e-4)
                np.testing.assert_allclose(x_u[uid, :, 1, 10, 20], exp_t300, rtol=0.0, atol=1e-4)
                self.assertEqual(int(m_u[uid]), exp_m)
                np.testing.assert_array_equal(x_u[uid, :, 0, 0, 0], np.zeros(3, dtype=np.float32))
                np.testing.assert_array_equal(x_u[uid, :, 1, 23, 71], np.zeros(3, dtype=np.float32))

            self.assertEqual(int(cell_uid[1, 0, 21]), int(cell_uid[0, 0, 9]))

            run_dir = base / "probe_run"
            probe_net = _ProbeCoordNet("A", months=3)
            lead_grid = np.broadcast_to(np.arange(22, dtype=np.int64)[None, None, :], EVAL_SHAPE)
            with torch.inference_mode():
                ref_out = probe_net(
                    torch.from_numpy(x_u),
                    torch.from_numpy(m_u),
                    torch.from_numpy(np.broadcast_to(wet[None], (x_u.shape[0], 2, 24, 72)).copy()),
                ).numpy()
            expected_cube = ref_out[cell_uid, lead_grid].astype(np.float32)
            self.assertEqual(float(ref_out[cell_uid[0, 0, 21], 9]), 2.0)
            self.assertAlmostEqual(float(ref_out[cell_uid[0, 0, 21], 0]), 2.5, places=4)
            self.assertAlmostEqual(float(ref_out[cell_uid[0, 0, 21], 3]), -2.5, places=4)
            self.assertEqual(float(ref_out[cell_uid[0, 0, 21], 6]), 0.0)
            self.assertEqual(float(ref_out[cell_uid[0, 0, 21], 11]), 0.0)

            freeze_stub: Dict[str, Any] = {"models": ["A"], "refit": {"A": {}}}
            for seed in SEEDS:
                w_dir = run_dir / "refit" / "A" / str(seed)
                w_dir.mkdir(parents=True, exist_ok=True)
                torch.save(probe_net.state_dict(), str(w_dir / "model.pt"))
                freeze_stub["refit"]["A"][str(seed)] = {"model_path": f"refit/A/{seed}/model.pt"}
            saved_arrays = {"A": np.stack([expected_cube] * len(SEEDS), axis=0).astype(np.float64)}
            with mock.patch("ocean.models.build", side_effect=lambda n, months=3: _ProbeCoordNet(n, months)):
                stats = replay._replay_models(
                    run_dir, freeze_stub, saved_arrays, x_u, m_u, wet, cell_uid, threads=1, batch_size=64
                )
            self.assertEqual(stats["unique_windows"], 429)
            self.assertLessEqual(stats["max_abs_err"], 1e-6)

    def test_replay_models_real_ocean_models_smoke(self) -> None:
        from ocean.models import build as real_build

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "real_smoke"
            rng = np.random.default_rng(2026)
            n_unique = 4
            wet = np.ones((2, 24, 72), dtype=bool)
            wet[0, :2, :4] = False
            wet[1, -2:, -4:] = False
            x_u = rng.normal(0.0, 0.5, size=(n_unique, 3, 2, 24, 72)).astype(np.float32)
            x_u = np.where(wet[None, None, :, :, :], x_u, np.float32(0.0))
            m_u = np.array([0, 3, 6, 11], dtype=np.int64)
            cell_uid = np.arange(34 * 12 * 22, dtype=np.int64).reshape(EVAL_SHAPE) % n_unique
            lead_grid = np.broadcast_to(np.arange(22, dtype=np.int64)[None, None, :], EVAL_SHAPE)

            test_models = ("A", "B", "C", "Hu", "S")
            smoke_seeds = (42,)
            freeze_stub: Dict[str, Any] = {"models": list(test_models), "refit": {}}
            arrays: Dict[str, Any] = {}

            x_t = torch.from_numpy(x_u)
            m_t = torch.from_numpy(m_u)
            w_t = torch.from_numpy(np.broadcast_to(wet[None], (n_unique, 2, 24, 72)).copy())

            for model_name in test_models:
                torch.manual_seed(42)
                net = real_build(model_name, months=3)
                net.eval()
                state = net.state_dict()
                with torch.inference_mode():
                    ref_out = net(x_t, m_t, w_t).numpy().astype(np.float32)
                ref_cube = ref_out[cell_uid, lead_grid].astype(np.float64)
                arrays[model_name] = np.stack([ref_cube], axis=0)
                freeze_stub["refit"][model_name] = {}
                for seed in smoke_seeds:
                    w_dir = run_dir / "refit" / model_name / str(seed)
                    w_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(state, str(w_dir / "model.pt"))
                    freeze_stub["refit"][model_name][str(seed)] = {
                        "model_path": f"refit/{model_name}/{seed}/model.pt"
                    }

            with mock.patch.object(replay, "SEEDS", smoke_seeds):
                stats = replay._replay_models(
                    run_dir, freeze_stub, arrays, x_u, m_u, wet, cell_uid, threads=1, batch_size=2
                )
            self.assertEqual(stats["model_seed_states_replayed"], 5)
            self.assertEqual(stats["unique_windows"], n_unique)
            self.assertLessEqual(stats["max_abs_err"], 1e-4)

    def test_final_pass_with_static_control_s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fx = _make_full_final_run(base, trigger_s=True)
            with mock.patch("ocean.models.build", side_effect=lambda n, months=3: _TinyReplayNet(n, months)):
                report = replay.verify_final(
                    fx["run_dir"], fx["data_dir"], fx["ham_dir"], threads=1, package_dir=fx["pkg_dir"]
                )
            self.assertTrue(report["passed"])
            self.assertTrue(report["static_required"])
            self.assertEqual(report["replay"]["model_seed_states_replayed"], 25)
            self.assertIn("S", report["models"])

    def test_final_freeze_code_compatibility_and_core_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            builder = lambda n, months=3: _TinyReplayNet(n, months)

            sub1 = base / "unfrozen_ok"
            fx1 = _make_full_final_run(sub1, omit_from_freeze_code=("ocean/replay.py",))
            (fx1["pkg_dir"] / "stats.py").write_text("# post-freeze consumer\n", encoding="utf-8")
            with mock.patch("ocean.models.build", side_effect=builder):
                rep1 = replay.verify_final(
                    fx1["run_dir"], fx1["data_dir"], fx1["ham_dir"], package_dir=fx1["pkg_dir"]
                )
            self.assertTrue(rep1["passed"])
            self.assertEqual(rep1["unfrozen_package_files"], ["ocean/replay.py", "ocean/stats.py"])
            self.assertFalse(rep1["checks"]["freeze_code_exact_match"])

            sub2 = base / "missing_core"
            fx2 = _make_full_final_run(sub2, omit_from_freeze_code=("ocean/evaluate.py",))
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError):
                    replay.verify_final(
                        fx2["run_dir"], fx2["data_dir"], fx2["ham_dir"], package_dir=fx2["pkg_dir"]
                    )

            sub3 = base / "modified_frozen_replay"
            fx3 = _make_full_final_run(sub3)
            (fx3["pkg_dir"] / "replay.py").write_text("# tampered\n", encoding="utf-8")
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError):
                    replay.verify_final(
                        fx3["run_dir"], fx3["data_dir"], fx3["ham_dir"], package_dir=fx3["pkg_dir"]
                    )

    def test_final_rejects_tampered_freeze_refit_provenance_and_ham_rmse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ham_ref = base / "Ham_scores.json"
            ham_cells = base / "cells.csv"
            fx = _make_full_final_run(base, ham_ref_path=ham_ref, ham_cells_path=ham_cells)
            builder = lambda n, months=3: _TinyReplayNet(n, months)

            freeze_path = fx["run_dir"] / "freeze.json"
            sum_path = fx["run_dir"] / "eval" / "summary.json"
            orig_freeze = freeze_path.read_bytes()
            orig_sum = sum_path.read_bytes()

            # 1. Tamper each of the 4 new freeze.refit.*_sha256 fields independently.
            for field in ("selection_sha256", "dev_done_sha256", "dev_npz_sha256", "pre_sha256"):
                fz = json.loads(orig_freeze.decode("utf-8"))
                fz["refit"]["A"]["42"][field] = "f" * 64
                new_fz_sha = _write_json(freeze_path, fz)
                sm = json.loads(orig_sum.decode("utf-8"))
                sm["freeze_sha256"] = new_fz_sha
                _write_json(sum_path, sm)
                with mock.patch("ocean.models.build", side_effect=builder):
                    with self.assertRaises(replay.ReplayError) as ctx:
                        replay.verify_final(
                            fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                        )
                self.assertIn(field, str(ctx.exception))

            freeze_path.write_bytes(orig_freeze)

            # 2. Tamper each of the 3 new ham_check.rmse_* fields + cross-check mismatch.
            for bad_mut in (
                lambda h: h.pop("rmse_tolerance"),
                lambda h: h.__setitem__("rmse_cells_checked", 263),
                lambda h: h.__setitem__("rmse_tolerance", 0.5),
                lambda h: h.__setitem__("rmse_max_abs_diff", 1e-6),
            ):
                sm = json.loads(orig_sum.decode("utf-8"))
                bad_mut(sm["ham_check"])
                _write_json(sum_path, sm)
                with mock.patch("ocean.models.build", side_effect=builder):
                    with self.assertRaises(replay.ReplayError):
                        replay.verify_final(
                            fx["run_dir"],
                            fx["data_dir"],
                            fx["ham_dir"],
                            ham_ref=ham_ref,
                            ham_cells_ref=ham_cells,
                            package_dir=fx["pkg_dir"],
                        )

            sum_path.write_bytes(orig_sum)

            # 3. Tamper refit/A/42/done.json epoch with freeze done_sha256 synced.
            done_path = fx["run_dir"] / "refit" / "A" / "42" / "done.json"
            orig_done = done_path.read_bytes()
            done_obj = json.loads(orig_done.decode("utf-8"))
            done_obj["epoch"] = 8 if done_obj["epoch"] != 8 else 12
            new_done_sha = _write_json(done_path, done_obj)
            fz_obj = json.loads(orig_freeze.decode("utf-8"))
            fz_obj["refit"]["A"]["42"]["done_sha256"] = new_done_sha
            new_fz_sha = _write_json(freeze_path, fz_obj)
            sm_obj = json.loads(orig_sum.decode("utf-8"))
            sm_obj["freeze_sha256"] = new_fz_sha
            _write_json(sum_path, sm_obj)
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError) as ctx_ep:
                    replay.verify_final(
                        fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                    )
            self.assertIn("epoch", str(ctx_ep.exception).lower())
            done_path.write_bytes(orig_done)
            freeze_path.write_bytes(orig_freeze)
            sum_path.write_bytes(orig_sum)

    def test_final_rejects_cross_stage_soda_code_and_refit_godas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            builder = lambda n, months=3: _TinyReplayNet(n, months)

            fx1 = _make_full_final_run(base / "soda_mismatch")
            alt_soda = _make_archive_digest("SODA", rows=100, members=1, salt="different-soda")

            def _mut_soda(obj: Dict[str, Any]) -> None:
                cmip5 = obj["data_digest"]["archives"]["CMIP5"]
                obj["data_digest"] = _make_data_digest(
                    {"CMIP5": cmip5, "SODA": alt_soda}, obj["data_digest"]["issue_counts"]
                )

            for m_name in fx1["dev_info"]["models"]:
                for seed in SEEDS:
                    _recompute_selection_and_freeze_for_dev_edit(
                        fx1["run_dir"],
                        f"dev/{m_name}/{seed}/done.json",
                        _mut_soda,
                        update_selection_data=True,
                    )
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError) as ctx1:
                    replay.verify_final(
                        fx1["run_dir"], fx1["data_dir"], fx1["ham_dir"], package_dir=fx1["pkg_dir"]
                    )
            self.assertIn("soda", str(ctx1.exception).lower())

            fx2 = _make_full_final_run(base / "refit_godas")
            rd_path = fx2["run_dir"] / "refit" / "A" / "42" / "done.json"
            rd = json.loads(rd_path.read_text(encoding="utf-8"))
            rd["data_digest"]["archives"]["GODAS"] = _make_archive_digest("GODAS", 36, 1)
            new_rd_sha = _write_json(rd_path, rd)
            fz_path = fx2["run_dir"] / "freeze.json"
            fz = json.loads(fz_path.read_text(encoding="utf-8"))
            fz["refit"]["A"]["42"]["done_sha256"] = new_rd_sha
            new_fz_sha = _write_json(fz_path, fz)
            sm_path = fx2["run_dir"] / "eval" / "summary.json"
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            sm["freeze_sha256"] = new_fz_sha
            _write_json(sm_path, sm)
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError) as ctx2:
                    replay.verify_final(
                        fx2["run_dir"], fx2["data_dir"], fx2["ham_dir"], package_dir=fx2["pkg_dir"]
                    )
            self.assertIn("godas", str(ctx2.exception).lower())

    def test_final_rejects_replay_truth_ham_and_summary_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ham_ref = base / "Ham_scores.json"
            fx = _make_full_final_run(base, ham_ref_path=ham_ref)
            builder = lambda n, months=3: _TinyReplayNet(n, months)

            pred_path = fx["run_dir"] / "eval" / "predictions.npz"
            summary_path = fx["run_dir"] / "eval" / "summary.json"
            orig_pred_bytes = pred_path.read_bytes()
            orig_summary_bytes = summary_path.read_bytes()

            arrays_bad = {k: v.copy() for k, v in fx["pred_arrays"].items()}
            arrays_bad["A"][0, 5, 3, 10] += np.float32(5e-4)
            np.savez(str(pred_path), **arrays_bad)
            summary_bad = dict(fx["summary"])
            summary_bad["predictions_sha256"] = _sha256_file(pred_path)
            _write_json(summary_path, summary_bad)
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError):
                    replay.verify_final(
                        fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                    )

            arrays_truth = {k: v.copy() for k, v in fx["pred_arrays"].items()}
            arrays_truth["truth"][0, 0, 0] += np.float32(5e-6)
            np.savez(str(pred_path), **arrays_truth)
            summary_truth = dict(fx["summary"])
            summary_truth["predictions_sha256"] = _sha256_file(pred_path)
            _write_json(summary_path, summary_truth)
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError) as ctx_t:
                    replay.verify_final(
                        fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                    )
            self.assertIn("truth", str(ctx_t.exception).lower())

            arrays_ham = {k: v.copy() for k, v in fx["pred_arrays"].items()}
            arrays_ham["Ham"][0, 0, 0] += np.float32(5e-6)
            np.savez(str(pred_path), **arrays_ham)
            summary_ham = dict(fx["summary"])
            summary_ham["predictions_sha256"] = _sha256_file(pred_path)
            _write_json(summary_path, summary_ham)
            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError):
                    replay.verify_final(
                        fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                    )

            pred_path.write_bytes(orig_pred_bytes)

            for mut in (
                lambda s: s.pop("metrics"),
                lambda s: s.pop("ham_check"),
                lambda s: s["metrics"]["Ham"].__setitem__("mean_r", s["metrics"]["Ham"]["mean_r"] + 1e-4),
            ):
                sm = json.loads(orig_summary_bytes.decode("utf-8"))
                mut(sm)
                _write_json(summary_path, sm)
                with mock.patch("ocean.models.build", side_effect=builder):
                    with self.assertRaises(replay.ReplayError):
                        replay.verify_final(
                            fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                        )

            summary_path.write_bytes(orig_summary_bytes)

    def test_final_allows_symlinked_data_and_ham_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fx = _make_full_final_run(base)
            data_link = base / "data_link"
            ham_link = base / "ham_link"
            _try_symlink(fx["data_dir"], data_link, self)
            _try_symlink(fx["ham_dir"], ham_link, self)
            with mock.patch("ocean.models.build", side_effect=lambda n, months=3: _TinyReplayNet(n, months)):
                report = replay.verify_final(
                    fx["run_dir"], data_link, ham_link, threads=1, package_dir=fx["pkg_dir"]
                )
            self.assertTrue(report["passed"])
            self.assertEqual(report["replay"]["unique_windows"], 429)

    def test_final_rejects_symlinked_eval_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fx = _make_full_final_run(base)
            moved_eval = base / "moved_eval"
            (fx["run_dir"] / "eval").rename(moved_eval)
            _try_symlink(moved_eval, fx["run_dir"] / "eval", self)
            with mock.patch("ocean.models.build", side_effect=lambda n, months=3: _TinyReplayNet(n, months)):
                with self.assertRaises(replay.ReplayError) as ctx:
                    replay.verify_final(
                        fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                    )
            self.assertIn("symlink", str(ctx.exception).lower())

    def test_final_cli_preserves_previous_pass_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fx = _make_full_final_run(base)
            builder = lambda n, months=3: _TinyReplayNet(n, months)

            with mock.patch("ocean.models.build", side_effect=builder), mock.patch.object(
                replay, "_resolve_package_dir", return_value=fx["pkg_dir"]
            ):
                rc1, stdout1, stderr1 = _run_cli(
                    [
                        "--root",
                        str(fx["run_dir"]),
                        "--stage",
                        "final",
                        "--data",
                        str(fx["data_dir"]),
                        "--ham",
                        str(fx["ham_dir"]),
                        "--threads",
                        "1",
                    ]
                )
            self.assertEqual(rc1, 0, stderr1)
            self.assertIn("stage=final", stdout1)
            self.assertIn("unique_windows=429", stdout1)
            report_path = fx["run_dir"] / "review" / "final.json"
            original_bytes = report_path.read_bytes()

            gdat = fx["ham_dir"] / "CNN" / "output" / "nino34_2month_1" / "combination.gdat"
            vals = np.frombuffer(gdat.read_bytes(), dtype="<f4").copy()
            vals[2] = np.float32(vals[2] + np.float32(1e-3))
            gdat.write_bytes(vals.tobytes())

            with mock.patch("ocean.models.build", side_effect=builder), mock.patch.object(
                replay, "_resolve_package_dir", return_value=fx["pkg_dir"]
            ):
                rc2, _, stderr2 = _run_cli(
                    [
                        "--root",
                        str(fx["run_dir"]),
                        "--stage",
                        "final",
                        "--data",
                        str(fx["data_dir"]),
                        "--ham",
                        str(fx["ham_dir"]),
                        "--threads",
                        "1",
                    ]
                )
            self.assertNotEqual(rc2, 0)
            self.assertEqual(report_path.read_bytes(), original_bytes)
            failed_path = fx["run_dir"] / "review" / "final.failed.json"
            self.assertTrue(failed_path.is_file())
            failed = json.loads(failed_path.read_text(encoding="utf-8"))
            self.assertTrue(failed["preserved_previous_pass"])
            self.assertNotIn(str(fx["run_dir"]), json.dumps(failed))
            self.assertNotIn(str(fx["ham_dir"]), json.dumps(failed))
            self.assertNotIn(str(fx["ham_dir"]), stderr2)

    def test_final_rejects_godas_overlap_corruption_and_missing_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fx = _make_full_final_run(base)
            builder = lambda n, months=3: _TinyReplayNet(n, months)

            rc, _, _ = _run_cli(["--root", str(fx["run_dir"]), "--stage", "final"])
            self.assertNotEqual(rc, 0)

            nc_path = fx["data_dir"] / "GODAS.input.36mon.1980_2015.nc"
            nc = netcdf_file(str(nc_path), "r", mmap=False)
            try:
                sst = np.array(nc.variables["sst"][:], dtype=np.float32, copy=True)
                t300 = np.array(nc.variables["t300"][:], dtype=np.float32, copy=True)
            finally:
                nc.close()
            sst[1, 0, 10, 10] += np.float32(0.5)
            nc_w = netcdf_file(str(nc_path), "w")
            try:
                nc_w.createDimension("time", 36)
                nc_w.createDimension("lev", 36)
                nc_w.createDimension("lat", 24)
                nc_w.createDimension("lon", 72)
                nc_w.createVariable("lev", "f", ("lev",))[:] = np.arange(1.0, 37.0, 1.0, dtype=np.float32)
                nc_w.createVariable("lat", "f", ("lat",))[:] = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
                nc_w.createVariable("lon", "f", ("lon",))[:] = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
                nc_w.createVariable("sst", "f", ("time", "lev", "lat", "lon"))[:] = sst
                nc_w.createVariable("t300", "f", ("time", "lev", "lat", "lon"))[:] = t300
            finally:
                nc_w.close()

            with mock.patch("ocean.models.build", side_effect=builder):
                with self.assertRaises(replay.ReplayError):
                    replay.verify_final(
                        fx["run_dir"], fx["data_dir"], fx["ham_dir"], package_dir=fx["pkg_dir"]
                    )


@unittest.skipUnless(HAS_NUMPY, "NumPy is required")
class TestOceanReplayUpstreamContract(unittest.TestCase):
    """Integration contract tests against real ocean.select / ocean.evaluate synthetic fixtures."""

    def test_upstream_select_and_freeze_four_and_five_models(self) -> None:
        from ocean import evaluate as ocean_evaluate
        from tests import test_ocean_evaluate as eval_tests

        for static_required in (False, True):
            with self.subTest(static_required=static_required), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                run_dir, pkg_dir, _ = eval_tests._build_synthetic_run(
                    base, static_required=static_required, primary="B"
                )
                ocean_evaluate.freeze_run(run_dir, package_dir=pkg_dir)

                report = replay.verify_selection(run_dir, package_dir=pkg_dir)
                self.assertTrue(report["passed"])
                self.assertEqual(report["static_required"], static_required)
                self.assertTrue(report["checks"]["selection_code_digest_verified"])
                self.assertTrue(report["checks"]["selection_data_digest_verified"])

                _, sel_ctx = replay._verify_selection_internal(run_dir, package_dir=pkg_dir)
                _, _, refit_n, code_n, unfrozen = replay._verify_freeze_and_refit(
                    run_dir, sel_ctx, pkg_dir
                )
                self.assertEqual(refit_n, 25 if static_required else 20)
                self.assertEqual(code_n, 6)
                self.assertEqual(unfrozen, [])

    def test_upstream_select_unselected_constant_cell_blank_r(self) -> None:
        from ocean import select as ocean_select
        from tests import test_ocean_evaluate as eval_tests

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = eval_tests._build_synthetic_run(base, static_required=False)
            # Overwrite unselected (epoch=12, step=240) of model A with constant 0.1.
            for seed in SEEDS:
                seed_dir = run_dir / "dev" / "A" / str(seed)
                npz_path = seed_dir / "dev.npz"
                with np.load(str(npz_path), allow_pickle=False) as z:
                    p = z["pred"].copy()
                    t = z["truth"].copy()
                p[2, 4, :, 3, 15] = np.float32(0.1)
                np.savez(str(npz_path), pred=p, truth=t)
                done_path = seed_dir / "done.json"
                done = json.loads(done_path.read_text(encoding="utf-8"))
                done["sha256"] = _sha256_file(npz_path)
                done["dev_rmse"] = eval_tests._compute_dev_rmse(p, t)
                _write_json(done_path, done)

            # Remove prior selection outputs and refit/ so upstream select_run can re-run cleanly.
            (run_dir / "selection.json").unlink()
            (run_dir / "dev_summary.csv").unlink()
            shutil.rmtree(run_dir / "refit")
            code, _ = ocean_select.select_run(run_dir, package_dir=pkg_dir)
            self.assertEqual(code, 0)

            rep = replay.verify_selection(run_dir, package_dir=pkg_dir)
            self.assertTrue(rep["passed"])


@unittest.skipUnless(HAS_NUMPY and HAS_SCIPY and HAS_TORCH, "NumPy, SciPy, and PyTorch required")
class TestOceanReplayUpstreamContractWithTorch(unittest.TestCase):
    """End-to-end integration tests: upstream select + freeze + predict -> replay.verify_final."""

    def test_upstream_predict_to_replay_final_four_and_five_models(self) -> None:
        from ocean import evaluate as ocean_evaluate
        from tests import test_ocean_evaluate as eval_tests

        for static_required in (False, True):
            with self.subTest(static_required=static_required), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                run_dir, pkg_dir, _ = eval_tests._build_synthetic_run(
                    base,
                    static_required=static_required,
                    primary="B",
                    write_torch_weights=True,
                )
                ocean_evaluate.freeze_run(run_dir, package_dir=pkg_dir)

                mock_data, mock_models, _ = eval_tests._make_mock_ocean_modules()
                ref_archive = mock_data.load_archive(base / "data", "GODAS")
                ref_issues = mock_data.make_issues(ref_archive, 2, 36, months=3)
                expected_truth = mock_data.cube(ref_issues, ref_issues.y)
                ham_dir, ref_path, _ = eval_tests._write_synthetic_ham_and_ref(base, expected_truth)

                # Write matching raw GODAS NetCDF3 files so replay reads them independently via SciPy.
                sst_blocks = np.empty((36, 36, 24, 72), dtype=np.float32)
                t300_blocks = np.empty((36, 36, 24, 72), dtype=np.float32)
                for r in range(36):
                    sst_blocks[r] = ref_archive.fields[0, 12 * r : 12 * r + 36, 0]
                    t300_blocks[r] = ref_archive.fields[0, 12 * r : 12 * r + 36, 1]
                _write_netcdf_pair(base / "data", sst_blocks, t300_blocks, ref_archive.labels[0])

                with mock.patch.dict(
                    sys.modules, {"ocean.data": mock_data, "ocean.models": mock_models}
                ):
                    ocean_evaluate.predict_run(
                        run_dir,
                        base / "data",
                        ham_dir,
                        threads=1,
                        ham_ref=ref_path,
                        ham_cells_ref=base / "cells.csv",
                        batch_size=37,
                        package_dir=pkg_dir,
                    )

                with mock.patch.dict(sys.modules, {"ocean.models": mock_models}):
                    report = replay.verify_final(
                        run_dir,
                        base / "data",
                        ham_dir,
                        threads=1,
                        batch_size=64,
                        ham_ref=ref_path,
                        ham_cells_ref=base / "cells.csv",
                        package_dir=pkg_dir,
                    )

                self.assertTrue(report["passed"])
                self.assertEqual(report["static_required"], static_required)
                self.assertEqual(report["unfrozen_package_files"], [])
                self.assertEqual(
                    report["replay"]["model_seed_states_replayed"],
                    25 if static_required else 20,
                )
                self.assertTrue(report["checks"]["ham_scores_ref_checked"])
                self.assertTrue(report["checks"]["ham_cells_ref_checked"])
                self.assertLessEqual(report["replay"]["max_abs_err"], 1e-4)
                self.assertLessEqual(report["labels"]["godas_truth_max_abs_err"], 1e-6)
                self.assertLessEqual(report["labels"]["ham_gdat_max_abs_err"], 1e-6)


if __name__ == "__main__":
    unittest.main()
