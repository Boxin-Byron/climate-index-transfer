"""Pure-stdlib synthetic unit tests for ocean.release (not executed during authoring)."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
import zipfile

from ocean import release

SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
EPOCHS: Tuple[int, ...] = (4, 8, 12)
STEPS: Tuple[int, ...] = (0, 24, 72, 144, 240)
BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
REGION_MODELS: Tuple[str, ...] = ("B", "S")
EVAL_CUBE_SHAPE: Tuple[int, int, int] = (34, 12, 22)
EVAL_SEED_SHAPE: Tuple[int, int, int, int] = (5, 34, 12, 22)
DEV_PRED_SHAPE: Tuple[int, int, int, int, int] = (3, 5, 23, 12, 22)
DEV_CUBE_SHAPE: Tuple[int, int, int] = (23, 12, 22)
CORE_FILES: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
SEL_CODE_FILES: Tuple[str, ...] = CORE_FILES + ("ocean/select.py",)
ARCHIVE_ARRAYS: Tuple[str, ...] = ("fields", "labels", "wet", "lat", "lon")

TRAIN_CONFIG: Dict[str, Any] = {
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

REGION_METRICS: Tuple[str, ...] = (
    "gather_pairwise_cosine_mean",
    "gather_sample_to_mean_cosine_mean",
    "gather_effective_cells_ratio_mean",
    "write_effective_groups_mean",
    "gather_sum_max_abs_err",
    "write_sum_max_abs_err",
    "dry_max_abs",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_tag(tag: str) -> str:
    return _sha256_bytes(tag.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_code_digest(code_map: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(code_map):
        h.update(f"{rel}:{code_map[rel]}\n".encode("utf-8"))
    return h.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _make_npy_bytes(
    shape: Tuple[int, ...],
    *,
    descr: str = "<f4",
    major: int = 1,
    truncate_payload: int = 0,
) -> bytes:
    header_dict = (
        "{'descr': '"
        + descr
        + "', 'fortran_order': False, 'shape': "
        + repr(tuple(int(d) for d in shape))
        + ", }"
    ).encode("latin1")
    preamble_len = 10 if major == 1 else 12
    total = preamble_len + len(header_dict) + 1
    pad = (64 - (total % 64)) % 64
    padded = header_dict + (b" " * pad) + b"\n"
    if major == 1:
        prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded))
    else:
        prefix = b"\x93NUMPY" + bytes([major, 0]) + struct.pack("<I", len(padded))
    n_elems = 1
    for dim in shape:
        n_elems *= dim
    itemsize = int(descr[-1])
    payload_len = max(0, n_elems * itemsize - truncate_payload)
    return prefix + padded + (b"\x00" * payload_len)


def _write_npz_raw(
    path: Path,
    members: Mapping[str, bytes],
    *,
    compression: int = zipfile.ZIP_DEFLATED,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(path), mode="w", compression=compression) as zf:
        for key, data in members.items():
            zf.writestr(f"{key}.npy", data)
    return _sha256_file(path)


def _build_data_digest(
    archive_names: Sequence[str],
    issue_counts: Mapping[str, int],
) -> Dict[str, Any]:
    archives: Dict[str, Dict[str, Any]] = {}
    for arch_name in sorted(archive_names):
        arch_hasher = hashlib.sha256()
        arch_hasher.update(f"archive={arch_name}\n".encode("utf-8"))
        arrays: Dict[str, Dict[str, Any]] = {}
        for attr in ARCHIVE_ARRAYS:
            arr_sha = _sha256_tag(f"{arch_name}.{attr}")
            shape = [1, 2]
            dtype = "float32" if attr != "wet" else "bool"
            arrays[attr] = {"shape": shape, "dtype": dtype, "sha256": arr_sha}
            arch_hasher.update(f"{attr}:{shape}:{dtype}:{arr_sha}\n".encode("utf-8"))
        archives[arch_name] = {
            "name": arch_name,
            "arrays": arrays,
            "sha256": arch_hasher.hexdigest(),
        }
    counts_clean = {k: int(issue_counts[k]) for k in sorted(issue_counts)}
    combined = hashlib.sha256()
    for arch_name in sorted(archives):
        combined.update(f"archive:{arch_name}:{archives[arch_name]['sha256']}\n".encode("utf-8"))
    for key in sorted(counts_clean):
        combined.update(f"issues:{key}:{counts_clean[key]}\n".encode("utf-8"))
    return {
        "archives": archives,
        "issue_counts": counts_clean,
        "sha256": combined.hexdigest(),
    }


def _default_region_values(model: str, seed_idx: int) -> Dict[str, float]:
    offset = 0.0 if model == "B" else 0.05
    return {
        "gather_pairwise_cosine_mean": 0.10 + offset + 0.02 * seed_idx,
        "gather_sample_to_mean_cosine_mean": 0.65 - offset + 0.01 * seed_idx,
        "gather_effective_cells_ratio_mean": 0.30 + offset + 0.005 * seed_idx,
        "write_effective_groups_mean": 5.0 + offset * 10.0 + 0.25 * seed_idx,
        "gather_sum_max_abs_err": 1e-7 * (seed_idx + 1),
        "write_sum_max_abs_err": 2e-7 * (seed_idx + 1),
        "dry_max_abs": 0.0 if seed_idx % 2 == 0 else 1e-8 * seed_idx,
    }


def _build_synthetic_run(
    root: Path,
    *,
    primary: str = "B",
    static_required: bool = False,
    coverage_met: bool = False,
    include_ham_refs: bool = False,
    inject_private: Optional[Mapping[str, Any]] = None,
    npz_descr: str = "<f4",
    npz_major: int = 1,
    npz_compression: int = zipfile.ZIP_DEFLATED,
    unfrozen_files: Sequence[str] = (),
    resumed_pattern: Optional[Sequence[bool]] = None,
    omit_telemetry: bool = False,
    omit_partial_telemetry: bool = False,
    physics_boot_seed: int = 20261226,
    dev_rmse_offset: float = 0.0,
    region_override: Optional[Mapping[str, List[Dict[str, float]]]] = None,
) -> Dict[str, Any]:
    neural = BASE_MODELS + (("S",) if static_required else ())
    scored = neural + ("Ham",)
    extra = dict(inject_private) if inject_private is not None else {}

    def _with_extra(obj: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(obj)
        merged.update(extra)
        return merged

    core_code = {rel: _sha256_tag(f"code:{rel}") for rel in CORE_FILES}
    core_digest = _canonical_code_digest(core_code)
    sel_code = dict(core_code)
    sel_code["ocean/select.py"] = _sha256_tag("code:ocean/select.py")
    freeze_code = dict(sel_code)
    freeze_code["ocean/evaluate.py"] = _sha256_tag("code:ocean/evaluate.py")
    freeze_code_digest = _canonical_code_digest(freeze_code)

    dev_data_digest = _build_data_digest(
        ("CMIP5", "SODA"),
        {"cmip5_train": 35469, "soda_dev_train": 861, "soda_dev_val": 297},
    )
    refit_data_digest = _build_data_digest(("SODA",), {"soda_refit": 1197})
    truth_sha = _sha256_tag("dev_truth")

    model_params = {
        "A": (120000, 120000),
        "B": (125000, 125000),
        "C": (121000, 121000),
        "Hu": (95000, 95000),
        "S": (123000, 123000),
    }
    chosen_cfg = {
        "A": (8, 72),
        "B": (8, 144),
        "C": (12, 24),
        "Hu": (4, 240),
        "S": (8, 72),
    }

    dev_digests: Dict[str, str] = {}
    chosen_sel: Dict[str, Dict[str, Any]] = {}
    chosen_frz: Dict[str, Dict[str, Any]] = {}
    dev_done_shas: Dict[str, Dict[str, str]] = {}
    dev_npz_shas: Dict[str, Dict[str, str]] = {}
    pre_shas_all: Dict[str, Dict[str, Dict[str, str]]] = {}

    for m_idx, model in enumerate(neural):
        ep, st = chosen_cfg[model]
        p_tot, p_trn = model_params[model]
        dev_done_shas[model] = {}
        dev_npz_shas[model] = {}
        pre_shas_all[model] = {}
        seed_rmses: List[float] = []
        for s_idx, seed in enumerate(SEEDS):
            s_key = str(seed)
            seed_rmse = 0.50 + 0.02 * m_idx + 0.005 * s_idx
            seed_rmses.append(seed_rmse)
            dev_npz_sha = _sha256_tag(f"dev_npz:{model}:{seed}")
            pre_map = {
                str(e): _sha256_tag(f"pre:{model}:{seed}:{e}") for e in EPOCHS
            }
            dev_rmse_tbl = {
                str(e): {str(s): 0.80 for s in STEPS} for e in EPOCHS
            }
            dev_rmse_tbl[str(ep)][str(st)] = seed_rmse
            resumed_val = (
                bool(resumed_pattern[s_idx])
                if resumed_pattern is not None
                else (s_idx == 1 and model == "B")
            )
            done_payload: Dict[str, Any] = {
                "stage": "develop",
                "model": model,
                "seed": seed,
                "sha256": dev_npz_sha,
                "pre_sha256": pre_map,
                "config": TRAIN_CONFIG,
                "threads": 4,
                "code_sha256": core_code,
                "code_digest": core_digest,
                "data_digest": dev_data_digest,
                "params_total": p_tot,
                "params_trainable": p_trn,
                "pred_shape": list(DEV_PRED_SHAPE),
                "truth_shape": list(DEV_CUBE_SHAPE),
                "dev_rmse": dev_rmse_tbl,
            }
            if not omit_telemetry and not (omit_partial_telemetry and model == "A" and seed == 42):
                done_payload.update(
                    {
                        "resumed": resumed_val,
                        "elapsed_sec": 100.0 + 10.0 * m_idx + 2.0 * s_idx,
                        "cmip5_sec": 70.0 + 6.0 * m_idx + 1.0 * s_idx,
                        "soda_sec": 30.0 + 4.0 * m_idx + 1.0 * s_idx,
                    }
                )
            done_payload = _with_extra(done_payload)
            done_sha = _write_json(
                root / "dev" / model / s_key / "done.json", done_payload
            )
            dev_done_shas[model][s_key] = done_sha
            dev_npz_shas[model][s_key] = dev_npz_sha
            pre_shas_all[model][s_key] = pre_map
            dev_digests[f"dev/{model}/{s_key}/done.json"] = done_sha
            dev_digests[f"dev/{model}/{s_key}/dev.npz"] = dev_npz_sha
            for e in EPOCHS:
                dev_digests[f"dev/{model}/{s_key}/pre{e:02d}.pt"] = pre_map[str(e)]

        mean_rmse = math.fsum(seed_rmses) / float(len(SEEDS))
        if model == "A":
            mean_rmse += dev_rmse_offset
        chosen_sel[model] = {
            "epoch": ep,
            "step": st,
            "rmse": mean_rmse,
            "ensemble_r": 0.65 + 0.01 * m_idx,
            "ensemble_rmse": mean_rmse - 0.03,
            "long_r": 0.45 + 0.01 * m_idx,
            "long_rmse": mean_rmse + 0.05,
        }
        chosen_frz[model] = {
            "epoch": ep,
            "step": st,
            "rmse": mean_rmse,
        }

    dev_summary_path = root / "dev_summary.csv"
    dev_summary_bytes = b"model,epoch,step,mean_seed_rmse,ensemble_r,ensemble_rmse,long_r,long_rmse,selected\n"
    dev_summary_path.write_bytes(dev_summary_bytes)
    dev_summary_sha = _sha256_bytes(dev_summary_bytes)

    static_gate = {
        "A": {"long_r": chosen_sel["A"]["long_r"], "long_rmse": chosen_sel["A"]["long_rmse"]},
        "B": {"long_r": chosen_sel["B"]["long_r"], "long_rmse": chosen_sel["B"]["long_rmse"]},
        "C": {"long_r": chosen_sel["C"]["long_r"], "long_rmse": chosen_sel["C"]["long_rmse"]},
        "triggered": static_required,
    }
    selection_payload = _with_extra(
        {
            "primary": primary,
            "static_required": static_required,
            "models": list(neural),
            "seeds": list(SEEDS),
            "epochs": list(EPOCHS),
            "steps": list(STEPS),
            "chosen": chosen_sel,
            "static_gate": static_gate,
            "truth_sha256": truth_sha,
            "digests": {
                "dev": dev_digests,
                "dev_summary_csv": dev_summary_sha,
                "code": sel_code,
                "code_digest": core_digest,
                "data": dev_data_digest,
            },
        }
    )
    sel_sha = _write_json(root / "selection.json", selection_payload)

    refit_done_shas: Dict[str, Dict[str, str]] = {}
    refit_model_shas: Dict[str, Dict[str, str]] = {}
    freeze_refit: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for m_idx, model in enumerate(neural):
        ep, st = chosen_cfg[model]
        p_tot, p_trn = model_params[model]
        refit_done_shas[model] = {}
        refit_model_shas[model] = {}
        freeze_refit[model] = {}
        for s_idx, seed in enumerate(SEEDS):
            s_key = str(seed)
            model_sha = _sha256_tag(f"refit_model:{model}:{seed}")
            pre_sha = pre_shas_all[model][s_key][str(ep)]
            rf_done_payload: Dict[str, Any] = {
                "stage": "refit",
                "model": model,
                "seed": seed,
                "epoch": ep,
                "step": st,
                "sha256": model_sha,
                "pre_sha256": pre_sha,
                "selection_sha256": sel_sha,
                "dev_done_sha256": dev_done_shas[model][s_key],
                "dev_npz_sha256": dev_npz_shas[model][s_key],
                "config": TRAIN_CONFIG,
                "threads": 4,
                "code_sha256": core_code,
                "code_digest": core_digest,
                "data_digest": refit_data_digest,
                "params_total": p_tot,
                "params_trainable": p_trn,
            }
            if not omit_telemetry:
                rf_done_payload["elapsed_sec"] = 20.0 + 3.0 * m_idx + 0.5 * s_idx
            rf_done_payload = _with_extra(rf_done_payload)
            rf_done_sha = _write_json(
                root / "refit" / model / s_key / "done.json", rf_done_payload
            )
            refit_done_shas[model][s_key] = rf_done_sha
            refit_model_shas[model][s_key] = model_sha
            freeze_refit[model][s_key] = {
                "epoch": ep,
                "step": st,
                "model_path": f"refit/{model}/{s_key}/model.pt",
                "model_sha256": model_sha,
                "done_path": f"refit/{model}/{s_key}/done.json",
                "done_sha256": rf_done_sha,
                "selection_sha256": sel_sha,
                "dev_done_sha256": dev_done_shas[model][s_key],
                "dev_npz_sha256": dev_npz_shas[model][s_key],
                "pre_sha256": pre_sha,
            }

    freeze_payload = _with_extra(
        {
            "version": 1,
            "primary": primary,
            "static_required": static_required,
            "models": list(neural),
            "seeds": list(SEEDS),
            "chosen": chosen_frz,
            "selection": {"path": "selection.json", "sha256": sel_sha},
            "dev_summary": {"path": "dev_summary.csv", "sha256": dev_summary_sha},
            "refit": freeze_refit,
            "code": freeze_code,
        }
    )
    frz_sha = _write_json(root / "freeze.json", freeze_payload)

    npz_members = {
        "truth": _make_npy_bytes(EVAL_CUBE_SHAPE, descr=npz_descr, major=npz_major),
        "Ham": _make_npy_bytes(EVAL_CUBE_SHAPE, descr=npz_descr, major=npz_major),
    }
    for model in neural:
        npz_members[model] = _make_npy_bytes(EVAL_SEED_SHAPE, descr=npz_descr, major=npz_major)
    pred_sha = _write_npz_raw(
        root / "eval" / "predictions.npz",
        npz_members,
        compression=npz_compression,
    )

    eval_summary = _with_extra(
        {
            "predictions_path": "eval/predictions.npz",
            "predictions_sha256": pred_sha,
            "freeze_path": "freeze.json",
            "freeze_sha256": frz_sha,
            "primary": primary,
            "static_required": static_required,
            "models": list(neural),
            "seeds": list(SEEDS),
            "shapes": {
                "truth": list(EVAL_CUBE_SHAPE),
                "Ham": list(EVAL_CUBE_SHAPE),
                **{m: list(EVAL_SEED_SHAPE) for m in neural},
            },
            "ham_check": {
                "tolerance": 2e-6,
                "max_abs_diff": 1e-7,
                "cells_checked": 264,
                "rmse_tolerance": 2e-6,
                "rmse_max_abs_diff": 2e-7,
                "rmse_cells_checked": 264,
                "passed": True,
            },
            "metrics": {
                m: {
                    "mean_r": 0.6,
                    "mean_rmse": 0.7,
                    "mean_bias": 0.0,
                    "mean_amp_ratio": 0.9,
                    "long_r": 0.4,
                    "long_rmse": 0.8,
                }
                for m in scored
            },
        }
    )
    _write_json(root / "eval" / "summary.json", eval_summary)

    gate_payload = _with_extra(
        {
            "primary": primary,
            "coverage_met": coverage_met,
            "advance_authorized": False,
            "static_required": static_required,
            "models_scored": list(scored),
            "n_years": 34,
            "n_seasons": 12,
            "n_leads": 22,
            "n_cells": 264,
            "thresholds": {
                "min_lead_wins": 20,
                "min_season_wins": 11,
                "min_cell_wins": 212,
            },
            "primary_vs_ham": {
                "reference": "Ham",
                "lead_wins": 21 if coverage_met else 10,
                "season_wins": 12 if coverage_met else 5,
                "cell_wins": 220 if coverage_met else 100,
                "global_win": coverage_met,
                "all_cells_finite": True,
                "coverage_met": coverage_met,
                "delta_r": 0.05 if coverage_met else -0.02,
                "delta_rmse": -0.04 if coverage_met else 0.03,
                "r_ci_95": [-0.01, 0.09],
                "rmse_ci_95": [-0.08, 0.01],
                "r_bonf_ci": [-0.02, 0.10],
                "rmse_bonf_ci": [-0.09, 0.02],
            },
            "primary_vs_hu": {
                "reference": "Hu",
                "lead_wins": 20 if coverage_met else 8,
                "season_wins": 11 if coverage_met else 4,
                "cell_wins": 212 if coverage_met else 90,
                "global_win": coverage_met,
                "all_cells_finite": True,
                "coverage_met": coverage_met,
                "delta_r": 0.04 if coverage_met else -0.03,
                "delta_rmse": -0.03 if coverage_met else 0.04,
                "r_ci_95": [-0.01, 0.08],
                "rmse_ci_95": [-0.07, 0.01],
                "r_bonf_ci": [-0.02, 0.09],
                "rmse_bonf_ci": [-0.08, 0.02],
            },
            "bootstrap": {
                "n_draws": 10000,
                "batch_size": 500,
                "block_length": 3,
                "seed": 20261226,
            },
            "integrity": {
                "dev_truth_verified": True,
                "truth_finite": True,
                "truth_all_cells_valid": True,
                "truth_nonfinite_cells": 0,
                "truth_constant_cells": 0,
                "models": {
                    m: {
                        "nonfinite_cells": 0,
                        "constant_cells": 0,
                        "invalid_r_cells": 0,
                        "invalid_rmse_cells": 0,
                    }
                    for m in scored
                },
            },
        }
    )
    _write_json(root / "scores" / "gate.json", gate_payload)

    replay_by_model: Dict[str, Dict[str, Any]] = {}
    global_replay_max = 0.0
    for m_idx, model in enumerate(neural):
        by_seed = {
            str(seed): 1e-6 * (m_idx + 1) + 1e-7 * (s_idx + 1)
            for s_idx, seed in enumerate(SEEDS)
        }
        m_max = max(by_seed.values())
        global_replay_max = max(global_replay_max, m_max)
        replay_by_model[model] = {
            "max_abs_err": m_max,
            "by_seed_max_abs_err": by_seed,
        }

    review_sel = _with_extra(
        {
            "stage": "selection",
            "status": "passed",
            "passed": True,
            "godas_accessed": False,
            "primary": primary,
            "static_required": static_required,
            "models": list(neural),
            "seeds": list(SEEDS),
            "epochs": list(EPOCHS),
            "steps": list(STEPS),
            "months": 3,
            "counts": {
                "models": len(neural),
                "seeds": len(SEEDS),
                "seed_runs": len(neural) * len(SEEDS),
                "candidates_per_model": 15,
                "total_candidates": len(neural) * 15,
                "dev_years": 23,
                "cells_per_cube": 264,
                "dev_points_verified": len(neural) * 5 * 15 * 23 * 264,
            },
            "chosen": chosen_sel,
            "static_gate": static_gate,
            "digests": {
                "selection_sha256": sel_sha,
                "truth_sha256": truth_sha,
                "dev_summary_csv_sha256": dev_summary_sha,
                "code_digest": core_digest,
                "data_digest_sha256": dev_data_digest["sha256"],
                "dev_files_verified": len(dev_digests),
                "code_files_verified": len(sel_code),
            },
        }
    )
    _write_json(root / "review" / "selection.json", review_sel)

    n_states = len(neural) * len(SEEDS)
    review_fin = _with_extra(
        {
            "stage": "final",
            "status": "passed",
            "passed": True,
            "godas_accessed": True,
            "primary": primary,
            "static_required": static_required,
            "models": list(neural),
            "seeds": list(SEEDS),
            "months": 3,
            "unfrozen_package_files": list(unfrozen_files),
            "checks": {
                "freeze_code_exact_match": len(unfrozen_files) == 0,
            },
            "labels": {
                "godas_truth_max_abs_err": 0.0,
                "ham_gdat_max_abs_err": 1e-8,
                "tolerance": 1e-6,
                "ham_scores_max_abs_diff": 3e-7 if include_ham_refs else None,
                "ham_rmse_max_abs_diff": 4e-7 if include_ham_refs else None,
            },
            "replay": {
                "unique_windows": 429,
                "cells_per_model_seed": 34 * 12 * 22,
                "model_seed_states_replayed": n_states,
                "total_cells_verified": n_states * 34 * 12 * 22,
                "total_unique_forwards": n_states * 429,
                "tolerance": 1e-4,
                "max_abs_err": global_replay_max,
                "by_model": replay_by_model,
            },
            "digests": {
                "selection_sha256": sel_sha,
                "freeze_sha256": frz_sha,
                "predictions_sha256": pred_sha,
                "dev_summary_csv_sha256": dev_summary_sha,
                "code_digest": core_digest,
                "data_digest_sha256": dev_data_digest["sha256"],
                "refit_states_verified": n_states,
                "freeze_code_files_verified": len(freeze_code),
                "unfrozen_package_files": list(unfrozen_files),
                "dev_files_verified": len(dev_digests),
            },
        }
    )
    _write_json(root / "review" / "final.json", review_fin)

    review_scr = _with_extra(
        {
            "pass": True,
            "checks_total": 1200,
            "checks_passed": 1200,
            "checks_failed": 0,
            "max_error": 2.5e-7,
            "nonfinite_error": False,
            "tol": 1e-6,
            "primary": primary,
            "static_required": static_required,
            "models": list(scored),
            "bootstrap": {
                "method": "explicit_year_index_circular_block",
                "n_draws": 10000,
                "block_length": 3,
                "seed": 20261226,
                "batch_size": 50,
            },
        }
    )
    _write_json(root / "review" / "scores.json", review_scr)

    review_phy = _with_extra(
        {
            "schema_version": 1,
            "pass": True,
            "primary": primary,
            "static_required": static_required,
            "models": list(scored),
            "seeds": list(SEEDS),
            "tolerances": {"metric_tol": 1e-6, "base_tol": 1e-4},
            "bootstrap": {
                "n_boot": 10000,
                "min_required_n_boot": 10000,
                "meets_min_n_boot": True,
                "seed": physics_boot_seed,
                "block_len": 3,
                "ci_percentiles": [2.5, 97.5],
                "method": "circular_block_index_slicing_qr_ols",
            },
            "counts": {"total": 900, "passed": 900, "failed": 0},
            "nonfinite_error": False,
            "max_abs_err": 4.5e-7,
        }
    )
    _write_json(root / "review" / "physics.json", review_phy)

    for m_idx, model in enumerate(neural):
        ep, st = chosen_cfg[model]
        mdir = root / "physical" / model
        mdir.mkdir(parents=True, exist_ok=True)
        for s_idx, seed in enumerate(SEEDS):
            s_key = str(seed)
            npz_path = mdir / f"{s_key}.npz"
            npz_path.write_bytes(b"synthetic-phys-placeholder")
            phys_sha = _sha256_file(npz_path)
            base_err = 5e-7 * (m_idx + 1) + 1e-7 * (s_idx + 1)
            rw_payload: Optional[Dict[str, Any]] = None
            if model in REGION_MODELS:
                vals = (
                    region_override[model][s_idx]
                    if region_override is not None and model in region_override
                    else _default_region_values(model, s_idx)
                )
                rw_payload = {
                    "n_samples": 429,
                    "n_frames": 3,
                    "n_groups": 8,
                    "n_valid_cells": 1100,
                    **vals,
                }
            sidecar = _with_extra(
                {
                    "model": model,
                    "seed": seed,
                    "epoch": ep,
                    "step": st,
                    "shape": list(EVAL_CUBE_SHAPE),
                    "sha256": phys_sha,
                    "max_abs_base_error": base_err,
                    "digests": {
                        "physical_npz": phys_sha,
                        "selection_json": sel_sha,
                        "freeze_json": frz_sha,
                        "eval_predictions_npz": pred_sha,
                        "refit_done_json": refit_done_shas[model][s_key],
                        "refit_model_pt": refit_model_shas[model][s_key],
                    },
                    "checks": {
                        "max_abs_base_error": base_err,
                        "n_issues": 429,
                    },
                    "region_weights": rw_payload,
                }
            )
            _write_json(mdir / f"{s_key}.json", sidecar)

    return {
        "sel_sha": sel_sha,
        "frz_sha": frz_sha,
        "pred_sha": pred_sha,
        "dev_summary_sha": dev_summary_sha,
        "truth_sha": truth_sha,
        "core_digest": core_digest,
        "freeze_code_digest": freeze_code_digest,
        "dev_data_digest": dev_data_digest,
        "refit_done_shas": refit_done_shas,
        "refit_model_shas": refit_model_shas,
        "replay_by_model": replay_by_model,
        "global_replay_max": global_replay_max,
    }


def _mutate_json(path: Path, fn: Any) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    fn(obj)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return obj


def _read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _snapshot_tree(root: Path) -> Dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _assert_no_paths_or_yearly_lists(tc: unittest.TestCase, obj: Any) -> None:
    if isinstance(obj, str):
        tc.assertNotIn("/", obj)
        tc.assertNotIn("\\", obj)
        tc.assertNotIn(":", obj)
    elif isinstance(obj, list):
        tc.assertNotEqual(len(obj), 34)
        for item in obj:
            _assert_no_paths_or_yearly_lists(tc, item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_paths_or_yearly_lists(tc, k)
            _assert_no_paths_or_yearly_lists(tc, v)


def _resync_pred_sha(root: Path, new_pred_sha: str, neural: Sequence[str]) -> None:
    _mutate_json(root / "eval" / "summary.json", lambda d: d.__setitem__("predictions_sha256", new_pred_sha))
    _mutate_json(root / "review" / "final.json", lambda d: d["digests"].__setitem__("predictions_sha256", new_pred_sha))
    for model in neural:
        for seed in SEEDS:
            _mutate_json(
                root / "physical" / model / f"{seed}.json",
                lambda d: d["digests"].__setitem__("eval_predictions_npz", new_pred_sha),
            )


class TestOceanRelease(unittest.TestCase):
    """Comprehensive pure-stdlib tests for ocean.release."""

    def test_release_valid_without_s_and_coverage_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = root / "metadata"
            info = _build_synthetic_run(
                root,
                primary="B",
                static_required=False,
                coverage_met=False,
                include_ham_refs=False,
            )
            before = _snapshot_tree(root)
            rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            after = _snapshot_tree(root)
            self.assertEqual(
                set(after.keys()) - set(before.keys()),
                {"metadata/audit.json", "metadata/models.csv", "metadata/regions.csv"},
            )
            for rel, sha in before.items():
                self.assertEqual(after[rel], sha)

            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["audit.json", "models.csv", "regions.csv"],
            )
            audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(
                audit["reviews"],
                {
                    "selection_passed": True,
                    "final_passed": True,
                    "scores_pass": True,
                    "physics_pass": True,
                },
            )
            self.assertEqual(audit["primary"], "B")
            self.assertIs(audit["static_required"], False)
            self.assertIs(audit["static_gate_triggered"], False)
            self.assertIs(audit["coverage_met"], False)
            self.assertIs(audit["advance_authorized"], False)
            self.assertEqual(audit["models"], ["A", "B", "C", "Hu"])
            self.assertEqual(audit["models_scored"], ["A", "B", "C", "Hu", "Ham"])
            self.assertEqual(audit["seeds"], [42, 43, 44, 45, 46])
            self.assertEqual(audit["replay"]["model_seed_states_replayed"], 20)
            self.assertEqual(audit["replay"]["refit_states_verified"], 20)
            self.assertEqual(audit["bootstrap"]["n_draws"], 10000)
            self.assertEqual(audit["bootstrap"]["seed"], 20261226)
            self.assertEqual(audit["bootstrap"]["physics_seed"], 20261226)
            self.assertNotIn("primary_vs_ham", audit)
            self.assertNotIn("primary_vs_hu", audit)
            self.assertNotIn("integrity", audit)
            self.assertEqual(audit["counts"]["input_months"], 3)
            self.assertEqual(audit["counts"]["issue_counts"]["cmip5_train"], 35469)
            self.assertEqual(audit["counts"]["issue_counts"]["soda_dev_train"], 861)
            self.assertEqual(audit["counts"]["issue_counts"]["soda_dev_val"], 297)
            self.assertEqual(audit["counts"]["issue_counts"]["soda_refit"], 1197)
            self.assertEqual(audit["counts"]["issue_counts"]["godas_eval"], 429)
            self.assertIsNone(audit["max_errors"]["ham_scores_max_abs_diff"])
            self.assertIsNone(audit["max_errors"]["ham_rmse_max_abs_diff"])
            self.assertEqual(audit["code_fingerprints"]["core_code_digest"], info["core_digest"])
            self.assertEqual(audit["code_fingerprints"]["freeze_code_digest"], info["freeze_code_digest"])
            self.assertEqual(audit["artifact_digests"]["predictions_sha256"], info["pred_sha"])
            self.assertEqual(audit["artifact_digests"]["freeze_sha256"], info["frz_sha"])
            self.assertEqual(audit["artifact_digests"]["selection_sha256"], info["sel_sha"])
            self.assertTrue(audit["code_fingerprints"]["freeze_code_exact_match"])
            _assert_no_paths_or_yearly_lists(self, audit)

            m_cols, m_rows = _read_csv_rows(out / "models.csv")
            self.assertEqual(m_cols, list(release.MODELS_CSV_COLUMNS))
            self.assertEqual([r["model"] for r in m_rows], ["A", "B", "C", "Hu"])

            r_cols, r_rows = _read_csv_rows(out / "regions.csv")
            self.assertEqual(r_cols, list(release.REGIONS_CSV_COLUMNS))
            self.assertEqual({r["model"] for r in r_rows}, {"B"})
            self.assertEqual(len(r_rows), len(REGION_METRICS))

    def test_release_valid_with_s_and_coverage_true_and_npy_v2_float64(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_s"
            out = Path(td) / "release_out"
            _build_synthetic_run(
                root,
                primary="A",
                static_required=True,
                coverage_met=True,
                include_ham_refs=True,
                npz_descr="<f8",
                npz_major=2,
                unfrozen_files=("ocean/replay.py",),
            )
            rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["primary"], "A")
            self.assertIs(audit["static_required"], True)
            self.assertIs(audit["static_gate_triggered"], True)
            self.assertIs(audit["coverage_met"], True)
            self.assertIs(audit["advance_authorized"], False)
            self.assertEqual(audit["models"], ["A", "B", "C", "Hu", "S"])
            self.assertEqual(audit["models_scored"], ["A", "B", "C", "Hu", "S", "Ham"])
            self.assertEqual(audit["replay"]["model_seed_states_replayed"], 25)
            self.assertEqual(audit["checks_counts"]["physical_artifacts_verified"], 25)
            self.assertEqual(audit["checks_counts"]["region_artifacts_verified"], 10)
            self.assertEqual(audit["code_fingerprints"]["unfrozen_package_files_count"], 1)
            self.assertIs(audit["code_fingerprints"]["freeze_code_exact_match"], False)
            self.assertAlmostEqual(audit["max_errors"]["ham_scores_max_abs_diff"], 3e-7)
            self.assertAlmostEqual(audit["max_errors"]["ham_rmse_max_abs_diff"], 4e-7)
            _assert_no_paths_or_yearly_lists(self, audit)

            _, m_rows = _read_csv_rows(out / "models.csv")
            self.assertEqual([r["model"] for r in m_rows], ["A", "B", "C", "Hu", "S"])
            self.assertEqual([r["is_primary"] for r in m_rows], ["true", "false", "false", "false", "false"])

            _, r_rows = _read_csv_rows(out / "regions.csv")
            self.assertEqual({r["model"] for r in r_rows}, {"B", "S"})
            self.assertEqual(len(r_rows), 2 * len(REGION_METRICS))

    def test_release_rejects_review_failures(self) -> None:
        cases = (
            ("review/selection.json", lambda d: d.__setitem__("passed", False)),
            ("review/selection.json", lambda d: d.__setitem__("passed", 1)),
            ("review/final.json", lambda d: d.__setitem__("passed", False)),
            ("review/final.json", lambda d: d.__setitem__("status", "failed")),
            ("review/scores.json", lambda d: d.__setitem__("pass", False)),
            ("review/scores.json", lambda d: d.__setitem__("pass", 1)),
            ("review/scores.json", lambda d: d.__setitem__("checks_failed", 1)),
            ("review/scores.json", lambda d: d.__setitem__("nonfinite_error", True)),
            ("review/physics.json", lambda d: d.__setitem__("pass", False)),
            ("review/physics.json", lambda d: d.__setitem__("pass", 1)),
            ("review/physics.json", lambda d: d["counts"].__setitem__("failed", 1)),
            ("review/physics.json", lambda d: d.__setitem__("nonfinite_error", True)),
        )
        for idx, (rel, mut) in enumerate(cases):
            with self.subTest(case=idx, rel=rel):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td) / "run"
                    out = Path(td) / "nested" / "out"
                    _build_synthetic_run(root)
                    _mutate_json(root / rel, mut)
                    rc = release.main(["--root", str(root), "--out", str(out)])
                    self.assertEqual(rc, 1)
                    self.assertFalse(out.exists())
                    self.assertFalse(out.parent.exists())

    def test_release_rejects_consistency_and_gate_errors(self) -> None:
        cases = (
            ("scores/gate.json", lambda d: d.__setitem__("primary", "A")),
            ("scores/gate.json", lambda d: d.__setitem__("advance_authorized", True)),
            ("scores/gate.json", lambda d: d.__setitem__("advance_authorized", 0)),
            ("scores/gate.json", lambda d: d.pop("advance_authorized")),
            ("scores/gate.json", lambda d: d.__setitem__("advance", True)),
            ("scores/gate.json", lambda d: d.__setitem__("models_scored", ["A", "B", "C", "Hu"])),
            ("freeze.json", lambda d: d.__setitem__("primary", "C")),
            ("eval/summary.json", lambda d: d.__setitem__("primary", "A")),
            ("eval/summary.json", lambda d: d["ham_check"].__setitem__("passed", False)),
            ("review/scores.json", lambda d: d.__setitem__("primary", "A")),
            ("review/scores.json", lambda d: d.__setitem__("models", ["A", "B", "C", "Ham"])),
            ("review/scores.json", lambda d: d["bootstrap"].__setitem__("seed", 99999)),
            ("review/physics.json", lambda d: d.__setitem__("primary", "C")),
            ("review/physics.json", lambda d: d.__setitem__("models", ["A", "B", "C", "Hu"])),
            ("review/final.json", lambda d: d["replay"].__setitem__("model_seed_states_replayed", 19)),
            ("review/final.json", lambda d: d["replay"].__setitem__("max_abs_err", 1.0)),
        )
        for idx, (rel, mut) in enumerate(cases):
            with self.subTest(case=idx, rel=rel):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td) / "run"
                    out = Path(td) / "out"
                    _build_synthetic_run(root)
                    _mutate_json(root / rel, mut)
                    rc = release.main(["--root", str(root), "--out", str(out)])
                    self.assertEqual(rc, 1)
                    self.assertFalse(out.exists())

    def test_release_rejects_digest_and_npz_header_mismatches(self) -> None:
        # 1. Tampered predictions.npz bytes (SHA mismatch).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            (root / "eval" / "predictions.npz").write_bytes(b"corrupted")
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

        # 2. Extra array key in predictions.npz (even with resynced SHA-256).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            members = {
                "truth": _make_npy_bytes(EVAL_CUBE_SHAPE),
                "Ham": _make_npy_bytes(EVAL_CUBE_SHAPE),
                "extra": _make_npy_bytes((2,)),
                **{m: _make_npy_bytes(EVAL_SEED_SHAPE) for m in BASE_MODELS},
            }
            new_sha = _write_npz_raw(root / "eval" / "predictions.npz", members)
            _resync_pred_sha(root, new_sha, BASE_MODELS)
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

        # 3. Wrong dtype (<i4) in .npy header.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            members = {
                "truth": _make_npy_bytes(EVAL_CUBE_SHAPE, descr="<i4"),
                "Ham": _make_npy_bytes(EVAL_CUBE_SHAPE),
                **{m: _make_npy_bytes(EVAL_SEED_SHAPE) for m in BASE_MODELS},
            }
            new_sha = _write_npz_raw(root / "eval" / "predictions.npz", members)
            _resync_pred_sha(root, new_sha, BASE_MODELS)
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

        # 4. Truncated .npy payload inside valid zip header.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            members = {
                "truth": _make_npy_bytes(EVAL_CUBE_SHAPE, truncate_payload=16),
                "Ham": _make_npy_bytes(EVAL_CUBE_SHAPE),
                **{m: _make_npy_bytes(EVAL_SEED_SHAPE) for m in BASE_MODELS},
            }
            new_sha = _write_npz_raw(root / "eval" / "predictions.npz", members)
            _resync_pred_sha(root, new_sha, BASE_MODELS)
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

        # 5. Tampered freeze.json selection.sha256, dev_summary.csv, code_digest, refit/physical digests.
        digest_cases = (
            ("freeze.json", lambda d: d["selection"].__setitem__("sha256", "0" * 64)),
            ("selection.json", lambda d: d["digests"].__setitem__("code_digest", "1" * 64)),
            ("freeze.json", lambda d: d["code"].__setitem__("ocean/train.py", "2" * 64)),
            ("refit/A/42/done.json", lambda d: d.__setitem__("dev_npz_sha256", "3" * 64)),
            ("physical/B/42.json", lambda d: d["digests"].__setitem__("refit_done_json", "4" * 64)),
            ("physical/B/42.json", lambda d: d.__setitem__("sha256", "5" * 64)),
            ("dev/A/42/done.json", lambda d: d["dev_rmse"]["8"].__setitem__("72", 9.9)),
        )
        for idx, (rel, mut) in enumerate(digest_cases):
            with self.subTest(digest_case=idx, rel=rel):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td) / "run"
                    out = Path(td) / "out"
                    _build_synthetic_run(root)
                    _mutate_json(root / rel, mut)
                    self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
                    self.assertFalse(out.exists())

        # 6. Targeted RMSE mismatch between selection.chosen[A].rmse and dev done.json (all SHAs consistent).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root, dev_rmse_offset=1e-4)
            buf = io.StringIO()
            from contextlib import redirect_stderr

            with redirect_stderr(buf):
                rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertIn("rmse_vs_dev_done", buf.getvalue())
            self.assertFalse(out.exists())

        # 7. Tampered dev_summary.csv bytes.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            (root / "dev_summary.csv").write_bytes(b"tampered\n")
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

        # 8. Non-finite JSON (NaN) and duplicate JSON key.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            p = root / "physical" / "B" / "42.json"
            p.write_text(p.read_text(encoding="utf-8").replace("429", "NaN", 1), encoding="utf-8")
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(root)
            gate_p = root / "scores" / "gate.json"
            gate_p.write_text('{"primary": "B", "primary": "B"}\n', encoding="utf-8")
            self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

    def test_release_refuses_overwrite_existing_dir_or_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            _build_synthetic_run(root)

            existing_dir = Path(td) / "existing_dir"
            existing_dir.mkdir()
            sentinel = existing_dir / "keep.txt"
            sentinel.write_text("do-not-delete", encoding="utf-8")
            self.assertEqual(release.main(["--root", str(root), "--out", str(existing_dir)]), 1)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "do-not-delete")

            existing_file = Path(td) / "existing_file"
            existing_file.write_text("keep", encoding="utf-8")
            self.assertEqual(release.main(["--root", str(root), "--out", str(existing_file)]), 1)
            self.assertEqual(existing_file.read_text(encoding="utf-8"), "keep")

    def test_release_refuses_symlink_and_dangling_symlink_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            _build_synthetic_run(root)

            target_dir = Path(td) / "real_target"
            target_dir.mkdir()
            sym_out = Path(td) / "sym_out"
            dangling_out = Path(td) / "dangling_out"
            try:
                os.symlink(str(target_dir), str(sym_out))
                os.symlink(str(Path(td) / "nonexistent_target"), str(dangling_out))
            except OSError:
                self.skipTest("symlinks unavailable in this environment")

            self.assertEqual(release.main(["--root", str(root), "--out", str(sym_out)]), 1)
            self.assertEqual(list(target_dir.iterdir()), [])
            self.assertEqual(release.main(["--root", str(root), "--out", str(dangling_out)]), 1)
            self.assertFalse((Path(td) / "nonexistent_target").exists())

    def test_release_optional_telemetry_independent_physics_seed_and_zip_stored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_opt"
            out = Path(td) / "out_opt"
            _build_synthetic_run(
                root,
                npz_compression=zipfile.ZIP_STORED,
                omit_telemetry=True,
                physics_boot_seed=123456,
            )
            rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["bootstrap"]["seed"], 20261226)
            self.assertEqual(audit["bootstrap"]["physics_seed"], 123456)
            _, m_rows = _read_csv_rows(out / "models.csv")
            for row in m_rows:
                self.assertEqual(row["dev_mean_elapsed_sec"], "")
                self.assertEqual(row["dev_mean_cmip5_sec"], "")
                self.assertEqual(row["dev_mean_soda_sec"], "")
                self.assertEqual(row["refit_mean_elapsed_sec"], "")
                self.assertEqual(row["dev_resumed_seeds"], "")

        # Partial telemetry presence across seeds must be rejected (with valid SHAs).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_partial"
            out = Path(td) / "out_partial"
            _build_synthetic_run(root, omit_partial_telemetry=True)
            buf = io.StringIO()
            from contextlib import redirect_stderr

            with redirect_stderr(buf):
                rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertIn("Inconsistent presence", buf.getvalue())
            self.assertFalse(out.exists())

    def test_release_accepts_float32_uniform_collapse_overshoot(self) -> None:
        overshoot_series = [
            {
                "gather_pairwise_cosine_mean": 1.0,
                "gather_sample_to_mean_cosine_mean": 1.0,
                "gather_effective_cells_ratio_mean": 1.0 + 3e-6,
                "write_effective_groups_mean": 8.0 + 3e-6,
                "gather_sum_max_abs_err": 1e-6,
                "write_sum_max_abs_err": 1e-6,
                "dry_max_abs": 0.0,
            }
            for _ in SEEDS
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_collapse"
            out = Path(td) / "out_collapse"
            _build_synthetic_run(root, region_override={"B": overshoot_series})
            rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            _, r_rows = _read_csv_rows(out / "regions.csv")
            r_map = {(r["model"], r["metric"]): r for r in r_rows}
            self.assertAlmostEqual(
                float(r_map[("B", "gather_effective_cells_ratio_mean")]["mean"]),
                1.0 + 3e-6,
                places=12,
            )
            self.assertAlmostEqual(
                float(r_map[("B", "write_effective_groups_mean")]["mean"]),
                8.0 + 3e-6,
                places=12,
            )

    def test_release_strips_private_fields_and_does_not_copy_raw_files(self) -> None:
        secret_unix = "/".join(["", "srv", "secret_user_alpha", "private_run_99"])
        secret_win = "C:" + "\\".join(["", "Users", "alice_secret", "private_proj"])
        private_inject = {
            "username": "alice_secret_user",
            "hostname": "node42.internal.secret",
            "slurm_job_id": "SLURM_987654321",
            "session_id": "sess_tok_xyz789",
            "run_path": secret_unix,
            "local_path": secret_win,
            "yearly_records": list(range(1984, 2018)),
            "calendar_dates": [f"{yr}-01" for yr in range(1984, 2018)],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "metadata"
            _build_synthetic_run(root, static_required=True, inject_private=private_inject)
            (root / "private_notes.json").write_text('{"secret": "never_copy"}\n', encoding="utf-8")
            rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["audit.json", "models.csv", "regions.csv"],
            )
            forbidden_tokens = (
                "alice_secret_user",
                "node42.internal.secret",
                "SLURM_987654321",
                "sess_tok_xyz789",
                "secret_user_alpha",
                "alice_secret",
                "never_copy",
                "yearly_records",
                "calendar_dates",
                "slurm_job_id",
                "hostname",
                "username",
                "session_id",
                "1984-01",
            )
            for fname in ("audit.json", "models.csv", "regions.csv"):
                text = (out / fname).read_text(encoding="utf-8")
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, text)
                self.assertNotIn("/", text)
                self.assertNotIn("\\", text)
                if fname == "audit.json":
                    _assert_no_paths_or_yearly_lists(self, json.loads(text))
                else:
                    self.assertNotIn(":", text)

    def test_models_and_regions_exact_aggregation_and_validation(self) -> None:
        b_series = [
            {
                "gather_pairwise_cosine_mean": -1.0,
                "gather_sample_to_mean_cosine_mean": 0.0,
                "gather_effective_cells_ratio_mean": 0.0,
                "write_effective_groups_mean": 1.0,
                "gather_sum_max_abs_err": 1e-7,
                "write_sum_max_abs_err": 0.0,
                "dry_max_abs": 0.0,
            },
            {
                "gather_pairwise_cosine_mean": -0.5,
                "gather_sample_to_mean_cosine_mean": 0.25,
                "gather_effective_cells_ratio_mean": 0.25,
                "write_effective_groups_mean": 2.0,
                "gather_sum_max_abs_err": 2e-7,
                "write_sum_max_abs_err": 1e-6,
                "dry_max_abs": 0.0,
            },
            {
                "gather_pairwise_cosine_mean": 0.0,
                "gather_sample_to_mean_cosine_mean": 0.5,
                "gather_effective_cells_ratio_mean": 0.5,
                "write_effective_groups_mean": 4.0,
                "gather_sum_max_abs_err": 3e-7,
                "write_sum_max_abs_err": 2e-6,
                "dry_max_abs": 5e-8,
            },
            {
                "gather_pairwise_cosine_mean": 0.5,
                "gather_sample_to_mean_cosine_mean": 0.75,
                "gather_effective_cells_ratio_mean": 0.75,
                "write_effective_groups_mean": 6.0,
                "gather_sum_max_abs_err": 4e-7,
                "write_sum_max_abs_err": 3e-6,
                "dry_max_abs": 1e-7,
            },
            {
                "gather_pairwise_cosine_mean": 1.0,
                "gather_sample_to_mean_cosine_mean": 1.0,
                "gather_effective_cells_ratio_mean": 1.0,
                "write_effective_groups_mean": 8.0,
                "gather_sum_max_abs_err": 5e-7,
                "write_sum_max_abs_err": 4e-6,
                "dry_max_abs": 1.5e-7,
            },
        ]
        s_series = [
            {k: (0.0 if k == "dry_max_abs" else v * 0.5) for k, v in row.items()}
            for row in b_series
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            out = Path(td) / "out"
            _build_synthetic_run(
                root,
                static_required=True,
                resumed_pattern=(False, True, False, True, False),
                region_override={"B": b_series, "S": s_series},
            )
            rc = release.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)

            _, m_rows = _read_csv_rows(out / "models.csv")
            m_map = {r["model"]: r for r in m_rows}
            b_row = m_map["B"]
            # B is index 1: dev elapsed = 110 + 2*s_idx (mean=114), cmip5=76+s_idx (mean=78), soda=34+s_idx (mean=36)
            self.assertAlmostEqual(float(b_row["dev_mean_elapsed_sec"]), 114.0, places=12)
            self.assertAlmostEqual(float(b_row["dev_mean_cmip5_sec"]), 78.0, places=12)
            self.assertAlmostEqual(float(b_row["dev_mean_soda_sec"]), 36.0, places=12)
            # B refit elapsed = 23 + 0.5*s_idx (mean=24)
            self.assertAlmostEqual(float(b_row["refit_mean_elapsed_sec"]), 24.0, places=12)
            self.assertEqual(b_row["dev_resumed_seeds"], "2")
            self.assertEqual(b_row["params_total"], "125000")
            self.assertEqual(b_row["params_trainable"], "125000")
            self.assertEqual(b_row["selected_epoch"], "8")
            self.assertEqual(b_row["selected_step"], "144")
            self.assertAlmostEqual(float(b_row["replay_max_abs_err"]), 2.5e-6, places=12)
            self.assertAlmostEqual(float(b_row["physical_max_base_error"]), 1.5e-6, places=12)

            _, r_rows = _read_csv_rows(out / "regions.csv")
            r_map = {(r["model"], r["metric"]): r for r in r_rows}
            for model, series in (("B", b_series), ("S", s_series)):
                for metric in REGION_METRICS:
                    vals = [entry[metric] for entry in series]
                    exp_mean = math.fsum(vals) / 5.0
                    exp_dev = max(abs(v - exp_mean) for v in vals)
                    row = r_map[(model, metric)]
                    self.assertEqual(row["n_seeds"], "5")
                    self.assertEqual(row["n_samples"], "429")
                    self.assertEqual(row["n_frames"], "3")
                    self.assertEqual(row["n_groups"], "8")
                    self.assertEqual(row["n_valid_cells"], "1100")
                    self.assertAlmostEqual(float(row["mean"]), exp_mean, places=12)
                    self.assertAlmostEqual(float(row["max_abs_dev"]), exp_dev, places=12)
                    self.assertAlmostEqual(float(row["min"]), min(vals), places=12)
                    self.assertAlmostEqual(float(row["max"]), max(vals), places=12)

        # Region validation edge rejections.
        bad_region_cases = (
            ("physical/A/42.json", lambda d: d.__setitem__("region_weights", {"n_samples": 429})),
            ("physical/B/42.json", lambda d: d["region_weights"].pop("dry_max_abs")),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("dry_max_abs", -1e-9)),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("gather_pairwise_cosine_mean", 1.5)),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("gather_effective_cells_ratio_mean", 1.5)),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("gather_effective_cells_ratio_mean", -1e-9)),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("write_effective_groups_mean", 9.0)),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("n_groups", 4)),
            ("physical/B/42.json", lambda d: d["region_weights"].__setitem__("n_samples", 428)),
        )
        for idx, (rel, mut) in enumerate(bad_region_cases):
            with self.subTest(bad_region=idx, rel=rel):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td) / "run"
                    out = Path(td) / "out"
                    _build_synthetic_run(root)
                    _mutate_json(root / rel, mut)
                    self.assertEqual(release.main(["--root", str(root), "--out", str(out)]), 1)
                    self.assertFalse(out.exists())

    def test_pure_stdlib_python39_and_no_personal_paths(self) -> None:
        release_path = Path(__file__).resolve().parents[1] / "ocean" / "release.py"
        src = release_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        allowed_roots = {
            "__future__",
            "argparse",
            "ast",
            "csv",
            "hashlib",
            "io",
            "json",
            "math",
            "os",
            "pathlib",
            "re",
            "struct",
            "sys",
            "tempfile",
            "typing",
            "zipfile",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed_roots)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                mod = (node.module or "").split(".")[0]
                self.assertIn(mod, allowed_roots)
            self.assertNotEqual(node.__class__.__name__, "Match")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = (
                    list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                )
                if node.args.vararg is not None:
                    all_args.append(node.args.vararg)
                if node.args.kwarg is not None:
                    all_args.append(node.args.kwarg)
                ann_nodes = [arg.annotation for arg in all_args if arg.annotation is not None]
                if node.returns is not None:
                    ann_nodes.append(node.returns)
                for ann in ann_nodes:
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.BinOp):
                            self.assertNotIsInstance(sub.op, ast.BitOr)

        test_src = Path(__file__).read_text(encoding="utf-8")
        forbidden_literals = (
            ":" + "\\",
            "/" + "home" + "/",
            "/" + "Users" + "/",
        )
        for label, text in (("ocean/release.py", src), ("tests/test_ocean_release.py", test_src)):
            for pat in forbidden_literals:
                self.assertNotIn(pat, text, msg=label)

    def test_missing_root_sanitizes_error_message(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing_secret_run"
            out = Path(td) / "out"
            buf = io.StringIO()
            from contextlib import redirect_stderr

            with redirect_stderr(buf):
                rc = release.main(["--root", str(missing), "--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertNotIn(str(missing), buf.getvalue())
            self.assertNotIn("missing_secret_run", buf.getvalue())
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
