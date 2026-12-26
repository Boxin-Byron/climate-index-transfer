"""Publication schematic of frozen ocean domains and prescribed perturbations."""

from __future__ import annotations

import argparse, csv, hashlib, importlib, io, json, math, os, re, sys, tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from ocean import perturb

FREEZE_VERSION, DIAG_SCHEMA_VERSION = 1, "1.0"
CANDIDATE_MODELS: Tuple[str, ...] = ("A", "B", "C")
BASE_SEEDED_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
EXPECTED_YEARS, EXPECTED_SEASONS, EXPECTED_LEADS = 34, 12, 22
EXPECTED_LAT_COUNT, EXPECTED_LON_COUNT, GRID_STEP_DEG = 24, 72, 5.0
BOOTSTRAP_SEED, BOOTSTRAP_BLOCK_LEN, BOOTSTRAP_DRAWS = 20261226, 3, 10000
EXPECTED_CI_PERCENTILES: Tuple[float, float] = (2.5, 97.5)
DIAG_EVAL_ATOL: float = 1e-4

OUTPUT_FILES: Tuple[str, str] = ("domains.png", "domains.svg")
FIG_SIZE: Tuple[float, float] = (9.0, 6.5)
PNG_DPI: int = 300
FIG_TITLE = "Ocean domains and prescribed perturbations"

_EXPECTED_BANDS: Dict[str, Tuple[int, int]] = {
    "2-23": (2, 23), "2-6": (2, 6), "7-12": (7, 12),
    "13-18": (13, 18), "19-23": (19, 23), "13-23": (13, 23),
}
_DIAG_METRICS: Tuple[str, ...] = (
    "partial_obs", "partial_pred", "heat_gain", "tilt_gain",
    "indian_dr", "indian_drmse", "atlantic_dr", "atlantic_drmse",
)
_SEASON_SKILL: Tuple[str, ...] = ("r", "rmse", "obs_sd", "pred_sd", "var_ratio", "sd_ratio", "nrmse")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_LAND_COLOR, _OCEAN_COLOR, _H_COLOR, _S0_COLOR, _SWAP_COLOR = "#D3D8DF", "#E5F2FA", "#0072B2", "#D55E00", "#007A5E"
_INK_DARK, _INK_MUTED, _RULE_COLOR = "#1A1D21", "#4A5568", "#CFD6DC"
_PLOT_RC: Dict[str, Any] = {
    "font.family": "DejaVu Sans", "hatch.linewidth": 0.65, "axes.linewidth": 0.75,
    "svg.fonttype": "none", "svg.hashsalt": "ocean-domains", "savefig.bbox": "standard",
}


def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_real(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _is_int_list(v: Any, exp: Sequence[int]) -> bool:
    return isinstance(v, list) and len(v) == len(exp) and all(_is_int(x) and x == e for x, e in zip(v, exp))


def _hex64(v: Any, label: str) -> str:
    if not isinstance(v, str) or _HEX64_RE.fullmatch(v.lower()) is None:
        raise ValueError(f"Invalid SHA-256 digest for {label}")
    return v.lower()


def _check_meta(obj: Dict[str, Any], primary: str, static_req: bool, seeded: Sequence[str], label: str) -> None:
    if obj.get("primary") != primary or obj.get("static_required") is not static_req or obj.get("models") != list(seeded) or not _is_int_list(obj.get("seeds"), SEEDS):
        raise ValueError(f"{label} metadata does not match freeze.json")


def _require_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlink rejected for required file: {label}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {label}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Required file is empty: {label}")


def _sha256(path: Path, label: str) -> str:
    _require_file(path, label)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path, label: str) -> Dict[str, Any]:
    _require_file(path, label)
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {t}")))
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid finite JSON in {label}: {exc}") from exc
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"{label} must be a non-empty JSON object")
    return obj


def _verify_file_ref(root: Path, block: Any, expected_name: str, label: str) -> None:
    if not isinstance(block, dict) or block.get("path") != expected_name:
        raise ValueError(f"freeze.json {label} block is malformed")
    if _sha256(root / expected_name, expected_name) != _hex64(block.get("sha256"), f"freeze.{label}.sha256"):
        raise ValueError(f"{expected_name} SHA-256 does not match freeze.json")


def _ensure_output_absent(out_dir: Path) -> None:
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        raise FileExistsError("Output path exists and is not a directory; refusing to overwrite")
    if out_dir.is_dir():
        hits = [n for n in OUTPUT_FILES if (out_dir / n).exists() or (out_dir / n).is_symlink()]
        if hits:
            raise FileExistsError(f"Existing target file(s) ({', '.join(hits)}); refusing to overwrite")
        if any(out_dir.iterdir()):
            raise FileExistsError("Output directory is not empty; refusing to overwrite")


def _verify_csv(path: Path, label: str, header: Tuple[str, ...], expected_rows: int) -> None:
    _require_file(path, label)
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            if tuple(next(reader, ())) != header:
                raise ValueError(f"Unexpected CSV header in {label}")
            rows = sum(1 for _ in reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"Failed to validate CSV {label}: {exc}") from exc
    if rows != expected_rows:
        raise ValueError(f"Row count mismatch in {label}: expected {expected_rows}, got {rows}")


def _verify_diagnostics(run_root: Path, seeded: Sequence[str], all_models: Sequence[str]) -> None:
    diag = run_root / "diagnostics"
    if diag.is_symlink() or not diag.is_dir():
        raise FileNotFoundError("Missing completed diagnostics directory: diagnostics/")
    bands_hdr = ("model", "band") + _DIAG_METRICS + tuple(f"{m}_{s}" for m in _DIAG_METRICS for s in ("lo", "hi")) + tuple(f"{m}_undefined" for m in _DIAG_METRICS)
    n_all, n_bands = len(all_models), len(_EXPECTED_BANDS)
    _verify_csv(diag / "cells.csv", "diagnostics/cells.csv", ("model", "season", "lead") + _DIAG_METRICS, n_all * EXPECTED_SEASONS * EXPECTED_LEADS)
    _verify_csv(diag / "leads.csv", "diagnostics/leads.csv", ("model", "lead") + _DIAG_METRICS, n_all * EXPECTED_LEADS)
    _verify_csv(diag / "bands.csv", "diagnostics/bands.csv", bands_hdr, n_all * n_bands)
    _verify_csv(diag / "seasons.csv", "diagnostics/seasons.csv", ("model", "band", "season", "season_name") + _DIAG_METRICS + _SEASON_SKILL, n_all * n_bands * EXPECTED_SEASONS)

    s = _read_json(diag / "summary.json", "diagnostics/summary.json")
    if s.get("schema_version") != DIAG_SCHEMA_VERSION or s.get("models") != list(all_models) or not _is_int_list(s.get("seeds"), SEEDS):
        raise ValueError("diagnostics/summary.json header metadata mismatch")
    if any(not _is_int(s.get(k)) or s[k] != e for k, e in (("n_years", EXPECTED_YEARS), ("n_seasons", EXPECTED_SEASONS), ("n_leads", EXPECTED_LEADS))):
        raise ValueError("diagnostics/summary.json grid dimensions mismatch")
    bands = s.get("bands")
    if not isinstance(bands, dict) or set(bands) != set(_EXPECTED_BANDS) or any(not _is_int_list(bands[k], v) for k, v in _EXPECTED_BANDS.items()):
        raise ValueError("diagnostics/summary.json bands mismatch")
    boot, verif = s.get("bootstrap"), s.get("verification")
    ci = boot.get("ci_percentiles") if isinstance(boot, dict) else None
    if not isinstance(boot, dict) or not _is_int(boot.get("seed")) or boot["seed"] != BOOTSTRAP_SEED or not _is_int(boot.get("block_length")) or boot["block_length"] != BOOTSTRAP_BLOCK_LEN or not _is_int(boot.get("n_draws")) or boot["n_draws"] != BOOTSTRAP_DRAWS:
        raise ValueError("diagnostics/summary.json bootstrap metadata mismatch")
    if not isinstance(ci, list) or len(ci) != 2 or not all(_is_real(x) and math.isclose(float(x), e, rel_tol=0.0, abs_tol=1e-12) for x, e in zip(ci, EXPECTED_CI_PERCENTILES)):
        raise ValueError("diagnostics/summary.json bootstrap ci_percentiles mismatch")
    diffs = verif.get("max_eval_abs_diff") if isinstance(verif, dict) else None
    if not isinstance(verif, dict) or not _is_int(verif.get("sha256_verified_files")) or verif["sha256_verified_files"] != len(seeded) * len(SEEDS):
        raise ValueError("diagnostics/summary.json sha256_verified_files mismatch")
    if not isinstance(diffs, dict) or set(diffs) != set(seeded) or any(not _is_real(diffs[m]) or not (0.0 <= float(diffs[m]) <= DIAG_EVAL_ATOL) for m in seeded):
        raise ValueError("diagnostics/summary.json max_eval_abs_diff mismatch")
    if not isinstance(s.get("undefined_counts"), dict) or not isinstance(s.get("seasonal_amj_vs_djf"), dict):
        raise ValueError("diagnostics/summary.json missing required summaries")


def verify_prerequisites(root: Path, out: Path) -> Dict[str, Any]:
    """Verify frozen run, eval consistency, completed diagnostics, and absent output before reading GODAS."""
    import numpy as np

    run_root = Path(root)
    _ensure_output_absent(Path(out))
    if run_root.is_symlink() or not run_root.is_dir():
        raise FileNotFoundError("Run root directory does not exist")
    eval_dir = run_root / "eval"
    if eval_dir.is_symlink() or not eval_dir.is_dir():
        raise FileNotFoundError("Missing regular eval directory: eval/")

    freeze = _read_json(run_root / "freeze.json", "freeze.json")
    ev = _read_json(eval_dir / "summary.json", "eval/summary.json")
    freeze_sha = _sha256(run_root / "freeze.json", "freeze.json")
    pred_path = eval_dir / "predictions.npz"
    pred_sha = _sha256(pred_path, "eval/predictions.npz")

    primary, static_req = freeze.get("primary"), freeze.get("static_required")
    if not _is_int(freeze.get("version")) or freeze["version"] != FREEZE_VERSION or not isinstance(primary, str) or primary not in CANDIDATE_MODELS or not isinstance(static_req, bool):
        raise ValueError("Invalid freeze.json version, primary, or static_required")
    seeded = BASE_SEEDED_MODELS + ("S",) if static_req else BASE_SEEDED_MODELS
    all_models = seeded + ("Ham",)
    if freeze.get("models") != list(seeded) or not _is_int_list(freeze.get("seeds"), SEEDS):
        raise ValueError("freeze.json models or seeds mismatch")

    _verify_file_ref(run_root, freeze.get("selection"), "selection.json", "selection")
    _verify_file_ref(run_root, freeze.get("dev_summary"), "dev_summary.csv", "dev_summary")
    _check_meta(_read_json(run_root / "selection.json", "selection.json"), primary, static_req, seeded, "selection.json")
    chosen, refit, code = freeze.get("chosen"), freeze.get("refit"), freeze.get("code")
    seed_keys = {str(s) for s in SEEDS}
    if not isinstance(chosen, dict) or set(chosen) != set(seeded) or any(not isinstance(chosen[m], dict) for m in seeded):
        raise ValueError("freeze.json chosen block incomplete")
    if not isinstance(refit, dict) or set(refit) != set(seeded) or any(not isinstance(refit[m], dict) or set(refit[m]) != seed_keys or any(not isinstance(refit[m][sk], dict) for sk in seed_keys) for m in seeded):
        raise ValueError("freeze.json refit block incomplete")
    if not isinstance(code, dict) or not code or any(not isinstance(k, str) or not k for k in code):
        raise ValueError("freeze.json code block is malformed")
    for k, digest in code.items():
        _hex64(digest, f"freeze.code[{k}]")

    if ev.get("freeze_path") != "freeze.json" or _hex64(ev.get("freeze_sha256"), "eval/summary.json.freeze_sha256") != freeze_sha or ev.get("predictions_path") != "eval/predictions.npz" or _hex64(ev.get("predictions_sha256"), "eval/summary.json.predictions_sha256") != pred_sha:
        raise ValueError("eval/summary.json artifact path or SHA-256 mismatch")
    _check_meta(ev, primary, static_req, seeded, "eval/summary.json")
    if not isinstance(ev.get("ham_check"), dict) or ev["ham_check"].get("passed") is not True:
        raise ValueError("eval/summary.json missing or failed ham_check")

    exp_shapes: Dict[str, Tuple[int, ...]] = {"truth": (EXPECTED_YEARS, EXPECTED_SEASONS, EXPECTED_LEADS), "Ham": (EXPECTED_YEARS, EXPECTED_SEASONS, EXPECTED_LEADS)}
    exp_shapes.update({m: (len(SEEDS), EXPECTED_YEARS, EXPECTED_SEASONS, EXPECTED_LEADS) for m in seeded})
    shapes = ev.get("shapes")
    if not isinstance(shapes, dict) or set(shapes) != set(exp_shapes) or any(not _is_int_list(shapes[k], v) for k, v in exp_shapes.items()):
        raise ValueError("eval/summary.json shapes missing or mismatched")

    try:
        loaded = np.load(pred_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Failed to load eval/predictions.npz safely: {exc}") from exc
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError("eval/predictions.npz is not a valid NPZ archive")
    with loaded as npz:
        keys = set(npz.files)
        if not set(exp_shapes).issubset(keys):
            raise ValueError(f"eval/predictions.npz missing keys: {sorted(set(exp_shapes) - keys)}")
        if (not static_req) and ("S" in keys):
            raise ValueError("Unexpected 'S' in eval/predictions.npz when static_required is False")
        if "seeds" in keys:
            sa = np.asarray(npz["seeds"])
            if sa.ndim != 1 or sa.dtype == np.bool_ or not np.issubdtype(sa.dtype, np.integer) or sa.tolist() != list(SEEDS):
                raise ValueError("eval/predictions.npz seeds array mismatch")
        for k, shp in exp_shapes.items():
            arr = np.asarray(npz[k])
            if arr.dtype == np.bool_ or arr.dtype.kind not in ("f", "i", "u") or arr.shape != shp or not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"eval/predictions.npz[{k!r}] failed dtype/shape/finiteness check")

    _verify_diagnostics(run_root, seeded, all_models)
    return {"primary": primary, "static_required": static_req, "models": list(all_models)}


def _grid_edges(coords: Any, count: int, step: float, label: str) -> Any:
    import numpy as np

    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 1 or arr.size != count or not np.all(np.isfinite(arr)) or not np.allclose(np.diff(arr), step, rtol=0.0, atol=1e-4):
        raise ValueError(f"{label} must be finite, length {count}, uniformly spaced at {step}°")
    edges = np.empty(count + 1, dtype=np.float64)
    edges[1:-1], edges[0], edges[-1] = 0.5 * (arr[:-1] + arr[1:]), arr[0] - 0.5 * step, arr[-1] + 0.5 * step
    return edges


def _box_rect(mask_2d: Any, lat_edges: Any, lon_edges: Any, name: str) -> Tuple[float, float, float, float]:
    import numpy as np

    rows, cols = np.nonzero(np.any(mask_2d, axis=1))[0], np.nonzero(np.any(mask_2d, axis=0))[0]
    if rows.size == 0 or cols.size == 0 or not (np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)) and np.array_equal(cols, np.arange(cols[0], cols[-1] + 1))):
        raise ValueError(f"Box mask {name} must be a non-empty contiguous rectangle")
    return (float(lon_edges[cols[0]]), float(lon_edges[cols[-1] + 1]), float(lat_edges[rows[0]]), float(lat_edges[rows[-1] + 1]))


def _fmt_signed(value: float, digits: int) -> str:
    return "0.0" if digits == 1 and abs(value) < 1e-12 else f"{value:+.{digits}f}".replace("-", "−")


def build_domains_figure(lat: Any, lon: Any, wet: Any) -> Tuple[Any, Dict[str, Any]]:
    """Build publication schematic from static wet mask and prescribed patterns only."""
    import numpy as np
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgba
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    lat_arr, lon_arr = np.asarray(lat, dtype=np.float64), perturb.normalize_lon(lon)
    lat_edges, lon_edges = _grid_edges(lat_arr, EXPECTED_LAT_COUNT, GRID_STEP_DEG, "lat"), _grid_edges(lon_arr, EXPECTED_LON_COUNT, GRID_STEP_DEG, "lon")
    if not all(math.isclose(float(a), b, abs_tol=1e-4) for a, b in ((lat_arr[0], -55.0), (lat_arr[-1], 60.0), (lon_arr[0], 0.0), (lon_arr[-1], 355.0))):
        raise ValueError("Expected grid coverage lat −55..60° and lon 0..355°")
    masks = perturb.build_spatial_masks(lat_arr, lon_arr, wet)
    patterns = perturb.build_perturbation_patterns(lat_arr, lon_arr, masks["wet_t300"], delta=perturb.PERTURB_DELTA)
    wet_any, wet_t300, h_wet = masks["wet_sst"] | masks["wet_t300"], masks["wet_t300"], patterns["h_wet"]
    delta = float(perturb.PERTURB_DELTA)
    heat_pos, tilt_pos = delta * patterns["heat_unit"], delta * patterns["tilt_unit"]
    rects = {n: _box_rect(masks["boxes"][n], lat_edges, lon_edges, n) for n in ("S0", "H", "indian", "atlantic")}
    west_val = float(np.min(tilt_pos[h_wet & (lon_arr[None, :] < perturb.TILT_SPLIT_LON)]))
    east_val = float(np.max(tilt_pos[h_wet & (lon_arr[None, :] >= perturb.TILT_SPLIT_LON)]))
    vmax = max(0.25, math.ceil(float(max(np.max(np.abs(heat_pos)), np.max(np.abs(tilt_pos)))) / 0.05) * 0.05)
    lon_wrap = np.append(lon_edges, lon_edges[-1] + GRID_STEP_DEG)
    land_ocean_cmap = ListedColormap([_LAND_COLOR, _OCEAN_COLOR])
    div_cmap = LinearSegmentedColormap.from_list("t300_div", ["#2166AC", "#F7F7F7", "#D55E00"], N=256)
    div_cmap.set_bad((0.0, 0.0, 0.0, 0.0))

    with rc_context(_PLOT_RC):
        fig = Figure(figsize=FIG_SIZE, dpi=PNG_DPI, facecolor="white")
        FigureCanvasAgg(fig)
        fig.text(0.50, 0.953, FIG_TITLE, ha="center", va="center", fontsize=13.2, fontweight="bold", color=_INK_DARK)
        fig.text(0.075, 0.903, "a   Static 5° domain mask  |  Swaps: Indian & Atlantic (SST + T300, all 3 input months, ±17 yr)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=_INK_DARK)
        ax_map = fig.add_axes([0.075, 0.506, 0.880, 0.366], facecolor="white")
        ax_map.pcolormesh(lon_wrap, lat_edges, np.concatenate([wet_any, wet_any[:, :1]], axis=1).astype(np.float64), cmap=land_ocean_cmap, vmin=0.0, vmax=1.0, shading="flat", edgecolors="none", rasterized=False, zorder=1)
        for fill_mask, col, alpha in ((masks["boxes"]["indian"] & wet_any, _SWAP_COLOR, 0.16), (masks["boxes"]["atlantic"] & wet_any, _SWAP_COLOR, 0.16), (masks["h_wet"], _H_COLOR, 0.14), (masks["s0_wet"], _S0_COLOR, 0.22)):
            # Bake alpha into RGBA entry so masked bad pixels stay strictly transparent.
            tint_cmap = ListedColormap([to_rgba(col, alpha=alpha)])
            tint_cmap.set_bad((0.0, 0.0, 0.0, 0.0))
            tint = np.ma.masked_where(~fill_mask, np.ones_like(fill_mask, dtype=np.float64))
            ax_map.pcolormesh(lon_wrap, lat_edges, np.ma.concatenate([tint, tint[:, :1]], axis=1), cmap=tint_cmap, vmin=0.0, vmax=1.0, shading="flat", edgecolors="none", zorder=2)
        for n in ("indian", "atlantic"):
            x0, x1, y0, y1 = rects[n]
            ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=_SWAP_COLOR, hatch="///", linewidth=0.0, alpha=0.42, zorder=3))
            ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=_SWAP_COLOR, linewidth=1.65, linestyle=(0, (4.0, 1.8, 1.0, 1.8)), zorder=4))
        hx0, hx1, hy0, hy1 = rects["H"]
        sx0, sx1, sy0, sy1 = rects["S0"]
        ax_map.add_patch(Rectangle((hx0, hy0), hx1 - hx0, hy1 - hy0, fill=False, edgecolor=_H_COLOR, linewidth=1.95, zorder=5))
        ax_map.add_patch(Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, fill=False, edgecolor=_S0_COLOR, linewidth=1.95, linestyle=(0, (3.2, 2.0)), zorder=6))
        lbox = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88)
        for x, y, txt, va, col in ((75.0, -30.5, "Indian swap\n20°S–20°N, 40–110°E", "top", "#005742"), (325.0, -30.5, "Atlantic swap\n20°S–20°N, 55–15°W", "top", "#005742"), (152.0, 14.5, "H: T300 box\n120°E–80°W", "bottom", "#005280"), (215.0, -14.5, "S₀: Niño3.4\n170–120°W", "top", "#A14500")):
            ax_map.text(x, y, txt, ha="center", va=va, fontsize=7.0 if "swap" in txt else 7.2, color=col, fontweight="bold", bbox=lbox, zorder=8)
        ax_map.plot([152.0, 152.0], [hy1, 14.2], color=_H_COLOR, linewidth=0.9, zorder=7)
        ax_map.plot([215.0, 215.0], [sy0, -14.2], color=_S0_COLOR, linewidth=0.9, zorder=7)
        ax_map.set(xlim=(0.0, 360.0), ylim=(float(lat_edges[0]), float(lat_edges[-1])), xticks=[0, 60, 120, 180, 240, 300, 360], yticks=[-55, -40, -20, 0, 20, 40, 60])
        ax_map.set_xticklabels(["0°", "60°E", "120°E", "180°", "120°W", "60°W", "0°"], fontsize=7.8, color=_INK_DARK)
        ax_map.set_yticklabels(["55°S", "40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=7.8, color=_INK_DARK)
        ax_map.set_xlabel("Longitude (0–360°E; Pacific centered)", fontsize=8.1, color=_INK_DARK, labelpad=4)
        ax_map.set_ylabel("Latitude", fontsize=8.1, color=_INK_DARK, labelpad=4)
        ax_map.tick_params(length=3.0, width=0.7, color=_INK_DARK, pad=2.5)
        for sp in ("top", "right"): ax_map.spines[sp].set_color(_INK_DARK)
        handles = [
            Patch(facecolor=_OCEAN_COLOR, edgecolor="#B0C4D4", linewidth=0.6, label="Ocean (wet)"),
            Patch(facecolor=_LAND_COLOR, edgecolor="#B8BEC6", linewidth=0.6, label="Land / masked"),
            Patch(facecolor="#D5ECE6", edgecolor=_SWAP_COLOR, hatch="///", linewidth=1.1, label="Swaps (SST + T300, 3 mo)"),
            Line2D([0], [0], color=_H_COLOR, linewidth=1.9, label="H (T300, 5°S–5°N)"),
            Line2D([0], [0], color=_S0_COLOR, linewidth=1.9, linestyle=(0, (3.2, 2.0)), label="S₀ (SST, Niño3.4, 5°S–5°N)"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.415), ncol=5, frameon=False, fontsize=7.0, handlelength=1.9, handletextpad=0.45, columnspacing=1.05)
        fig.add_artist(Line2D([0.055, 0.955], [0.381, 0.381], transform=fig.transFigure, color=_RULE_COLOR, linewidth=0.9))
        fig.text(0.50, 0.355, "Fixed-SST subsurface T300 perturbations inside H   (ΔSST = 0;  all 3 input months;  −q = negative branch)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=_INK_DARK)

        ax_heat, ax_tilt, cax = fig.add_axes([0.075, 0.140, 0.372, 0.156], facecolor="white"), fig.add_axes([0.505, 0.140, 0.372, 0.156], facecolor="white"), fig.add_axes([0.896, 0.140, 0.017, 0.156])
        split_edge, bg, mappable = float(perturb.TILT_SPLIT_LON) - 0.5 * GRID_STEP_DEG, np.where(wet_t300, 1.0, 0.0), None  # 197.5°E (160°W in east)
        for ax, pat_2d, title in ((ax_heat, heat_pos, "b  Uniform warming (+q): +0.2 °C in wet H"), (ax_tilt, tilt_pos, "c  West–east dipole (+q): mean 0, RMS 0.2 °C")):
            ax.pcolormesh(lon_edges, lat_edges, bg, cmap=land_ocean_cmap, vmin=0.0, vmax=1.0, shading="flat", edgecolors="none", zorder=1)
            mappable = ax.pcolormesh(lon_edges, lat_edges, np.ma.masked_where(~h_wet, pat_2d), cmap=div_cmap, vmin=-vmax, vmax=vmax, shading="flat", edgecolors="none", zorder=2)
            ax.add_patch(Rectangle((hx0, hy0), hx1 - hx0, hy1 - hy0, fill=False, edgecolor=_H_COLOR, linewidth=1.45, zorder=5))
            ax.set(xlim=(112.5, 287.5), ylim=(-17.5, 17.5), xticks=[120, 160, 200, 240, 280], yticks=[-15, -5, 5, 15])
            ax.set_xticklabels(["120°E", "160°E", "160°W", "120°W", "80°W"], fontsize=7.5, color=_INK_DARK)
            ax.set_xlabel("Longitude", fontsize=7.8, color=_INK_DARK, labelpad=3.5)
            ax.tick_params(length=2.8, width=0.65, color=_INK_DARK, pad=2.2)
            ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color=_INK_DARK, pad=5.0)
        ax_heat.set_yticklabels(["15°S", "5°S", "5°N", "15°N"], fontsize=7.5, color=_INK_DARK)
        ax_heat.set_ylabel("Latitude", fontsize=7.8, color=_INK_DARK, labelpad=4)
        ax_tilt.set_yticklabels([])
        sbox = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88)
        ax_heat.text(200.0, 9.8, "Wet T300 in H: +0.20 °C  (−q = −0.20 °C)", ha="center", va="bottom", fontsize=6.5, color="#A14500", fontweight="bold", bbox=sbox, zorder=7)
        ax_heat.text(200.0, -9.8, "ΔSST = 0 °C  |  land / dry T300 masked", ha="center", va="top", fontsize=6.4, color=_INK_MUTED, bbox=sbox, zorder=7)
        ax_tilt.plot([split_edge, split_edge], [-8.8, 8.8], color=_INK_DARK, linewidth=1.35, linestyle="--", zorder=6)
        ax_tilt.text(155.0, 9.8, f"West <160°W: {_fmt_signed(west_val, 2)} °C", ha="center", va="bottom", fontsize=6.5, color="#A14500", fontweight="bold", bbox=sbox, zorder=7)
        ax_tilt.text(242.0, 9.8, f"East ≥160°W: {_fmt_signed(east_val, 2)} °C", ha="center", va="bottom", fontsize=6.5, color="#164B7A", fontweight="bold", bbox=sbox, zorder=7)
        ax_tilt.text(200.0, -9.8, "Split edge 197.5°E (160°W in east) | mean 0, RMS 0.2 °C", ha="center", va="top", fontsize=6.2, color=_INK_MUTED, bbox=sbox, zorder=7)
        cbar, step = fig.colorbar(mappable, cax=cax), round(vmax / 2.0, 1)
        ticks = [-0.2, -0.1, 0.0, 0.1, 0.2] if vmax <= 0.25 + 1e-9 else ([-vmax, -0.2, 0.0, 0.2, vmax] if vmax <= 0.45 + 1e-9 else [-vmax, -step, 0.0, step, vmax])
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([_fmt_signed(t, 1) for t in ticks])
        cbar.ax.tick_params(labelsize=6.8, length=2.5, width=0.6, pad=2.0, color=_INK_DARK)
        cbar.outline.set_linewidth(0.65)
        cbar.set_label("T300 +q (°C)", fontsize=7.5, color=_INK_DARK, labelpad=4.0)
        fig.text(0.50, 0.042, "Top (a): static 5° land/ocean mask (wet SST or T300) and mismatched-year swaps (SST + T300, 3 input months, ±17 yr shift).\nBottom (b, c): fixed-SST T300 perturbations on wet T300 cells in H (ΔSST = 0; −q gives negative branch; cos(lat) weights).", ha="center", va="center", fontsize=7.0, color=_INK_MUTED, linespacing=1.38)
    return fig, {"rects": rects, "split_edge_lon": split_edge, "west_val": west_val, "east_val": east_val, "vmax": vmax, "masks_summary": masks["summary"], "perturbations_summary": patterns["summary"]}


def _atomic_write_no_overwrite(path: Path, data: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output file already exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        try:
            os.link(str(tmp_path), str(path))
        except FileExistsError as exc:
            raise FileExistsError(f"Output file already exists: {path.name}") from exc
        except OSError:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
            try:
                dst = os.fdopen(fd, "wb")
            except Exception:
                os.close(fd)
                path.unlink(missing_ok=True)
                raise
            try:
                with dst:
                    dst.write(data)
                    dst.flush()
                    os.fsync(dst.fileno())
            except Exception:
                path.unlink(missing_ok=True)
                raise
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def save_domains_outputs(fig: Any, out_dir: Path) -> Tuple[Path, Path]:
    """Render and atomically write strictly domains.png and domains.svg without overwriting."""
    from matplotlib import rc_context

    target_dir = Path(out_dir)
    _ensure_output_absent(target_dir)
    png_buf, svg_buf = io.BytesIO(), io.BytesIO()
    with rc_context(_PLOT_RC):
        fig.savefig(png_buf, format="png", dpi=PNG_DPI, facecolor="white", metadata={"Title": FIG_TITLE, "Software": None})
        fig.savefig(svg_buf, format="svg", facecolor="white", metadata={"Title": FIG_TITLE, "Date": None, "Creator": None})
    png_path, svg_path = target_dir / "domains.png", target_dir / "domains.svg"
    _atomic_write_no_overwrite(png_path, png_buf.getvalue())
    try:
        _atomic_write_no_overwrite(svg_path, svg_buf.getvalue())
    except Exception:
        png_path.unlink(missing_ok=True)
        raise
    return png_path, svg_path


def render_domains(root: Path, data_dir: Path, out_dir: Path) -> Tuple[Path, Path]:
    """Verify prerequisites first, read only static GODAS coordinates/mask, and save outputs."""
    import numpy as np

    verify_prerequisites(Path(root), Path(out_dir))
    archive = importlib.import_module("ocean.data").load_archive(Path(data_dir), "GODAS")
    try:
        lat, lon, wet = np.array(archive.lat, dtype=np.float64, copy=True), np.array(archive.lon, dtype=np.float64, copy=True), np.array(archive.wet, dtype=bool, copy=True)
    finally:
        del archive
    fig, _info = build_domains_figure(lat, lon, wet)
    return save_domains_outputs(fig, Path(out_dir))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -B -m ocean.domains", description="Generate ocean domain and prescribed perturbation schematic (PNG and SVG).")
    p.add_argument("--root", type=Path, required=True, help="Completed frozen run directory.")
    p.add_argument("--data", type=Path, required=True, help="Data directory containing GODAS archive.")
    p.add_argument("--out", type=Path, required=True, help="New empty output directory for domains.png and domains.svg.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        render_domains(args.root, args.data, args.out)
    except Exception as exc:
        msg = f"{exc.strerror or type(exc).__name__}: {Path(str(exc.filename)).name}" if isinstance(exc, OSError) and getattr(exc, "filename", None) else str(exc)
        print(f"ocean.domains failed: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
