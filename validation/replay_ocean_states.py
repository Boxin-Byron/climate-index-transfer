"""Independent read-only replay verifier for ocean state-pair tables.

Usage:
    python -B -m validation.replay_ocean_states --root RUN --data data
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit(
        "Run as module: python -B -m validation.replay_ocean_states --root RUN --data data"
    )

import argparse
import csv
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

TOL: float = 1e-9
RNG_SEED: int = 20261226
N_BOOT: int = 10000
BLOCK_LEN: int = 3
N_SEEDS: int = 5
N_YEARS_GODAS: int = 34
N_SEASONS: int = 12
N_LEADS: int = 22
LEAD_MIN: int = 2
LEAD_MAX: int = 23

SOURCES: Tuple[Tuple[str, int], ...] = (
    ("GODAS", N_YEARS_GODAS),
    ("SODA", 98),
)
EXPECTED_BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
    ("2-23", 2, 23),
)
BAND_MAP: Dict[str, Tuple[int, int]] = {
    band: (start, stop) for band, start, stop in EXPECTED_BANDS
}
STABILITY_METRICS: Tuple[str, ...] = (
    "warm_truth",
    "cold_truth",
    "cmw_truth",
    "warm_b",
    "cold_b",
    "cmw_b",
    "cmw_b_minus_truth",
)
MODEL_COLS: Tuple[str, ...] = (
    "warm_b",
    "cold_b",
    "cmw_b",
    "cmw_b_minus_truth",
)
POINTS_COLS: Tuple[str, ...] = (
    "source",
    "band",
    "lead_start",
    "lead_end",
    "n_cells_total",
    "n_warm_cells",
    "n_cold_cells",
    "n_common_cells",
    "n_warm_pairs",
    "n_cold_pairs",
    "warm_s0",
    "warm_h",
    "warm_truth",
    "warm_b",
    "cold_s0",
    "cold_h",
    "cold_truth",
    "cold_b",
    "cmw_s0",
    "cmw_h",
    "cmw_truth",
    "cmw_b",
    "cmw_b_minus_truth",
)
STABILITY_COLS: Tuple[str, ...] = (
    "band",
    "metric",
    "point",
    "boot_n_total",
    "boot_n_valid",
    "boot_p025",
    "boot_p975",
    "n_cells_total",
    "point_common_cells",
    "boot_cells_min",
    "boot_cells_p025",
    "boot_cells_p50",
    "boot_cells_p975",
    "boot_cells_max",
    "l3o_n_total",
    "l3o_n_valid",
    "l3o_min",
    "l3o_max",
    "l3o_cells_min",
    "l3o_cells_max",
)
_INT_RE = re.compile(r"-?[0-9]+")


class VerificationError(RuntimeError):
    """Raised when replay inputs or outputs fail structural or numeric verification."""


def _parse_int(raw: str, label: str) -> int:
    if not isinstance(raw, str) or _INT_RE.fullmatch(raw) is None:
        raise VerificationError(f"invalid integer in {label}")
    return int(raw)


def _parse_float(raw: str, label: str) -> float:
    if not isinstance(raw, str) or not raw or raw != raw.strip() or "_" in raw:
        raise VerificationError(f"missing or malformed float in {label}")
    try:
        val = float(raw)
    except ValueError:
        raise VerificationError(f"invalid float in {label}") from None
    if not math.isfinite(val):
        raise VerificationError(f"non-finite float in {label}")
    return val


class _Tracker:
    def __init__(self) -> None:
        self.checks: int = 0
        self.max_err: float = 0.0

    def close(self, raw: str, want: float, label: str) -> None:
        val = _parse_float(raw, label)
        target = float(want)
        if not math.isfinite(target):
            raise VerificationError(f"non-finite float in {label}")
        diff = abs(val - target)
        if not (math.isfinite(diff) and diff <= TOL):
            raise VerificationError(
                f"mismatch in {label}: diff={diff:.3e} > tol={TOL:.1e}"
            )
        self.checks += 1
        if diff > self.max_err:
            self.max_err = diff

    def equal_int(self, raw: str, want: int, label: str) -> None:
        val = _parse_int(raw, label)
        expected = int(want)
        if val != expected:
            raise VerificationError(
                f"count mismatch in {label}: got={val} want={expected}"
            )
        self.checks += 1


def _read_csv(
    path: Path,
    required_cols: Sequence[str],
    label: str,
) -> List[Dict[str, str]]:
    if not path.is_file():
        raise VerificationError(f"missing file {label}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            raw_rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise VerificationError(
            f"cannot read {label} ({type(exc).__name__})"
        ) from None
    if not header or len(set(header)) != len(header):
        raise VerificationError(f"empty or duplicate header in {label}")
    missing = [col for col in required_cols if col not in header]
    if missing:
        raise VerificationError(f"missing columns in {label}: {','.join(missing)}")
    width = len(header)
    rows: List[Dict[str, str]] = []
    for idx, values in enumerate(raw_rows, start=2):
        if len(values) != width:
            raise VerificationError(f"column count mismatch in {label} row {idx}")
        rows.append(dict(zip(header, values)))
    return rows


def _index_rows(
    rows: Sequence[Dict[str, str]],
    is_points: bool,
) -> Dict[Tuple[str, str], Dict[str, str]]:
    if is_points:
        label = "<root>/state/points.csv"
        expected_a = {src for src, _ in SOURCES}
        expected_b = set(BAND_MAP)
        key_a = "source"
        key_b = "band"
    else:
        label = "<root>/state/stability.csv"
        expected_a = set(BAND_MAP)
        expected_b = set(STABILITY_METRICS)
        key_a = "band"
        key_b = "metric"

    indexed: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in rows:
        val_a = row[key_a]
        val_b = row[key_b]
        if val_a not in expected_a or val_b not in expected_b:
            raise VerificationError(f"unknown {key_a}/{key_b} in {label}")
        row_label = f"{label}:{val_a}:{val_b}"
        if is_points:
            start = _parse_int(row["lead_start"], f"{row_label}:lead_start")
            stop = _parse_int(row["lead_end"], f"{row_label}:lead_end")
            if not (LEAD_MIN <= start <= stop <= LEAD_MAX):
                raise VerificationError(f"lead range mismatch in {row_label}")
            if (start, stop) != BAND_MAP[val_b]:
                raise VerificationError(f"lead range mismatch in {row_label}")
        if (val_a, val_b) in indexed:
            raise VerificationError(f"duplicate row in {row_label}")
        indexed[(val_a, val_b)] = row

    expected_keys = {(val_a, val_b) for val_a in expected_a for val_b in expected_b}
    if set(indexed) != expected_keys:
        raise VerificationError(
            f"missing expected ({key_a}, {key_b}) rows in {label}"
        )
    return indexed


def _build_weights(np_mod: Any, n_years: int) -> Any:
    n_jack = n_years - BLOCK_LEN + 1
    n_blocks = (n_years + BLOCK_LEN - 1) // BLOCK_LEN
    rem = n_years - (n_blocks - 1) * BLOCK_LEN
    rng = np_mod.random.default_rng(RNG_SEED)
    draws = rng.integers(0, n_years, size=(N_BOOT, n_blocks))
    counts = np_mod.zeros((1 + N_BOOT + n_jack, n_years), dtype=np_mod.int64)
    counts[0] = 1
    for k in range(n_years):
        full = sum(
            (draws[:, : n_blocks - 1] == (k - q) % n_years).sum(axis=1)
            for q in range(BLOCK_LEN)
        )
        tail = sum(
            (draws[:, n_blocks - 1] == (k - q) % n_years).astype(np_mod.int64)
            for q in range(rem)
        )
        counts[1 : 1 + N_BOOT, k] = full + tail
    for i in range(n_jack):
        counts[1 + N_BOOT + i] = 1
        counts[1 + N_BOOT + i, i : i + BLOCK_LEN] = 0

    valid_sums = (
        int(counts[0].sum()) == n_years
        and bool((counts[1 : 1 + N_BOOT].sum(axis=1) == n_years).all())
        and bool((counts[1 + N_BOOT :].sum(axis=1) == n_years - BLOCK_LEN).all())
        and bool((counts >= 0).all())
    )
    if not valid_sums:
        raise VerificationError("resampling weight sum invariant violated")
    return counts


def _load_predictions(np_mod: Any, path: Path) -> Tuple[Any, Any]:
    label = "<root>/eval/predictions.npz"
    if not path.is_file():
        raise VerificationError(f"missing file {label}")
    try:
        npz = np_mod.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise VerificationError(
            f"cannot read {label} ({type(exc).__name__})"
        ) from None
    try:
        if not hasattr(npz, "files") or "B" not in npz.files or "truth" not in npz.files:
            raise VerificationError(f"missing required keys ('B', 'truth') in {label}")
        raw_b = npz["B"]
        raw_truth = npz["truth"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise VerificationError(
            f"cannot extract arrays from {label} ({type(exc).__name__})"
        ) from None
    finally:
        if hasattr(npz, "close"):
            npz.close()

    expected_truth_shape = (N_YEARS_GODAS, N_SEASONS, N_LEADS)
    if raw_truth.dtype.kind not in ("f", "i", "u") or raw_truth.shape != expected_truth_shape:
        raise VerificationError(f"invalid truth dtype or shape in {label}")
    expected_b_shape = (N_SEEDS, N_YEARS_GODAS, N_SEASONS, N_LEADS)
    if raw_b.dtype.kind not in ("f", "i", "u") or raw_b.shape != expected_b_shape:
        raise VerificationError(f"invalid B dtype or shape in {label}")

    obs = raw_truth.astype(np_mod.float64)
    b_seeds = raw_b.astype(np_mod.float64)
    b_mean = b_seeds.mean(axis=0)
    all_finite = (
        bool(np_mod.isfinite(obs).all())
        and bool(np_mod.isfinite(b_seeds).all())
        and bool(np_mod.isfinite(b_mean).all())
    )
    if not all_finite:
        raise VerificationError(f"non-finite values in {label}")
    return b_mean, obs


def _compute_proxies(
    np_mod: Any,
    ar: Any,
    source: str,
    n_years: int,
) -> Tuple[Any, Any]:
    label = f"<data>/{source}"
    required_attrs = ("lat", "lon", "fields", "wet", "labels")
    if not all(hasattr(ar, attr) for attr in required_attrs):
        raise VerificationError(f"invalid archive object for {label}")
    if getattr(ar, "name", None) not in (None, source):
        raise VerificationError(f"invalid archive object for {label}")

    lat = np_mod.asarray(ar.lat)
    lon = np_mod.asarray(ar.lon)
    fields = np_mod.asarray(ar.fields)
    wet = np_mod.asarray(ar.wet)
    labels = np_mod.asarray(ar.labels)

    if lat.ndim != 1 or lon.ndim != 1:
        raise VerificationError(f"invalid archive arrays in {label}")
    if lat.shape[0] < 1 or lon.shape[0] < 1:
        raise VerificationError(f"invalid archive arrays in {label}")
    if lat.dtype.kind not in ("f", "i", "u") or lon.dtype.kind not in ("f", "i", "u"):
        raise VerificationError(f"invalid archive arrays in {label}")
    if not (bool(np_mod.isfinite(lat).all()) and bool(np_mod.isfinite(lon).all())):
        raise VerificationError(f"invalid archive arrays in {label}")

    grid = (int(lat.shape[0]), int(lon.shape[0]))
    min_months = 12 * (n_years + 2) + 23
    valid_fields = (
        fields.ndim == 5
        and fields.shape[0] >= 1
        and fields.shape[1] >= min_months
        and fields.shape[2] >= 2
        and fields.shape[3:] == grid
        and fields.dtype.kind in ("f", "i", "u")
    )
    valid_wet = (
        wet.ndim == 4
        and wet.shape[0] >= 1
        and wet.shape[1] >= 2
        and wet.shape[2:] == grid
        and wet.dtype == np_mod.bool_
    )
    valid_labels = (
        labels.ndim == 3
        and labels.shape[0] >= 1
        and labels.shape[1] >= n_years + 2
        and labels.shape[2] == N_SEASONS
        and labels.dtype.kind in ("f", "i", "u")
    )
    if not (valid_fields and valid_wet and valid_labels):
        raise VerificationError(f"invalid archive arrays in {label}")
    if not bool(np_mod.isfinite(labels[0, 2 : n_years + 2, :]).all()):
        raise VerificationError(f"invalid archive arrays in {label}")

    proxies: List[Any] = []
    for ch, west, east in ((0, 190, 240), (1, 120, 280)):
        mask = (
            (np_mod.abs(lat[:, None]) <= 5)
            & ((lon % 360) >= west)
            & ((lon % 360) <= east)
            & wet[0, ch]
        )
        if not bool(mask.any()):
            raise VerificationError(
                f"invalid mask, weights, or fields in {label} channel {ch}"
            )
        cos_lat = np_mod.cos(lat[:, None].astype(np_mod.float64) * np_mod.pi / 180.0)
        weights = np_mod.broadcast_to(cos_lat, mask.shape)[mask]
        vals = fields[0, :, ch][:, mask].astype(np_mod.float64)
        valid_vals = (
            bool(np_mod.isfinite(weights).all())
            and float(weights.sum()) > 0.0
            and bool(np_mod.isfinite(vals).all())
        )
        if not valid_vals:
            raise VerificationError(
                f"invalid mask, weights, or fields in {label} channel {ch}"
            )
        vec = (
            np_mod.average(vals, axis=1, weights=weights)
            .astype(np_mod.float32)
            .astype(np_mod.float64)
        )
        if not bool(np_mod.isfinite(vec).all()):
            raise VerificationError(
                f"non-finite proxy values in {label} channel {ch}"
            )
        proxies.append(vec)
    return proxies[0], proxies[1]


def _compute_pair_arrays(
    np_mod: Any,
    source: str,
    n_years: int,
    p_s0: Any,
    p_h: Any,
    labels: Any,
    wts: Any,
    b_mean: Any,
    obs: Any,
) -> Tuple[Any, Any, Any]:
    yr = np_mod.arange(n_years) + 2
    n_resamples = int(wts.shape[0])
    arr = np_mod.zeros((n_resamples, N_SEASONS, N_LEADS, 2, 4), dtype=np_mod.float64)
    included = np_mod.ones((n_resamples, N_SEASONS, N_LEADS), dtype=bool)
    npairs = np_mod.zeros((N_SEASONS, N_LEADS, 2), dtype=np_mod.int64)
    for s in range(N_SEASONS):
        for j in range(N_LEADS):
            t_idx = 24 + 12 * yr + s - 1 - j
            s_vec = p_s0[t_idx]
            h_vec = p_h[t_idx]
            y_vec = labels[0, yr, s].astype(np_mod.float64)
            if source == "GODAS" and not np_mod.array_equal(y_vec, obs[:, s, j]):
                raise VerificationError(
                    "GODAS archive labels mismatch <root>/eval/predictions.npz truth"
                )
            fourth = b_mean[:, s, j] if source == "GODAS" else y_vec
            mat = np_mod.stack([s_vec, h_vec, y_vec, fourth], axis=1)
            qual = (
                (np_mod.abs(s_vec[:, None] - s_vec[None, :]) <= 0.25)
                & (h_vec[:, None] - h_vec[None, :] >= 0.2)
            )
            for u, keep in enumerate((s_vec >= 0.5, s_vec <= -0.5)):
                i, k = np_mod.where(qual & keep[:, None] & keep[None, :])
                npairs[s, j, u] = len(i)
                wm = wts[:, i] * wts[:, k]
                wm_sum = wm.sum(axis=1)
                included[:, s, j] &= wm_sum > 0
                num = wm.astype(np_mod.float64) @ (mat[i] - mat[k])
                arr[:, s, j, u] = num / np_mod.maximum(1, wm_sum[:, None])
    if not bool(np_mod.isfinite(arr).all()):
        raise VerificationError(f"non-finite pair differences for {source}")
    return arr, included, npairs


def _verify_source(
    np_mod: Any,
    source: str,
    arr: Any,
    included: Any,
    npairs: Any,
    pts_idx: Dict[Tuple[str, str], Dict[str, str]],
    stab_idx: Dict[Tuple[str, str], Dict[str, str]],
    tracker: _Tracker,
) -> None:
    is_godas = source == "GODAS"
    for band, start, stop in EXPECTED_BANDS:
        row = pts_idx[(source, band)]
        lbl = f"<root>/state/points.csv:{source}:{band}"
        sl = slice(start - LEAD_MIN, stop - LEAD_MIN + 1)
        n_cells_total = N_SEASONS * (stop - start + 1)
        both = included[:, :, sl]
        ns = both.sum(axis=(1, 2))
        if int(ns[0]) <= 0:
            raise VerificationError(f"no common cells in {lbl}")
        tracker.equal_int(row["n_cells_total"], n_cells_total, f"{lbl}:n_cells_total")
        tracker.equal_int(row["n_common_cells"], int(ns[0]), f"{lbl}:n_common_cells")

        weighted = (arr[:, :, sl] * both[:, :, :, None, None]).sum(axis=(1, 2))
        bystate = weighted / np_mod.maximum(ns, 1)[:, None, None]
        fmap: Dict[str, Any] = {}
        for u, tag in enumerate(("warm", "cold")):
            n_state_cells = int(np_mod.count_nonzero(npairs[:, sl, u]))
            n_state_pairs = int(npairs[:, sl, u][both[0]].sum())
            tracker.equal_int(row[f"n_{tag}_cells"], n_state_cells, f"{lbl}:n_{tag}_cells")
            tracker.equal_int(row[f"n_{tag}_pairs"], n_state_pairs, f"{lbl}:n_{tag}_pairs")
            for v_idx, key in enumerate(("s0", "h", "truth", "b")):
                if key == "b" and not is_godas:
                    continue
                fmap[f"{tag}_{key}"] = bystate[:, u, v_idx]
                if u:
                    fmap[f"cmw_{key}"] = bystate[:, 1, v_idx] - bystate[:, 0, v_idx]

        if is_godas:
            fmap["cmw_b_minus_truth"] = fmap["cmw_b"] - fmap["cmw_truth"]
        else:
            for col in MODEL_COLS:
                if row[col] != "":
                    raise VerificationError(
                        f"expected empty model column in {lbl}:{col}"
                    )
                tracker.checks += 1
        for col, vec in fmap.items():
            tracker.close(row[col], float(vec[0]), f"{lbl}:{col}")
        if not is_godas:
            continue

        ns_boot = ns[1 : 1 + N_BOOT]
        ns_jack = ns[1 + N_BOOT :]
        b_valid = ns_boot > 0
        j_valid = ns_jack > 0
        if int(b_valid.sum()) == 0 or int(j_valid.sum()) == 0:
            raise VerificationError(
                f"no valid resamples for <root>/state/stability.csv:{band}"
            )
        ns_boot_f = ns_boot.astype(np_mod.float64)
        bc_p025 = float(np_mod.percentile(ns_boot_f, 2.5))
        bc_p50 = float(np_mod.median(ns_boot))
        bc_p975 = float(np_mod.percentile(ns_boot_f, 97.5))
        for metric in STABILITY_METRICS:
            srow = stab_idx[(band, metric)]
            slbl = f"<root>/state/stability.csv:{band}:{metric}"
            vec = fmap[metric]
            boot = vec[1 : 1 + N_BOOT][b_valid]
            jack = vec[1 + N_BOOT :][j_valid]
            int_checks = (
                ("boot_n_total", N_BOOT),
                ("boot_n_valid", len(boot)),
                ("n_cells_total", n_cells_total),
                ("point_common_cells", int(ns[0])),
                ("boot_cells_min", int(ns_boot.min())),
                ("boot_cells_max", int(ns_boot.max())),
                ("l3o_n_total", int(ns_jack.shape[0])),
                ("l3o_n_valid", len(jack)),
                ("l3o_cells_min", int(ns_jack.min())),
                ("l3o_cells_max", int(ns_jack.max())),
            )
            for col, want in int_checks:
                tracker.equal_int(srow[col], want, f"{slbl}:{col}")
            float_checks = (
                ("point", float(vec[0])),
                ("boot_p025", float(np_mod.percentile(boot, 2.5))),
                ("boot_p975", float(np_mod.percentile(boot, 97.5))),
                ("boot_cells_p025", bc_p025),
                ("boot_cells_p50", bc_p50),
                ("boot_cells_p975", bc_p975),
                ("l3o_min", float(jack.min())),
                ("l3o_max", float(jack.max())),
            )
            for col, want in float_checks:
                tracker.close(srow[col], want, f"{slbl}:{col}")


def _sanitize_msg(msg: str, root: Path, data: Path) -> str:
    tokens: List[Tuple[str, str]] = []
    for path_obj, tag in ((root, "<root>"), (data, "<data>")):
        candidates = {str(path_obj)}
        try:
            candidates.add(str(path_obj.resolve()))
        except OSError:
            pass
        for raw in candidates:
            if raw and ("/" in raw or "\\" in raw or len(raw) >= 8):
                tokens.append((raw, tag))
                alt = raw.replace("\\", "/")
                if alt != raw:
                    tokens.append((alt, tag))
    for raw, tag in sorted(set(tokens), key=lambda item: len(item[0]), reverse=True):
        msg = msg.replace(raw, tag)
    return msg


def verify_replay(root: Path, data: Path) -> Tuple[int, float, Dict[str, int]]:
    """Independently replay and verify GODAS/SODA state-pair CSV outputs read-only."""
    try:
        import numpy as np_mod
        from ocean.data import load_archive
    except ImportError as exc:
        raise VerificationError(
            f"missing runtime dependency ({type(exc).__name__})"
        ) from None

    root_dir = Path(root)
    data_dir = Path(data)
    if not root_dir.is_dir():
        raise VerificationError("missing directory <root>")
    if not data_dir.is_dir():
        raise VerificationError("missing directory <data>")

    points_raw = _read_csv(
        root_dir / "state" / "points.csv",
        POINTS_COLS,
        "<root>/state/points.csv",
    )
    stability_raw = _read_csv(
        root_dir / "state" / "stability.csv",
        STABILITY_COLS,
        "<root>/state/stability.csv",
    )
    pts_idx = _index_rows(points_raw, is_points=True)
    stab_idx = _index_rows(stability_raw, is_points=False)
    b_mean, obs = _load_predictions(np_mod, root_dir / "eval" / "predictions.npz")
    godas_wts = _build_weights(np_mod, N_YEARS_GODAS)

    tracker = _Tracker()
    per_source: Dict[str, int] = {}
    for source, n_years in SOURCES:
        try:
            ar = load_archive(data_dir, source)
        except (OSError, ValueError, TypeError, KeyError, EOFError) as exc:
            raise VerificationError(
                f"failed to load archive <data>/{source} ({type(exc).__name__})"
            ) from None
        p_s0, p_h = _compute_proxies(np_mod, ar, source, n_years)
        if source == "GODAS":
            wts = godas_wts
        else:
            wts = np_mod.ones((1, n_years), dtype=np_mod.int64)
        before = tracker.checks
        arr, included, npairs = _compute_pair_arrays(
            np_mod,
            source,
            n_years,
            p_s0,
            p_h,
            np_mod.asarray(ar.labels),
            wts,
            b_mean,
            obs,
        )
        _verify_source(
            np_mod,
            source,
            arr,
            included,
            npairs,
            pts_idx,
            stab_idx,
            tracker,
        )
        per_source[source] = tracker.checks - before
        del arr
    return tracker.checks, tracker.max_err, per_source


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m validation.replay_ocean_states`."""
    parser = argparse.ArgumentParser(
        prog="python -B -m validation.replay_ocean_states",
        description="Read-only ocean state-pair verifier.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Run directory containing eval/ and state/.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Archive directory containing GODAS and SODA.",
    )
    args = parser.parse_args(argv)
    try:
        n_checks, max_err, per_source = verify_replay(args.root, args.data)
    except VerificationError as exc:
        safe_msg = _sanitize_msg(str(exc), args.root, args.data)
        print(f"replay_ocean_states error: {safe_msg}", file=sys.stderr)
        return 1
    except (OSError, KeyError, ValueError, TypeError, EOFError) as exc:
        print(
            f"replay_ocean_states error: unexpected {type(exc).__name__}",
            file=sys.stderr,
        )
        return 1
    summary = " ".join(f"{src}={cnt}" for src, cnt in per_source.items())
    print(
        f"Independent ocean state replay PASS checks={n_checks} "
        f"max_err={max_err:.3e} ({summary})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "TOL",
    "RNG_SEED",
    "N_BOOT",
    "BLOCK_LEN",
    "N_SEEDS",
    "N_YEARS_GODAS",
    "SOURCES",
    "EXPECTED_BANDS",
    "STABILITY_METRICS",
    "POINTS_COLS",
    "STABILITY_COLS",
    "VerificationError",
    "verify_replay",
    "main",
]
