"""Phase-0 read-only ocean input and windowing contract verification.

Verifies archived CMIP5, SODA, and GODAS NetCDF inputs and seasonal labels via
chunked SciPy mmap reads, enforces strict member isolation (zero cross-member
stitching or overlap comparisons), validates causal multi-window index math for
W in {3, 6, 12, 24} across leads L=2..23 and seasons k=0..11 on the common
row grid r in [2, N), and checks development fold temporal separation (including
the legacy SODA 74/77 guard against W=24 leakage).

Design invariants:
- Python 3.9 compatible; top-level imports use only the Python standard library.
- numpy and scipy.io.netcdf_file are imported lazily inside archive-reading
  functions only; torch, models, and indices are never imported.
- Read-only on --data; never scans --data, never accesses 2018+ target data,
  never trains models, and never writes raw fields, annual series, or paths.
- Refuses to overwrite an existing --out path/symlink or write under results/.
- Archived NetCDF label variable "pr" is the 3-month Nino3.4 target label,
  NOT precipitation.
"""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "phase0_windows_v1"
SCOPE = "phase0_ocean_input_windows_partial"

RECORD_MONTHS = 36
OVERLAP_MONTHS = 24
STRIDE_MONTHS = 12
N_SEASONS = 12
N_LAT = 24
N_LON = 72
LEADS: Tuple[int, ...] = tuple(range(2, 24))
SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
WINDOW_LENGTHS: Tuple[int, ...] = (3, 6, 12, 24)
COMMON_ROW_START = 2
MAX_ABS = 100.0
CHUNK_ROWS = 32

SOURCE_ORDER: Tuple[str, ...] = ("CMIP5", "SODA", "GODAS")
SOURCES: Dict[str, Dict[str, Any]] = {
    "CMIP5": {
        "input": "CMIP5.input.36mon.1861_2001.nc",
        "label": "CMIP5.label.12mon.1863_2003.nc",
        "channels": ("sst1", "t300"),
        "label_var": "pr",
        "rows": 2961,
        "segment": 141,
        "role": "constructible_superset",
    },
    "SODA": {
        "input": "SODA.input.36mon.1871_1970.nc",
        "label": "SODA.label.12mon.1873_1972.nc",
        "channels": ("sst", "t300"),
        "label_var": "pr",
        "rows": 100,
        "segment": 100,
        "role": "constructible_superset",
    },
    "GODAS": {
        "input": "GODAS.input.36mon.1980_2015.nc",
        "label": "GODAS.label.12mn_3mv.1982_2017.nc",
        "channels": ("sst", "t300"),
        "label_var": "pr",
        "rows": 36,
        "segment": 36,
        "role": "used_hindcast_eval",
    },
}

DEV_FOLDS: Tuple[Tuple[str, str, int, int, int, int], ...] = (
    ("SODA_fold1", "SODA", 2, 36, 40, 60),
    ("SODA_fold2", "SODA", 2, 56, 60, 80),
    ("SODA_fold3", "SODA", 2, 76, 80, 100),
    ("TCMIP_dev", "CMIP5", 2, 110, 114, 141),
)
LEGACY_SODA_FOLD: Tuple[str, str, int, int, int, int] = (
    "SODA_legacy_74_77", "SODA", 2, 74, 77, 100,
)
LEGACY_SODA_SEGMENT_ROWS = 100

SOURCES_CSV_FIELDS: Tuple[str, ...] = (
    "source",
    "role",
    "input_file",
    "label_file",
    "sst_var",
    "t300_var",
    "label_var",
    "label_semantic",
    "rows",
    "n_members",
    "segment_rows",
    "member_months",
    "common_row_start",
    "common_rows_per_member",
    "common_pairs_per_member",
    "common_total_pairs",
    "input_axes_ok",
    "input_shape_ok",
    "input_values_ok",
    "overlap_checked_pairs",
    "overlap_mismatch_count",
    "overlap_ok",
    "cross_row_runtime_ok",
    "label_axes_ok",
    "label_shape_ok",
    "label_values_ok",
    "common_parity_ok",
    "status",
)

WINDOWS_CSV_FIELDS: Tuple[str, ...] = (
    "source",
    "window_length",
    "lead",
    "k",
    "season",
    "n_members",
    "segment_rows",
    "common_row_start",
    "common_row_stop",
    "rows_per_member",
    "total_samples",
    "first_start_in",
    "first_last_in",
    "last_start_in",
    "last_last_in",
    "first_target_start",
    "first_target_end",
    "last_target_start",
    "last_target_end",
    "requires_cross_row",
    "row_lookback",
    "slice_start",
    "slice_stop",
    "tail_beyond_input_months",
    "non_negative_ok",
    "causal_ok",
    "member_isolated_ok",
)

_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|~[\\/])[^\s'\"<>|,;)]+"
    r"|(?<![A-Za-z0-9_.:])/(?:[^\s/'\"<>|,;)]+/)+[^\s/'\"<>|,;)]*"
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _require_plain_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s must be a plain int, got %r" % (name, value))
    return value


def sanitize_message(text: str, limit: int = 240) -> str:
    cleaned = _PATH_RE.sub("<path>", str(text))
    return " ".join(cleaned.split())[:limit]


def validate_out_dir(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    raw = Path(out_dir).expanduser()
    resolved = raw.resolve()
    archive = (Path(repo_root) / "results").resolve()
    _req(
        resolved != archive and archive not in resolved.parents,
        "refusing to write inside results/ archive",
    )
    _req(
        not raw.is_symlink() and not raw.exists() and not resolved.exists(),
        "--out already exists or is a symlink; refusing to overwrite",
    )
    return resolved


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / (".%s.tmp" % path.name)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    atomic_write_text(path, text)


def atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    atomic_write_text(path, buf.getvalue())


def _validate_filename(name: Any, label: str) -> str:
    _req(isinstance(name, str) and len(name) > 0, "invalid %s filename" % label)
    _req(
        "/" not in name and "\\" not in name and name not in (".", "..") and Path(name).name == name,
        "%s filename must be a plain basename" % label,
    )
    return name


def _validate_source_spec(source: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    _req(isinstance(spec, Mapping), "invalid source spec for %s" % source)
    for key in ("input", "label", "channels", "label_var", "rows", "segment", "role"):
        _req(key in spec, "source %s missing key %s" % (source, key))

    input_name = _validate_filename(spec["input"], "%s input" % source)
    label_name = _validate_filename(spec["label"], "%s label" % source)
    rows = _require_plain_int("%s.rows" % source, spec["rows"])
    segment = _require_plain_int("%s.segment" % source, spec["segment"])
    _req(
        rows >= 1 and segment >= COMMON_ROW_START + 1 and rows % segment == 0,
        "invalid row/segment layout for %s" % source,
    )

    channels = spec["channels"]
    _req(
        not isinstance(channels, (str, bytes))
        and isinstance(channels, Sequence)
        and len(channels) == 2
        and all(isinstance(ch, str) and len(ch) > 0 for ch in channels),
        "source %s must declare exactly 2 channel names" % source,
    )
    label_var = spec["label_var"]
    _req(
        isinstance(label_var, str) and label_var == "pr",
        "source %s label_var must be 'pr' (archived Nino3.4 label)" % source,
    )
    role = spec["role"]
    _req(isinstance(role, str) and len(role) > 0, "invalid role for %s" % source)

    n_members = rows // segment
    return {
        "source": source,
        "input": input_name,
        "label": label_name,
        "channels": (str(channels[0]), str(channels[1])),
        "label_var": label_var,
        "rows": rows,
        "segment": segment,
        "n_members": n_members,
        "member_months": STRIDE_MONTHS * segment + OVERLAP_MONTHS,
        "role": role,
    }


def window_spec(
    r: int,
    k: int,
    lead: int,
    window_length: int,
    n_rows: int,
) -> Dict[str, Any]:
    """Compute and validate a causal single-member ocean input window."""
    r = _require_plain_int("r", r)
    k = _require_plain_int("k", k)
    lead = _require_plain_int("lead", lead)
    window_length = _require_plain_int("window_length", window_length)
    n_rows = _require_plain_int("n_rows", n_rows)

    _req(n_rows >= 1, "n_rows must be >= 1")
    _req(0 <= r < n_rows, "r out of range [0, %d): %d" % (n_rows, r))
    _req(0 <= k < N_SEASONS, "k out of range [0, 11]: %d" % k)
    _req(LEADS[0] <= lead <= LEADS[-1], "lead out of range [2, 23]: %d" % lead)
    _req(
        window_length in WINDOW_LENGTHS,
        "window_length must be in %r, got %d" % (WINDOW_LENGTHS, window_length),
    )

    t = OVERLAP_MONTHS + STRIDE_MONTHS * r + k
    target_center = t + 1
    target_end = t + 2
    last_in = target_center - lead
    start_in = t + 2 - lead - window_length
    member_months = STRIDE_MONTHS * n_rows + OVERLAP_MONTHS

    _req(
        start_in >= 0,
        "negative input month index start_in=%d (r=%d, k=%d, lead=%d, W=%d)"
        % (start_in, r, k, lead, window_length),
    )
    _req(
        last_in < member_months,
        "input month index last_in=%d >= member_months=%d" % (last_in, member_months),
    )
    _req(
        last_in < t,
        "non-causal input last_in=%d >= target_start=%d" % (last_in, t),
    )
    _req(
        target_center - last_in == lead and last_in - start_in + 1 == window_length,
        "window calendar invariant failed",
    )

    local_start = start_in - STRIDE_MONTHS * r
    local_stop = local_start + window_length
    requires_cross_row = local_start < 0
    source_row = (start_in // STRIDE_MONTHS) if requires_cross_row else r
    row_lookback = r - source_row
    slice_start = start_in - STRIDE_MONTHS * source_row
    slice_stop = slice_start + window_length

    _req(
        0 <= source_row <= r < n_rows,
        "source_row=%d outside [0, %d]" % (source_row, r),
    )
    _req(
        row_lookback in (0, 1, 2),
        "unexpected row_lookback=%d" % row_lookback,
    )
    _req(
        0 <= slice_start < slice_stop <= RECORD_MONTHS,
        "invalid record slice [%d, %d)" % (slice_start, slice_stop),
    )
    _req(
        STRIDE_MONTHS * source_row + slice_start == start_in
        and STRIDE_MONTHS * source_row + slice_stop - 1 == last_in,
        "source_row slice mismatch against member timeline",
    )

    target_beyond_input_months = max(0, target_end - (member_months - 1))

    return {
        "r": r,
        "k": k,
        "season": SEASONS[k],
        "lead": lead,
        "window_length": window_length,
        "n_rows": n_rows,
        "member_months": member_months,
        "target_start": t,
        "target_center": target_center,
        "target_end": target_end,
        "start_in": start_in,
        "last_in": last_in,
        "local_start": local_start,
        "local_stop": local_stop,
        "requires_cross_row": requires_cross_row,
        "source_row": source_row,
        "row_lookback": row_lookback,
        "slice_start": slice_start,
        "slice_stop": slice_stop,
        "target_beyond_input_months": target_beyond_input_months,
    }


def resolve_member_window(
    member_idx: int,
    r: int,
    k: int,
    lead: int,
    window_length: int,
    n_members: int,
    segment_rows: int,
) -> Dict[str, Any]:
    """Resolve a member-local window to global NetCDF rows without crossing members."""
    member_idx = _require_plain_int("member_idx", member_idx)
    n_members = _require_plain_int("n_members", n_members)
    segment_rows = _require_plain_int("segment_rows", segment_rows)

    _req(n_members >= 1, "n_members must be >= 1")
    _req(segment_rows >= 1, "segment_rows must be >= 1")
    _req(
        0 <= member_idx < n_members,
        "member_idx out of range [0, %d): %d" % (n_members, member_idx),
    )

    spec = window_spec(r, k, lead, window_length, segment_rows)
    member_row_start = member_idx * segment_rows
    member_row_stop = (member_idx + 1) * segment_rows
    global_input_row = member_row_start + spec["source_row"]
    global_label_row = member_row_start + r

    _req(
        member_row_start <= global_input_row < member_row_stop,
        "global_input_row=%d crosses member %d bounds [%d, %d)"
        % (global_input_row, member_idx, member_row_start, member_row_stop),
    )
    _req(
        member_row_start <= global_label_row < member_row_stop,
        "global_label_row=%d crosses member %d bounds [%d, %d)"
        % (global_label_row, member_idx, member_row_start, member_row_stop),
    )
    _req(
        global_input_row // segment_rows == member_idx
        and global_label_row // segment_rows == member_idx,
        "member isolation invariant failed",
    )

    resolved = dict(spec)
    resolved.update(
        {
            "member_idx": member_idx,
            "n_members": n_members,
            "segment_rows": segment_rows,
            "member_row_start": member_row_start,
            "member_row_stop": member_row_stop,
            "global_input_row": global_input_row,
            "global_label_row": global_label_row,
        }
    )
    return resolved


def evaluate_fold_safety(
    fold_name: str,
    source: str,
    train_start: int,
    train_end: int,
    val_start: int,
    val_end: int,
    segment_rows: int,
    window_lengths: Sequence[int] = WINDOW_LENGTHS,
) -> Dict[str, Any]:
    """Check strict temporal separation between training targets and validation inputs."""
    train_start = _require_plain_int("train_start", train_start)
    train_end = _require_plain_int("train_end", train_end)
    val_start = _require_plain_int("val_start", val_start)
    val_end = _require_plain_int("val_end", val_end)
    segment_rows = _require_plain_int("segment_rows", segment_rows)

    _req(
        COMMON_ROW_START <= train_start < train_end < val_start < val_end <= segment_rows,
        "invalid fold row bounds for %s: [%d,%d) vs [%d,%d) in N=%d"
        % (fold_name, train_start, train_end, val_start, val_end, segment_rows),
    )

    train_max_target_month = STRIDE_MONTHS * train_end + 25
    by_window: Dict[str, Dict[str, Any]] = {}
    all_safe = True

    for w in window_lengths:
        w_int = _require_plain_int("window_length", w)
        _req(w_int in WINDOW_LENGTHS, "invalid window_length %d" % w_int)
        val_min_input_month = STRIDE_MONTHS * val_start + 3 - w_int

        # Cross-check closed-form bounds directly against window_spec endpoints.
        last_train_spec = window_spec(train_end - 1, N_SEASONS - 1, LEADS[0], w_int, segment_rows)
        first_val_spec = window_spec(val_start, 0, LEADS[-1], w_int, segment_rows)
        _req(
            last_train_spec["target_end"] == train_max_target_month
            and first_val_spec["start_in"] == val_min_input_month,
            "fold bound formula mismatch against window_spec",
        )

        margin = val_min_input_month - train_max_target_month
        is_safe = train_max_target_month < val_min_input_month
        if not is_safe:
            all_safe = False
        by_window[str(w_int)] = {
            "window_length": w_int,
            "train_max_target_month": train_max_target_month,
            "val_min_input_month": val_min_input_month,
            "margin_months": margin,
            "overlap_months": max(0, 1 - margin),
            "safe": is_safe,
        }

    return {
        "name": fold_name,
        "source": source,
        "segment_rows": segment_rows,
        "train_rows": [train_start, train_end],
        "val_rows": [val_start, val_end],
        "gap_rows": val_start - train_end,
        "n_train_rows": train_end - train_start,
        "n_val_rows": val_end - val_start,
        "all_windows_safe": all_safe,
        "by_window": by_window,
    }


def check_legacy_74_77_guard(segment_rows: int = LEGACY_SODA_SEGMENT_ROWS) -> Dict[str, Any]:
    """Confirm historical SODA 74/77 fails W=24 (913 >= 903, margin -10, overlap 11)."""
    name, source, tr0, tr1, va0, va1 = LEGACY_SODA_FOLD
    result = evaluate_fold_safety(name, source, tr0, tr1, va0, va1, segment_rows)
    w3 = result["by_window"]["3"]
    w6 = result["by_window"]["6"]
    w12 = result["by_window"]["12"]
    w24 = result["by_window"]["24"]
    guard_confirmed = (
        bool(w3["safe"])
        and bool(w6["safe"])
        and bool(w12["safe"])
        and (not bool(w24["safe"]))
        and w24["train_max_target_month"] == 913
        and w24["val_min_input_month"] == 903
        and w24["margin_months"] == -10
        and w24["overlap_months"] == 11
    )
    result["guard_confirmed"] = guard_confirmed
    result["reason"] = (
        "historical SODA 74/77 overlaps by 11 months for W=24 "
        "(train_max_target=913 >= val_min_input=903) and must not be reused for W=24"
    )
    return result


def check_dev_folds(
    source_segments: Mapping[str, int],
    folds: Optional[Sequence[Tuple[str, str, int, int, int, int]]] = None,
) -> Dict[str, Any]:
    """Verify all structured development folds and the legacy SODA 74/77 guard."""
    active_folds = DEV_FOLDS if folds is None else folds
    fold_results: List[Dict[str, Any]] = []
    for name, source, tr0, tr1, va0, va1 in active_folds:
        _req(source in source_segments, "fold %s references unknown source %s" % (name, source))
        fold_results.append(
            evaluate_fold_safety(name, source, tr0, tr1, va0, va1, source_segments[source])
        )
    legacy_guard = check_legacy_74_77_guard(LEGACY_SODA_SEGMENT_ROWS)
    return {
        "all_dev_folds_safe": all(item["all_windows_safe"] for item in fold_results),
        "folds": fold_results,
        "legacy_74_77_guard": legacy_guard,
    }


def build_common_window_table(
    source_specs: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Verify common r in [2, N) parity across W={3,6,12,24} and build windows.csv rows."""
    window_rows: List[Dict[str, Any]] = []
    common_by_source: Dict[str, Dict[str, Any]] = {}
    lookback_counts: Dict[str, Dict[str, int]] = {
        str(w): {"lookback_0": 0, "lookback_1": 0, "lookback_2": 0, "requires_cross_row": 0, "max_lookback": 0}
        for w in WINDOW_LENGTHS
    }
    lookback_recorded = False

    for source in SOURCE_ORDER:
        meta = source_specs[source]
        n_members = int(meta["n_members"])
        segment = int(meta["segment"])
        r_first = COMMON_ROW_START
        r_last = segment - 1
        rows_per_member = segment - COMMON_ROW_START
        expected_pairs_per_member = len(LEADS) * N_SEASONS * rows_per_member
        expected_total_pairs = n_members * expected_pairs_per_member

        target_signatures: Dict[int, List[Tuple[int, int, int, int, int, int]]] = {}
        pairs_by_window: Dict[str, int] = {}

        for w in WINDOW_LENGTHS:
            sig: List[Tuple[int, int, int, int, int, int]] = []
            w_total_pairs = 0
            for lead in LEADS:
                for k in range(N_SEASONS):
                    spec_first = resolve_member_window(0, r_first, k, lead, w, n_members, segment)
                    spec_last = resolve_member_window(
                        n_members - 1, r_last, k, lead, w, n_members, segment
                    )
                    _req(
                        spec_first["requires_cross_row"] == spec_last["requires_cross_row"]
                        and spec_first["row_lookback"] == spec_last["row_lookback"]
                        and spec_first["slice_start"] == spec_last["slice_start"]
                        and spec_first["slice_stop"] == spec_last["slice_stop"],
                        "inconsistent lookback/slice across rows for %s W=%d L=%d k=%d"
                        % (source, w, lead, k),
                    )
                    total_samples = n_members * rows_per_member
                    w_total_pairs += total_samples
                    sig.append(
                        (
                            lead,
                            k,
                            spec_first["target_start"],
                            spec_first["target_end"],
                            spec_last["target_start"],
                            spec_last["target_end"],
                        )
                    )

                    if not lookback_recorded:
                        lb = int(spec_first["row_lookback"])
                        bucket = lookback_counts[str(w)]
                        bucket["lookback_%d" % lb] += 1
                        if spec_first["requires_cross_row"]:
                            bucket["requires_cross_row"] += 1
                        if lb > bucket["max_lookback"]:
                            bucket["max_lookback"] = lb

                    window_rows.append(
                        {
                            "source": source,
                            "window_length": w,
                            "lead": lead,
                            "k": k,
                            "season": SEASONS[k],
                            "n_members": n_members,
                            "segment_rows": segment,
                            "common_row_start": COMMON_ROW_START,
                            "common_row_stop": segment,
                            "rows_per_member": rows_per_member,
                            "total_samples": total_samples,
                            "first_start_in": spec_first["start_in"],
                            "first_last_in": spec_first["last_in"],
                            "last_start_in": spec_last["start_in"],
                            "last_last_in": spec_last["last_in"],
                            "first_target_start": spec_first["target_start"],
                            "first_target_end": spec_first["target_end"],
                            "last_target_start": spec_last["target_start"],
                            "last_target_end": spec_last["target_end"],
                            "requires_cross_row": bool(spec_first["requires_cross_row"]),
                            "row_lookback": int(spec_first["row_lookback"]),
                            "slice_start": int(spec_first["slice_start"]),
                            "slice_stop": int(spec_first["slice_stop"]),
                            "tail_beyond_input_months": int(spec_last["target_beyond_input_months"]),
                            "non_negative_ok": True,
                            "causal_ok": True,
                            "member_isolated_ok": True,
                        }
                    )

            target_signatures[w] = sig
            pairs_by_window[str(w)] = w_total_pairs

        lookback_recorded = True
        base_sig = target_signatures[WINDOW_LENGTHS[0]]
        parity_ok = all(
            pairs_by_window[str(w)] == expected_total_pairs and target_signatures[w] == base_sig
            for w in WINDOW_LENGTHS
        )
        common_by_source[source] = {
            "n_members": n_members,
            "segment_rows": segment,
            "common_row_start": COMMON_ROW_START,
            "common_rows_per_member": rows_per_member,
            "pairs_per_member": expected_pairs_per_member,
            "total_pairs": expected_total_pairs,
            "parity_ok": parity_ok,
            "pairs_by_window": pairs_by_window,
        }

    common_contract = {
        "common_row_start": COMMON_ROW_START,
        "window_lengths": list(WINDOW_LENGTHS),
        "all_sources_parity_ok": all(item["parity_ok"] for item in common_by_source.values()),
        "by_source": common_by_source,
    }
    cross_row_summary = {
        "total_lead_season_pairs": len(LEADS) * N_SEASONS,
        "by_window": lookback_counts,
    }
    return window_rows, common_contract, cross_row_summary


def verify_source_netcdf(
    data_dir: Path,
    meta: Mapping[str, Any],
    chunk_rows: int = CHUNK_ROWS,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Read-only chunked mmap NetCDF verification for one archived source."""
    import numpy as np
    from scipy.io import netcdf_file

    chunk_rows = _require_plain_int("chunk_rows", chunk_rows)
    _req(chunk_rows >= 1, "chunk_rows must be >= 1")

    source = str(meta["source"])
    input_name = str(meta["input"])
    label_name = str(meta["label"])
    channels = (str(meta["channels"][0]), str(meta["channels"][1]))
    label_var = str(meta["label_var"])
    rows = int(meta["rows"])
    segment = int(meta["segment"])
    n_members = int(meta["n_members"])
    expected_overlap_pairs = n_members * (segment - 1) * 2

    input_path = Path(data_dir) / input_name
    label_path = Path(data_dir) / label_name
    failures: List[Dict[str, str]] = []

    def _fail(msg: str) -> None:
        failures.append({"scope": source, "message": sanitize_message(msg)})

    input_axes_ok = False
    input_shape_ok = False
    input_values_ok = False
    overlap_checked_pairs = 0
    overlap_mismatch_count = 0
    overlap_ok = False
    cross_row_runtime_ok = False
    input_non_finite_count = 0
    input_out_of_range_count = 0

    expected_lev = np.arange(1, RECORD_MONTHS + 1)
    expected_lat = np.arange(-55, 61, 5)
    expected_lon = np.arange(0, 360, 5)
    expected_label_lev = np.arange(1, N_SEASONS + 1)

    # 1. Verify input NetCDF file (axes, shapes, chunked values, within-member overlap, cross-row check).
    if not input_path.is_file():
        _fail("missing input NetCDF %s" % input_name)
    else:
        try:
            with netcdf_file(str(input_path), "r", mmap=True) as ds:
                var = None
                try:
                    axes_ok = True
                    for ax_name, ax_want in (
                        ("lev", expected_lev),
                        ("lat", expected_lat),
                        ("lon", expected_lon),
                    ):
                        if ax_name not in ds.variables:
                            axes_ok = False
                            _fail("missing axis variable %s in %s" % (ax_name, input_name))
                            continue
                        ax_arr = np.array(ds.variables[ax_name].data, copy=True)
                        if ax_arr.ndim != 1 or not bool(np.array_equal(ax_arr, ax_want)):
                            axes_ok = False
                            _fail("unexpected %s coordinates in %s" % (ax_name, input_name))
                    input_axes_ok = axes_ok

                    shape_ok = True
                    want_shape = (rows, RECORD_MONTHS, N_LAT, N_LON)
                    for ch_name in channels:
                        if ch_name not in ds.variables:
                            shape_ok = False
                            _fail("missing channel variable %s in %s" % (ch_name, input_name))
                            continue
                        var = ds.variables[ch_name]
                        if var.shape != want_shape:
                            shape_ok = False
                            _fail(
                                "unexpected shape for %s in %s: got %r expected %r"
                                % (ch_name, input_name, var.shape, want_shape)
                            )
                        var = None
                    input_shape_ok = shape_ok

                    if input_shape_ok:
                        for ch_name in channels:
                            var = ds.variables[ch_name]
                            for m in range(n_members):
                                m_start = m * segment
                                m_stop = m_start + segment
                                prev_tail = None
                                for c_start in range(m_start, m_stop, chunk_rows):
                                    c_stop = min(c_start + chunk_rows, m_stop)
                                    chunk = np.array(
                                        var.data[c_start:c_stop], dtype=np.float32, copy=True
                                    )
                                    finite_mask = np.isfinite(chunk)
                                    n_finite = int(np.count_nonzero(finite_mask))
                                    if n_finite != chunk.size:
                                        input_non_finite_count += int(chunk.size - n_finite)
                                    if n_finite > 0:
                                        input_out_of_range_count += int(
                                            np.count_nonzero(np.abs(chunk[finite_mask]) > MAX_ABS)
                                        )

                                    if prev_tail is not None:
                                        overlap_checked_pairs += 1
                                        if not bool(
                                            np.array_equal(chunk[0, :OVERLAP_MONTHS], prev_tail)
                                        ):
                                            overlap_mismatch_count += 1
                                    if chunk.shape[0] > 1:
                                        n_internal = int(chunk.shape[0] - 1)
                                        overlap_checked_pairs += n_internal
                                        pair_eq = np.all(
                                            chunk[1:, :OVERLAP_MONTHS]
                                            == chunk[:-1, STRIDE_MONTHS:],
                                            axis=(1, 2, 3),
                                        )
                                        overlap_mismatch_count += int(
                                            n_internal - int(np.count_nonzero(pair_eq))
                                        )
                                    prev_tail = chunk[-1, STRIDE_MONTHS:].copy()
                            var = None

                        input_values_ok = (
                            input_non_finite_count == 0 and input_out_of_range_count == 0
                        )
                        if not input_values_ok:
                            _fail(
                                "input values invalid in %s: non_finite=%d out_of_range=%d"
                                % (input_name, input_non_finite_count, input_out_of_range_count)
                            )

                        overlap_ok = (
                            overlap_checked_pairs == expected_overlap_pairs
                            and overlap_mismatch_count == 0
                        )
                        if not overlap_ok:
                            _fail(
                                "within-member 24-month overlap mismatch in %s: checked=%d expected=%d mismatches=%d"
                                % (
                                    input_name,
                                    overlap_checked_pairs,
                                    expected_overlap_pairs,
                                    overlap_mismatch_count,
                                )
                            )

                        # Runtime cross-row assembly sanity check on member 0 (W=24, L=23, k=0, r=2).
                        rt_spec = resolve_member_window(
                            0, COMMON_ROW_START, 0, 23, 24, n_members, segment
                        )
                        rt_ok = True
                        for ch_name in channels:
                            var = ds.variables[ch_name]
                            r0 = np.array(var.data[0], dtype=np.float32, copy=True)
                            r1 = np.array(var.data[1], dtype=np.float32, copy=True)
                            r2 = np.array(var.data[2], dtype=np.float32, copy=True)
                            var = None
                            win = r0[rt_spec["slice_start"]:rt_spec["slice_stop"]]
                            timeline = np.concatenate([r0[:12], r1[:12], r2], axis=0)
                            if not (
                                win.shape == (24, N_LAT, N_LON)
                                and bool(np.array_equal(win[9:24], r1[0:15]))
                                and bool(np.array_equal(win[21:24], r2[0:3]))
                                and bool(
                                    np.array_equal(
                                        win,
                                        timeline[rt_spec["start_in"]:rt_spec["last_in"] + 1],
                                    )
                                )
                            ):
                                rt_ok = False
                                _fail(
                                    "cross-row runtime equivalence failed for %s channel %s"
                                    % (input_name, ch_name)
                                )
                        cross_row_runtime_ok = rt_ok
                finally:
                    del var
        except Exception as exc:
            _fail("failed reading input NetCDF %s: %s" % (input_name, str(exc)))

    # 2. Verify label NetCDF file (lev 1..12, pr shape, finite/bounded values).
    label_axes_ok = False
    label_shape_ok = False
    label_values_ok = False
    label_non_finite_count = 0
    label_out_of_range_count = 0

    if not label_path.is_file():
        _fail("missing label NetCDF %s" % label_name)
    else:
        try:
            with netcdf_file(str(label_path), "r", mmap=True) as ds:
                var = None
                try:
                    if "lev" not in ds.variables:
                        _fail("missing axis variable lev in %s" % label_name)
                    else:
                        lev_arr = np.array(ds.variables["lev"].data, copy=True)
                        if lev_arr.ndim == 1 and bool(np.array_equal(lev_arr, expected_label_lev)):
                            label_axes_ok = True
                        else:
                            _fail("unexpected lev coordinates in %s" % label_name)

                    if label_var not in ds.variables:
                        _fail("missing label variable %s in %s" % (label_var, label_name))
                    else:
                        var = ds.variables[label_var]
                        want_label_shape = (rows, N_SEASONS, 1, 1)
                        if var.shape != want_label_shape:
                            _fail(
                                "unexpected label shape for %s in %s: got %r expected %r"
                                % (label_var, label_name, var.shape, want_label_shape)
                            )
                        else:
                            label_shape_ok = True
                            for c_start in range(0, rows, chunk_rows):
                                c_stop = min(c_start + chunk_rows, rows)
                                chunk = np.array(
                                    var.data[c_start:c_stop, :, 0, 0],
                                    dtype=np.float32,
                                    copy=True,
                                )
                                finite_mask = np.isfinite(chunk)
                                n_finite = int(np.count_nonzero(finite_mask))
                                if n_finite != chunk.size:
                                    label_non_finite_count += int(chunk.size - n_finite)
                                if n_finite > 0:
                                    label_out_of_range_count += int(
                                        np.count_nonzero(np.abs(chunk[finite_mask]) > MAX_ABS)
                                    )
                            label_values_ok = (
                                label_non_finite_count == 0 and label_out_of_range_count == 0
                            )
                            if not label_values_ok:
                                _fail(
                                    "label values invalid in %s: non_finite=%d out_of_range=%d"
                                    % (label_name, label_non_finite_count, label_out_of_range_count)
                                )
                        var = None
                finally:
                    del var
        except Exception as exc:
            _fail("failed reading label NetCDF %s: %s" % (label_name, str(exc)))

    source_ok = (
        input_axes_ok
        and input_shape_ok
        and input_values_ok
        and overlap_ok
        and cross_row_runtime_ok
        and label_axes_ok
        and label_shape_ok
        and label_values_ok
        and len(failures) == 0
    )

    record = {
        "source": source,
        "role": str(meta["role"]),
        "input_file": input_name,
        "label_file": label_name,
        "sst_var": channels[0],
        "t300_var": channels[1],
        "label_var": label_var,
        "label_is_nino34_not_precipitation": True,
        "label_semantic": "nino34_3mv_not_precipitation",
        "rows": rows,
        "n_members": n_members,
        "segment_rows": segment,
        "member_months": int(meta["member_months"]),
        "input_axes_ok": input_axes_ok,
        "input_shape_ok": input_shape_ok,
        "input_values_ok": input_values_ok,
        "input_non_finite_count": input_non_finite_count,
        "input_out_of_range_count": input_out_of_range_count,
        "overlap_checked_pairs": overlap_checked_pairs,
        "overlap_expected_pairs": expected_overlap_pairs,
        "overlap_mismatch_count": overlap_mismatch_count,
        "overlap_ok": overlap_ok,
        "cross_row_runtime_ok": cross_row_runtime_ok,
        "label_axes_ok": label_axes_ok,
        "label_shape_ok": label_shape_ok,
        "label_values_ok": label_values_ok,
        "label_non_finite_count": label_non_finite_count,
        "label_out_of_range_count": label_out_of_range_count,
        "status": "PASS" if source_ok else "FAIL",
    }
    return record, failures


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Phase-0 verification of archived ocean NetCDF inputs and window contracts."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Directory containing archived CMIP5/SODA/GODAS NetCDF files (read-only).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for sources.csv, windows.csv, and audit.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        out_dir = validate_out_dir(args.out)
        source_specs: Dict[str, Dict[str, Any]] = {}
        for source in SOURCE_ORDER:
            _req(source in SOURCES, "missing required source definition %s" % source)
            source_specs[source] = _validate_source_spec(source, SOURCES[source])
        out_dir.mkdir(parents=True, exist_ok=False)
    except Exception as exc:
        print("FAIL: %s" % sanitize_message(str(exc)), file=sys.stderr)
        return 1

    failures: List[Dict[str, str]] = []
    data_dir = Path(args.data)

    # Pure-contract window grid & common r in [2, N) parity.
    window_rows, common_contract, cross_row_summary = build_common_window_table(source_specs)
    if not common_contract["all_sources_parity_ok"]:
        failures.append(
            {"scope": "common_contract", "message": "common r in [2, N) parity check failed"}
        )

    # Structured development folds and legacy 74/77 guard.
    source_segments = {src: int(source_specs[src]["segment"]) for src in SOURCE_ORDER}
    dev_fold_safety = check_dev_folds(source_segments)
    if not dev_fold_safety["all_dev_folds_safe"]:
        failures.append(
            {"scope": "dev_fold_safety", "message": "one or more development folds failed leakage check"}
        )
    if not dev_fold_safety["legacy_74_77_guard"]["guard_confirmed"]:
        failures.append(
            {"scope": "legacy_74_77_guard", "message": "legacy SODA 74/77 W=24 guard check failed"}
        )

    # Chunked mmap NetCDF verification per source.
    sources_audit: Dict[str, Dict[str, Any]] = {}
    sources_csv_rows: List[Dict[str, Any]] = []
    runtime_verified_sources: List[str] = []

    if not data_dir.is_dir():
        failures.append({"scope": "__global__", "message": "--data is not an existing directory"})

    for source in SOURCE_ORDER:
        meta = source_specs[source]
        parity_info = common_contract["by_source"][source]
        rec, src_failures = verify_source_netcdf(data_dir, meta, chunk_rows=CHUNK_ROWS)
        rec["common_row_start"] = COMMON_ROW_START
        rec["common_rows_per_member"] = int(parity_info["common_rows_per_member"])
        rec["common_pairs_per_member"] = int(parity_info["pairs_per_member"])
        rec["common_total_pairs"] = int(parity_info["total_pairs"])
        rec["common_parity_ok"] = bool(parity_info["parity_ok"])
        if not parity_info["parity_ok"]:
            rec["status"] = "FAIL"
        if rec["cross_row_runtime_ok"]:
            runtime_verified_sources.append(source)
        sources_audit[source] = rec
        failures.extend(src_failures)
        sources_csv_rows.append({field: rec[field] for field in SOURCES_CSV_FIELDS})

    cross_row_summary["runtime_verified_sources"] = runtime_verified_sources
    cross_row_summary["all_runtime_checks_ok"] = (
        len(runtime_verified_sources) == len(SOURCE_ORDER)
    )

    sources_passed = sum(1 for src in SOURCE_ORDER if sources_audit[src]["status"] == "PASS")
    overall_ok = (
        len(failures) == 0
        and sources_passed == len(SOURCE_ORDER)
        and bool(common_contract["all_sources_parity_ok"])
        and bool(dev_fold_safety["all_dev_folds_safe"])
        and bool(dev_fold_safety["legacy_74_77_guard"]["guard_confirmed"])
        and bool(cross_row_summary["all_runtime_checks_ok"])
    )

    audit_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "phase0_complete": False,
        "status": "PASS" if overall_ok else "FAIL",
        "input_conventions": {
            "record_months": RECORD_MONTHS,
            "overlap_months": OVERLAP_MONTHS,
            "stride_months": STRIDE_MONTHS,
            "n_seasons": N_SEASONS,
            "n_lat": N_LAT,
            "n_lon": N_LON,
            "leads": list(LEADS),
            "n_leads": len(LEADS),
            "seasons": list(SEASONS),
            "window_lengths": list(WINDOW_LENGTHS),
            "common_row_start": COMMON_ROW_START,
            "max_abs": MAX_ABS,
            "chunk_rows": CHUNK_ROWS,
            "label_var": "pr",
            "label_is_nino34_not_precipitation": True,
            "cross_member_stitching_forbidden": True,
            "tail_labels_aligned_not_reconstructed": True,
        },
        "common_contract": common_contract,
        "sources": sources_audit,
        "cross_row_window_summary": cross_row_summary,
        "dev_fold_safety": dev_fold_safety,
        "boundary_guards": {
            "touched_2018_plus": False,
            "models_imported": False,
            "extra_indices_computed": False,
            "raw_fields_written": False,
            "annual_series_written": False,
        },
        "outputs": {
            "sources_csv": "sources.csv",
            "windows_csv": "windows.csv",
            "audit_json": "audit.json",
            "sources_rows": len(sources_csv_rows),
            "windows_rows": len(window_rows),
        },
        "failures": failures,
    }

    atomic_write_csv(out_dir / "sources.csv", SOURCES_CSV_FIELDS, sources_csv_rows)
    atomic_write_csv(out_dir / "windows.csv", WINDOWS_CSV_FIELDS, window_rows)
    atomic_write_json(out_dir / "audit.json", audit_payload)

    print(
        "%s: sources=%d/%d windows=%d dev_folds_safe=%s legacy_guard=%s phase0_complete=%s"
        % (
            audit_payload["status"],
            sources_passed,
            len(SOURCE_ORDER),
            len(window_rows),
            dev_fold_safety["all_dev_folds_safe"],
            dev_fold_safety["legacy_74_77_guard"]["guard_confirmed"],
            audit_payload["phase0_complete"],
        )
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
