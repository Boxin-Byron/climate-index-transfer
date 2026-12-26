"""Ocean temperature archive loading, issue indexing, batching, and dev QC."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import netcdf_file

LEADS = np.arange(2, 24, dtype=np.int64)
LEADS.flags.writeable = False

EXPECTED_LAT = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
EXPECTED_LAT.flags.writeable = False

EXPECTED_LON = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
EXPECTED_LON.flags.writeable = False

EXPECTED_INPUT_LEV = np.arange(1.0, 37.0, 1.0, dtype=np.float64)
EXPECTED_INPUT_LEV.flags.writeable = False

EXPECTED_LABEL_LEV = np.arange(1.0, 13.0, 1.0, dtype=np.float64)
EXPECTED_LABEL_LEV.flags.writeable = False

MAX_ABS_ANOMALY = 100.0
DEV_ARCHIVES: Tuple[str, str] = ("CMIP5", "SODA")
CHANNEL_ROLES: Tuple[str, str] = ("sst", "t300")
ISOLATION_WINDOWS: Tuple[int, ...] = (3, 6, 12, 24)


@dataclass(frozen=True)
class ArchiveSpec:
    """Static metadata for one NetCDF3 climate archive."""

    name: str
    input_file: str
    label_file: str
    channels: Tuple[str, str]
    label_var: str
    members: int
    rows: int
    origin_year: int


SOURCES: Dict[str, ArchiveSpec] = {
    "CMIP5": ArchiveSpec(
        name="CMIP5",
        input_file="CMIP5.input.36mon.1861_2001.nc",
        label_file="CMIP5.label.12mon.1863_2003.nc",
        channels=("sst1", "t300"),
        label_var="pr",
        members=21,
        rows=141,
        origin_year=1861,
    ),
    "SODA": ArchiveSpec(
        name="SODA",
        input_file="SODA.input.36mon.1871_1970.nc",
        label_file="SODA.label.12mon.1873_1972.nc",
        channels=("sst", "t300"),
        label_var="pr",
        members=1,
        rows=100,
        origin_year=1871,
    ),
    "GODAS": ArchiveSpec(
        name="GODAS",
        input_file="GODAS.input.36mon.1980_2015.nc",
        label_file="GODAS.label.12mn_3mv.1982_2017.nc",
        channels=("sst", "t300"),
        label_var="pr",
        members=1,
        rows=36,
        origin_year=1980,
    ),
}

ARCHIVES = SOURCES

DEV_SPLITS: Dict[str, Tuple[str, int, int, int]] = {
    "CMIP5_train": ("CMIP5", 2, 141, 3),
    "SODA_dev_train": ("SODA", 2, 72, 3),
    "SODA_dev_val": ("SODA", 77, 100, 3),
    "SODA_refit": ("SODA", 2, 100, 3),
}


@dataclass(frozen=True)
class Archive:
    """Reconstructed monthly ocean anomaly fields and seasonal Niño3.4 labels."""

    name: str
    fields: np.ndarray  # float32 [member, 12*rows+24, 2, 24, 72]
    labels: np.ndarray  # float32 [member, rows, 12]
    wet: np.ndarray  # bool [member, 2, 24, 72]
    lat: np.ndarray  # float32 [24]
    lon: np.ndarray  # float32 [72]


@dataclass(frozen=True)
class Issues:
    """Unique (member, origin) issue table with multi-lead targets."""

    member: np.ndarray  # int64 [N]
    origin: np.ndarray  # int64 [N]
    row: np.ndarray  # int64 [N, 22], -1 off support
    season: np.ndarray  # int64 [N, 22], -1 off support
    valid: np.ndarray  # bool [N, 22]
    y: np.ndarray  # float32 [N, 22], 0.0 off support
    first: int
    stop: int
    months: int


def _require_plain_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _check_unpacked(var: Any, name: str) -> None:
    try:
        scale = getattr(var, "scale_factor", None)
        offset = getattr(var, "add_offset", None)
    finally:
        del var
    if scale is not None and not np.allclose(np.asarray(scale, dtype=np.float64), 1.0):
        raise ValueError(f"Unsupported scale_factor on variable '{name}'")
    if offset is not None and not np.allclose(np.asarray(offset, dtype=np.float64), 0.0):
        raise ValueError(f"Unsupported add_offset on variable '{name}'")


def _read_coord(nc: Any, name: str, expected: np.ndarray) -> np.ndarray:
    if name not in nc.variables:
        raise ValueError(f"Missing coordinate variable '{name}'")
    var = nc.variables[name]
    try:
        arr = np.array(var[:], dtype=np.float64, copy=True, order="C")
    finally:
        del var
    if arr.shape != expected.shape:
        raise ValueError(
            f"Coordinate '{name}' shape mismatch: expected {expected.shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)) or not np.allclose(arr, expected, rtol=0.0, atol=1e-4):
        raise ValueError(f"Coordinate '{name}' values do not match expected axis")
    return arr


def _validate_values(arr: np.ndarray, label: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {label}")
    if arr.size > 0 and float(np.max(np.abs(arr))) > MAX_ABS_ANOMALY:
        raise ValueError(
            f"Values in {label} exceed anomaly bound |x| <= {MAX_ABS_ANOMALY}"
        )


def _load_input_nc(path: Path, spec: ArchiveSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input archive file: {spec.input_file}")

    total_rows = spec.members * spec.rows
    n_months = 12 * spec.rows + 24
    fields = np.empty((spec.members, n_months, 2, 24, 72), dtype=np.float32, order="C")

    nc = netcdf_file(str(path), "r", mmap=True)
    var = None
    try:
        _read_coord(nc, "lev", EXPECTED_INPUT_LEV)
        lat = np.ascontiguousarray(
            _read_coord(nc, "lat", EXPECTED_LAT.astype(np.float64)), dtype=np.float32
        )
        lon = np.ascontiguousarray(
            _read_coord(nc, "lon", EXPECTED_LON.astype(np.float64)), dtype=np.float32
        )

        expected_shape = (total_rows, 36, 24, 72)
        for ch_name in spec.channels:
            if ch_name not in nc.variables:
                raise ValueError(f"Missing input variable '{ch_name}' in {spec.input_file}")
            var = nc.variables[ch_name]
            var_shape = tuple(var.shape)
            if var_shape != expected_shape:
                var = None
                raise ValueError(
                    f"Variable '{ch_name}' shape mismatch: expected {expected_shape}, got {var_shape}"
                )
            _check_unpacked(var, ch_name)
            var = None

        for m in range(spec.members):
            start = m * spec.rows
            end = start + spec.rows
            for c, ch_name in enumerate(spec.channels):
                var = nc.variables[ch_name]
                block = np.array(var[start:end], dtype=np.float32, copy=True, order="C")
                var = None

                _validate_values(block, f"{spec.name}.{ch_name}[member={m}]")
                if spec.rows > 1 and not np.array_equal(block[1:, :24], block[:-1, 12:]):
                    raise ValueError(
                        f"24-month overlap mismatch in {spec.name}.{ch_name} member {m}"
                    )

                fields[m, :24, c] = block[0, :24]
                fields[m, 24:, c] = block[:, 24:].reshape(12 * spec.rows, 24, 72)
    finally:
        var = None
        nc.close()

    return fields, lat, lon


def _load_label_nc(path: Path, spec: ArchiveSpec) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing label archive file: {spec.label_file}")

    total_rows = spec.members * spec.rows
    labels = np.empty((spec.members, spec.rows, 12), dtype=np.float32, order="C")

    nc = netcdf_file(str(path), "r", mmap=True)
    var = None
    try:
        _read_coord(nc, "lev", EXPECTED_LABEL_LEV)
        if spec.label_var not in nc.variables:
            raise ValueError(f"Missing label variable '{spec.label_var}' in {spec.label_file}")

        var = nc.variables[spec.label_var]
        var_shape = tuple(var.shape)
        if var_shape not in ((total_rows, 12, 1, 1), (total_rows, 12)):
            var = None
            raise ValueError(
                f"Label variable '{spec.label_var}' shape mismatch: "
                f"expected {(total_rows, 12, 1, 1)} or {(total_rows, 12)}, got {var_shape}"
            )
        _check_unpacked(var, spec.label_var)
        var = None
        is_4d = len(var_shape) == 4

        for m in range(spec.members):
            start = m * spec.rows
            end = start + spec.rows
            var = nc.variables[spec.label_var]
            block = np.array(
                var[start:end, :, 0, 0] if is_4d else var[start:end, :],
                dtype=np.float32,
                copy=True,
                order="C",
            )
            var = None
            _validate_values(block, f"{spec.name}.{spec.label_var}[member={m}]")
            labels[m] = block
    finally:
        var = None
        nc.close()

    return labels


def load_archive(data: Path, name: str) -> Archive:
    """Load one NetCDF3 archive (CMIP5, SODA, or GODAS) without cross-member stitching."""
    if name not in SOURCES:
        raise ValueError(f"Unknown archive name: {name!r}")
    spec = SOURCES[name]
    if spec.members < 1 or spec.rows < 1:
        raise ValueError(f"Invalid archive spec for {name!r}: members={spec.members}, rows={spec.rows}")

    data_dir = Path(data)
    fields, lat, lon = _load_input_nc(data_dir / spec.input_file, spec)
    labels = _load_label_nc(data_dir / spec.label_file, spec)
    wet = np.ascontiguousarray(np.any(fields[:, :12] != 0.0, axis=1), dtype=bool)

    return Archive(
        name=spec.name,
        fields=fields,
        labels=labels,
        wet=wet,
        lat=lat,
        lon=lon,
    )


def make_issues(archive: Archive, first: int, stop: int, months: int = 3) -> Issues:
    """Build unique (member, origin) issue table for target rows [first, stop) and L=2..23."""
    first_i = _require_plain_int(first, "first")
    stop_i = _require_plain_int(stop, "stop")
    months_i = _require_plain_int(months, "months")

    if archive.fields.ndim != 5 or archive.labels.ndim != 3:
        raise ValueError("Archive fields must be 5D and labels must be 3D")
    n_members, rows, n_seasons = archive.labels.shape
    if n_members < 1 or rows < 1 or n_seasons != 12:
        raise ValueError(f"Invalid archive label shape: {archive.labels.shape}")
    if archive.fields.shape[0] != n_members or archive.fields.shape[2:] != (2, 24, 72):
        raise ValueError(f"Invalid archive fields shape: {archive.fields.shape}")
    n_months = archive.fields.shape[1]

    if not (0 <= first_i < stop_i <= rows):
        raise ValueError(f"Expected 0 <= first < stop <= {rows}, got [{first_i}, {stop_i})")
    if months_i < 1:
        raise ValueError(f"months must be >= 1, got {months_i}")

    o_min = 12 * first_i + 2
    o_max = 12 * stop_i + 22
    input_start_min = 12 * first_i + 3 - months_i
    if input_start_min < 0:
        raise ValueError(
            f"Input window underflows member timeline: start={input_start_min} < 0 "
            f"(first={first_i}, months={months_i})"
        )
    if o_max >= n_months:
        raise ValueError(
            f"Maximum origin {o_max} exceeds archive timeline length {n_months}"
        )

    origins_1m = np.arange(o_min, o_max + 1, dtype=np.int64)
    n_o = origins_1m.shape[0]

    # Target season start month t = o + L - 1 = 24 + 12*r + k.
    t_grid = origins_1m[:, None] + LEADS[None, :] - 1
    offset = t_grid - 24
    r_raw = offset // 12
    k_raw = offset % 12
    valid_1m = (r_raw >= first_i) & (r_raw < stop_i)

    row_1m = np.where(valid_1m, r_raw, -1).astype(np.int64, copy=False)
    season_1m = np.where(valid_1m, k_raw, -1).astype(np.int64, copy=False)

    member = np.ascontiguousarray(
        np.repeat(np.arange(n_members, dtype=np.int64), n_o), dtype=np.int64
    )
    origin = np.ascontiguousarray(np.tile(origins_1m, n_members), dtype=np.int64)
    row = np.ascontiguousarray(np.tile(row_1m, (n_members, 1)), dtype=np.int64)
    season = np.ascontiguousarray(np.tile(season_1m, (n_members, 1)), dtype=np.int64)
    valid = np.ascontiguousarray(np.tile(valid_1m, (n_members, 1)), dtype=bool)

    y_3d = np.zeros((n_members, n_o, 22), dtype=np.float32)
    r_valid = row_1m[valid_1m]
    k_valid = season_1m[valid_1m]
    y_3d[:, valid_1m] = archive.labels[:, r_valid, k_valid]
    y = np.ascontiguousarray(y_3d.reshape(n_members * n_o, 22), dtype=np.float32)

    return Issues(
        member=member,
        origin=origin,
        row=row,
        season=season,
        valid=valid,
        y=y,
        first=first_i,
        stop=stop_i,
        months=months_i,
    )


def _parse_batch_indices(indices: Any, n_issues: int) -> np.ndarray:
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1:
            raise ValueError(f"indices must be 1D, got shape {indices.shape}")
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError(f"indices must have integer dtype, got {indices.dtype}")
        idx = np.ascontiguousarray(indices, dtype=np.int64)
    else:
        if isinstance(indices, (str, bytes)):
            raise TypeError("indices must be a 1D integer sequence")
        arr = np.asarray(indices)
        if arr.ndim != 1:
            raise ValueError(f"indices must be 1D, got shape {arr.shape}")
        if arr.size == 0:
            idx = np.empty(0, dtype=np.int64)
        else:
            if any(isinstance(v, (bool, np.bool_)) for v in indices):
                raise TypeError("indices must not contain booleans")
            if not np.issubdtype(arr.dtype, np.integer):
                raise TypeError(f"indices must have integer dtype, got {arr.dtype}")
            idx = np.ascontiguousarray(arr, dtype=np.int64)

    if idx.size > 0:
        lo = int(idx.min())
        hi = int(idx.max())
        if lo < 0 or hi >= n_issues:
            raise IndexError(f"indices out of bounds [0, {n_issues}): min={lo}, max={hi}")
    return idx


def batch(
    archive: Archive,
    issues: Issues,
    indices: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gather vectorized batch arrays (x, month, wet, y, valid) for selected issue rows."""
    n_issues = issues.member.shape[0]
    if issues.origin.shape != (n_issues,) or issues.y.shape != (n_issues, 22) or issues.valid.shape != (n_issues, 22):
        raise ValueError("Inconsistent Issues array shapes")
    t_len = _require_plain_int(issues.months, "issues.months")
    if t_len < 1:
        raise ValueError(f"issues.months must be >= 1, got {t_len}")

    idx = _parse_batch_indices(indices, n_issues)
    b = idx.shape[0]
    if b == 0:
        return (
            np.empty((0, t_len, 2, 24, 72), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2, 24, 72), dtype=bool),
            np.empty((0, 22), dtype=np.float32),
            np.empty((0, 22), dtype=bool),
        )

    m = issues.member[idx]
    o = issues.origin[idx]
    offsets = np.arange(-t_len + 1, 1, dtype=np.int64)
    t_idx = o[:, None] + offsets[None, :]

    if int(m.min()) < 0 or int(m.max()) >= archive.fields.shape[0]:
        raise IndexError("Issue member index out of bounds for archive")
    if int(t_idx.min()) < 0 or int(t_idx.max()) >= archive.fields.shape[1]:
        raise IndexError("Issue window index out of bounds for archive")

    x = np.ascontiguousarray(archive.fields[m[:, None], t_idx], dtype=np.float32)
    month = np.ascontiguousarray(o % 12, dtype=np.int64)
    wet = np.ascontiguousarray(archive.wet[m], dtype=bool)
    y = np.ascontiguousarray(issues.y[idx], dtype=np.float32)
    valid = np.ascontiguousarray(issues.valid[idx], dtype=bool)
    return x, month, wet, y, valid


def cube(issues: Issues, values: Any) -> np.ndarray:
    """Scatter single-member [N, 22] values into [year, season, lead] cube preserving dtype."""
    if issues.member.ndim != 1 or issues.member.size == 0:
        raise ValueError("cube requires non-empty single-member issues")
    if np.unique(issues.member).size != 1:
        raise ValueError("cube requires single-member issues")

    n_issues = issues.member.shape[0]
    n_years = issues.stop - issues.first
    if n_years <= 0:
        raise ValueError(f"Invalid issues span: first={issues.first}, stop={issues.stop}")

    if (
        issues.row.shape != (n_issues, 22)
        or issues.season.shape != (n_issues, 22)
        or issues.valid.shape != (n_issues, 22)
        or not np.issubdtype(issues.row.dtype, np.integer)
        or not np.issubdtype(issues.season.dtype, np.integer)
        or issues.valid.dtype != np.bool_
    ):
        raise ValueError("Invalid Issues target array shapes or dtypes")

    arr = np.asarray(values)
    if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        raise TypeError(f"values must have numeric or boolean dtype, got {arr.dtype}")
    if arr.shape != (n_issues, 22):
        raise ValueError(f"values must have shape {(n_issues, 22)}, got {arr.shape}")

    issue_idx, lead_idx = np.nonzero(issues.valid)
    years = issues.row[issue_idx, lead_idx] - issues.first
    seasons = issues.season[issue_idx, lead_idx]

    if years.size == 0:
        raise ValueError("issues contains no valid targets")
    if (
        int(years.min()) < 0
        or int(years.max()) >= n_years
        or int(seasons.min()) < 0
        or int(seasons.max()) >= 12
    ):
        raise ValueError("Valid target coordinates fall outside cube bounds")

    counts = np.zeros((n_years, 12, 22), dtype=np.int64)
    np.add.at(counts, (years, seasons, lead_idx), 1)
    if np.any(counts > 1):
        raise ValueError("Duplicate target(s) detected in issues")
    if np.any(counts == 0):
        raise ValueError("Missing target(s) detected in issues")

    out = np.empty((n_years, 12, 22), dtype=arr.dtype, order="C")
    out[years, seasons, lead_idx] = arr[issue_idx, lead_idx]
    return out


def _default_manifest_path() -> Path:
    return Path(__file__).resolve().parent.parent / "docs" / "zenodo-4646653.json"


def _parse_sha256_file(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError("Missing verified.sha256")
    entries: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed line {lineno} in verified.sha256")
            digest = parts[0].lower()
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(f"Invalid SHA-256 digest on line {lineno} in verified.sha256")
            raw_target = parts[1].strip()
            if raw_target.startswith("*"):
                raw_target = raw_target[1:]
            basename = raw_target.replace("\\", "/").rsplit("/", 1)[-1]
            if not basename:
                raise ValueError(f"Empty filename on line {lineno} in verified.sha256")
            if basename in entries and entries[basename] != digest:
                raise ValueError(f"Conflicting duplicate SHA-256 entry for {basename}")
            entries[basename] = digest
    return entries


def _parse_manifest_file(path: Path, allowed_keys: Sequence[str]) -> Dict[str, Tuple[int, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest file: {path.name}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    files = payload.get("files")
    if not isinstance(files, list):
        raise ValueError("Manifest JSON missing 'files' list")
    allowed = set(allowed_keys)
    entries: Dict[str, Tuple[int, str]] = {}
    for item in files:
        key = str(item.get("key", ""))
        if key not in allowed:
            continue
        size = int(item["size"])
        checksum = str(item["checksum"])
        if not checksum.lower().startswith("md5:"):
            raise ValueError(f"Unsupported manifest checksum format for {key}")
        md5_hex = checksum.split(":", 1)[1].lower()
        if len(md5_hex) != 32 or any(ch not in "0123456789abcdef" for ch in md5_hex):
            raise ValueError(f"Invalid MD5 checksum in manifest for {key}")
        if key in entries and entries[key] != (size, md5_hex):
            raise ValueError(f"Conflicting duplicate manifest entry for {key}")
        entries[key] = (size, md5_hex)
    return entries


def _hash_file_once(path: Path) -> Tuple[int, str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            sha.update(chunk)
            md5.update(chunk)
    return size, sha.hexdigest(), md5.hexdigest()


def verify_dev_checksums(data: Path, manifest: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Verify SHA-256, MD5, and size for development archives (CMIP5 and SODA) only."""
    data_dir = Path(data)
    manifest_path = _default_manifest_path() if manifest is None else Path(manifest)

    dev_files: List[str] = []
    for name in DEV_ARCHIVES:
        spec = SOURCES[name]
        dev_files.extend([spec.input_file, spec.label_file])

    sha_map = _parse_sha256_file(data_dir / "verified.sha256")
    manifest_map = _parse_manifest_file(manifest_path, dev_files)

    results: Dict[str, Dict[str, Any]] = {}
    for fname in dev_files:
        if fname not in sha_map:
            raise ValueError(f"Missing SHA-256 entry for {fname} in verified.sha256")
        if fname not in manifest_map:
            raise ValueError(f"Missing manifest entry for {fname}")
        fpath = data_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing development archive file: {fname}")

        actual_size, actual_sha256, actual_md5 = _hash_file_once(fpath)
        expected_sha256 = sha_map[fname]
        expected_size, expected_md5 = manifest_map[fname]

        size_ok = actual_size == expected_size
        sha256_ok = actual_sha256 == expected_sha256
        md5_ok = actual_md5 == expected_md5

        if not size_ok:
            raise ValueError(
                f"Size mismatch for {fname}: expected {expected_size}, got {actual_size}"
            )
        if not sha256_ok:
            raise ValueError(f"SHA-256 mismatch for {fname}")
        if not md5_ok:
            raise ValueError(f"MD5 mismatch for {fname}")

        results[fname] = {
            "size": actual_size,
            "sha256": actual_sha256,
            "md5": actual_md5,
            "size_ok": size_ok,
            "sha256_ok": sha256_ok,
            "md5_ok": md5_ok,
        }
    return results


def _month_to_calendar(origin_year: int, month_idx: int) -> Dict[str, int]:
    return {
        "month_index": int(month_idx),
        "year": int(origin_year + month_idx // 12),
        "month": int(month_idx % 12 + 1),
    }


def _summarize_masks(archive: Archive, spec: ArchiveSpec) -> Dict[str, Dict[str, Any]]:
    n_members, n_months = archive.fields.shape[0], archive.fields.shape[1]
    summary: Dict[str, Dict[str, Any]] = {}
    for c, role in enumerate(CHANNEL_ROLES):
        first12 = archive.wet[:, c]  # [M, 24, 72]
        later_nz = np.zeros_like(first12, dtype=bool)
        outside_entries = 0
        max_abs_outside = 0.0

        if n_months > 12:
            for m in range(n_members):
                later_m = archive.fields[m, 12:, c]
                later_nz[m] = np.any(later_m != 0.0, axis=0)
                dry_m = ~first12[m]
                if np.any(dry_m):
                    dry_vals = later_m[:, dry_m]
                    nz = dry_vals != 0.0
                    cnt = int(np.count_nonzero(nz))
                    if cnt > 0:
                        outside_entries += cnt
                        local_max = float(np.max(np.abs(dry_vals[nz])))
                        if local_max > max_abs_outside:
                            max_abs_outside = local_max

        all_nz = first12 | later_nz
        outside_cells = (~first12) & later_nz
        wet_later_zero = first12 & (~later_nz)
        diff_vs_all = all_nz ^ first12
        per_member_wet = np.count_nonzero(first12, axis=(1, 2))

        summary[role] = {
            "var": spec.channels[c],
            "grid_cells_per_member": int(24 * 72),
            "first12_wet_cells_total": int(np.count_nonzero(first12)),
            "first12_wet_cells_per_member_min": int(per_member_wet.min()),
            "first12_wet_cells_per_member_max": int(per_member_wet.max()),
            "first12_wet_fraction": float(np.mean(first12)),
            "all_months_nonzero_cells_total": int(np.count_nonzero(all_nz)),
            "diff_vs_all_months_cells": int(np.count_nonzero(diff_vs_all)),
            "later_nonzero_outside_first12_cells": int(np.count_nonzero(outside_cells)),
            "later_nonzero_outside_first12_entries": int(outside_entries),
            "later_nonzero_outside_first12_max_abs": float(max_abs_outside),
            "first12_wet_later_all_zero_cells": int(np.count_nonzero(wet_later_zero)),
            "members_with_outside_nonzero": int(np.count_nonzero(np.any(outside_cells, axis=(1, 2)))),
        }
    return summary


def _summarize_archive(archive: Archive, spec: ArchiveSpec) -> Dict[str, Any]:
    labels_f64 = archive.labels.astype(np.float64, copy=False)
    max_abs_field = 0.0
    for m in range(archive.fields.shape[0]):
        local_max = float(np.max(np.abs(archive.fields[m])))
        if local_max > max_abs_field:
            max_abs_field = local_max

    max_abs_label = float(np.max(np.abs(labels_f64)))

    return {
        "name": archive.name,
        "members": int(spec.members),
        "rows": int(spec.rows),
        "n_months": int(archive.fields.shape[1]),
        "origin_year": int(spec.origin_year),
        "label_origin_year": int(spec.origin_year + 2),
        "fields_shape": [int(d) for d in archive.fields.shape],
        "labels_shape": [int(d) for d in archive.labels.shape],
        "wet_shape": [int(d) for d in archive.wet.shape],
        "fields_dtype": str(archive.fields.dtype),
        "labels_dtype": str(archive.labels.dtype),
        "wet_dtype": str(archive.wet.dtype),
        "axes_ok": True,
        "finite_ok": True,
        "range_ok": max_abs_field <= MAX_ABS_ANOMALY and max_abs_label <= MAX_ABS_ANOMALY,
        "max_abs_field": float(max_abs_field),
        "max_abs_label": float(max_abs_label),
        "overlap_24m_exact": True,
        "label_stats": {
            "count": int(archive.labels.size),
            "mean": float(np.mean(labels_f64)),
            "std": float(np.std(labels_f64)),
            "min": float(np.min(labels_f64)),
            "max": float(np.max(labels_f64)),
        },
        "masks": _summarize_masks(archive, spec),
    }


def _summarize_split(
    archive: Archive,
    spec: ArchiveSpec,
    first: int,
    stop: int,
    months: int,
) -> Dict[str, Any]:
    issues = make_issues(archive, first, stop, months=months)
    n_members = int(archive.labels.shape[0])
    rows_per_member = int(stop - first)
    n_issues = int(issues.member.shape[0])
    valid_labels = int(np.count_nonzero(issues.valid))
    expected_valid = n_members * rows_per_member * 12 * 22
    if valid_labels != expected_valid:
        raise ValueError(
            f"Valid label count mismatch for {spec.name}[{first},{stop}): "
            f"expected {expected_valid}, got {valid_labels}"
        )

    # Verify strict causality origin < target_start for all valid targets.
    valid_idx, lead_idx = np.nonzero(issues.valid)
    target_start = 24 + 12 * issues.row[valid_idx, lead_idx] + issues.season[valid_idx, lead_idx]
    origin_valid = issues.origin[valid_idx]
    min_lead_gap = int(np.min(target_start - origin_valid))
    causality_ok = min_lead_gap >= 1
    if not causality_ok:
        raise ValueError(f"Causality violation in {spec.name}[{first},{stop})")

    # Spot-check vectorized batch extraction at timeline and member boundaries.
    n_o = n_issues // n_members
    probe_list: List[int] = [0]
    if n_members > 1:
        probe_list.extend([n_o - 1, n_o])
    if n_issues > 1:
        probe_list.append(n_issues - 1)
    probe = np.array(sorted(set(probe_list)), dtype=np.int64)
    bx, bmonth, bwet, by, bvalid = batch(archive, issues, probe)

    frames_ok = True
    for k, issue_pos in enumerate(probe):
        idx_i = int(issue_pos)
        m_i = int(issues.member[idx_i])
        o_i = int(issues.origin[idx_i])
        if not np.array_equal(bx[k], archive.fields[m_i, o_i - months + 1 : o_i + 1]):
            frames_ok = False
            break
    member_boundary_ok = (
        n_members == 1
        or (int(issues.member[n_o - 1]) == 0 and int(issues.member[n_o]) == 1)
    )
    batch_ok = (
        bx.shape == (probe.size, months, 2, 24, 72)
        and bx.dtype == np.float32
        and bmonth.dtype == np.int64
        and np.array_equal(bmonth, issues.origin[probe] % 12)
        and bwet.dtype == np.bool_
        and by.dtype == np.float32
        and bvalid.dtype == np.bool_
        and all(arr.flags["C_CONTIGUOUS"] for arr in (bx, bmonth, bwet, by, bvalid))
        and bool(np.all(np.isfinite(bx)))
        and bool(np.all(np.isfinite(by)))
        and frames_ok
        and member_boundary_ok
    )
    if not batch_ok:
        raise ValueError(f"Batch check failed for {spec.name}[{first},{stop})")

    cube_roundtrip_ok: Optional[bool] = None
    if n_members == 1:
        scattered = cube(issues, issues.y)
        expected_cube = np.broadcast_to(
            archive.labels[0, first:stop, :, None], (rows_per_member, 12, 22)
        )
        cube_roundtrip_ok = (
            scattered.shape == (rows_per_member, 12, 22)
            and scattered.dtype == np.float32
            and bool(scattered.flags["C_CONTIGUOUS"])
            and bool(np.array_equal(scattered, expected_cube))
        )
        if not cube_roundtrip_ok:
            raise ValueError(f"Cube round-trip check failed for {spec.name}[{first},{stop})")

    o_min = int(issues.origin.min())
    o_max = int(issues.origin.max())
    t_min = 24 + 12 * first
    t_max = 24 + 12 * (stop - 1) + 11

    return {
        "archive": spec.name,
        "first": int(first),
        "stop": int(stop),
        "months": int(months),
        "members": n_members,
        "rows_per_member": rows_per_member,
        "member_rows": n_members * rows_per_member,
        "issues": n_issues,
        "valid_labels": valid_labels,
        "expected_valid_labels": expected_valid,
        "valid_labels_exact": True,
        "causality_ok": causality_ok,
        "min_origin_to_target_start_months": min_lead_gap,
        "batch_ok": batch_ok,
        "cube_roundtrip_ok": cube_roundtrip_ok,
        "boundaries": {
            "input_start_min": _month_to_calendar(spec.origin_year, o_min - months + 1),
            "input_origin_min": _month_to_calendar(spec.origin_year, o_min),
            "input_origin_max": _month_to_calendar(spec.origin_year, o_max),
            "target_start_min": _month_to_calendar(spec.origin_year, t_min),
            "target_start_max": _month_to_calendar(spec.origin_year, t_max),
            "target_end_min": _month_to_calendar(spec.origin_year, t_min + 2),
            "target_end_max": _month_to_calendar(spec.origin_year, t_max + 2),
        },
    }


def _check_soda_isolation(
    soda_spec: ArchiveSpec,
    train_span: Tuple[int, int],
    val_span: Tuple[int, int],
    windows: Sequence[int],
) -> Dict[str, Any]:
    train_first, train_stop = train_span
    val_first, val_stop = val_span
    train_origin_max = 12 * train_stop + 22
    train_target_end_max = 24 + 12 * (train_stop - 1) + 11 + 2
    val_target_start_min = 24 + 12 * val_first

    per_window: Dict[str, Any] = {}
    all_isolated = True
    for win in windows:
        win_i = _require_plain_int(win, "window")
        train_input_start_min = 12 * train_first + 3 - win_i
        val_input_start_min = 12 * val_first + 3 - win_i
        if train_input_start_min < 0 or val_input_start_min < 0:
            raise ValueError(f"Window length {win_i} underflows SODA split timeline")
        isolated = (
            val_input_start_min > train_target_end_max
            and val_input_start_min > train_origin_max
            and val_target_start_min > train_target_end_max
        )
        if not isolated:
            all_isolated = False
        per_window[str(win_i)] = {
            "months": win_i,
            "train_input_origin_max": _month_to_calendar(soda_spec.origin_year, train_origin_max),
            "train_target_end_max": _month_to_calendar(soda_spec.origin_year, train_target_end_max),
            "val_input_start_min": _month_to_calendar(soda_spec.origin_year, val_input_start_min),
            "val_target_start_min": _month_to_calendar(soda_spec.origin_year, val_target_start_min),
            "gap_after_train_input_months": int(val_input_start_min - train_origin_max - 1),
            "gap_after_train_target_end_months": int(val_input_start_min - train_target_end_max - 1),
            "isolated": bool(isolated),
        }

    if not all_isolated:
        raise ValueError("SODA train/validation split leakage detected")

    return {
        "train_span": [int(train_first), int(train_stop)],
        "val_span": [int(val_first), int(val_stop)],
        "all_windows_isolated": all_isolated,
        "by_window_months": per_window,
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def run_dev_checks(
    data: Path,
    out: Path,
    manifest: Optional[Path] = None,
    splits: Optional[Dict[str, Tuple[str, int, int, int]]] = None,
) -> Dict[str, Any]:
    """Run development-only (CMIP5 + SODA) data QC and write checks.json atomically."""
    data_dir = Path(data)
    out_dir = Path(out)
    active_splits = DEV_SPLITS if splits is None else splits

    for split_name, (arch_name, _, _, _) in active_splits.items():
        if arch_name not in DEV_ARCHIVES:
            raise ValueError(
                f"Split '{split_name}' references forbidden archive '{arch_name}' during dev QC"
            )

    checksums = verify_dev_checksums(data_dir, manifest=manifest)

    archives_report: Dict[str, Any] = {}
    splits_report: Dict[str, Any] = {}

    for arch_name in DEV_ARCHIVES:
        spec = SOURCES[arch_name]
        archive = load_archive(data_dir, arch_name)
        try:
            archives_report[arch_name] = _summarize_archive(archive, spec)
            for split_name, (s_arch, first, stop, months) in active_splits.items():
                if s_arch == arch_name:
                    splits_report[split_name] = _summarize_split(
                        archive, spec, first, stop, months
                    )
        finally:
            del archive

    soda_isolation = None
    if "SODA_dev_train" in active_splits and "SODA_dev_val" in active_splits:
        _, tr_first, tr_stop, _ = active_splits["SODA_dev_train"]
        _, va_first, va_stop, _ = active_splits["SODA_dev_val"]
        soda_isolation = _check_soda_isolation(
            SOURCES["SODA"], (tr_first, tr_stop), (va_first, va_stop), ISOLATION_WINDOWS
        )

    report: Dict[str, Any] = {
        "status": "ok",
        "scope": "development_only",
        "checked_archives": list(DEV_ARCHIVES),
        "checksums": checksums,
        "archives": archives_report,
        "splits": splits_report,
        "isolation": {
            "godas_accessed": False,
            "cross_member_stitching": False,
            "strict_causality": all(s["causality_ok"] for s in splits_report.values()),
            "soda_dev_train_val": soda_isolation,
        },
    }

    _atomic_write_json(out_dir / "checks.json", report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ocean.data",
        description="Verify development ocean archives (CMIP5 and SODA only; never accesses GODAS).",
    )
    parser.add_argument("--data", type=Path, required=True, help="Directory containing archive NetCDF3 files and verified.sha256")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for checks.json")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to Zenodo manifest JSON (defaults to docs/zenodo-4646653.json)",
    )
    args = parser.parse_args(argv)

    try:
        run_dev_checks(args.data, args.out, manifest=args.manifest)
    except Exception as exc:
        msg = str(exc)
        if isinstance(exc, OSError) and getattr(exc, "filename", None):
            msg = f"{exc.strerror or type(exc).__name__}: {Path(str(exc.filename)).name}"
        print(f"ocean.data check failed: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
