"""Multi-horizon Niño3.4 data loading and causal issue indexing.

Loads one archived source (CMIP5, SODA, or GODAS) in isolation, verifies
within-member 24-month overlaps without ever stitching across members, derives
10 XRO modal input state proxies using spherical cell-box overlap weights and a
strictly causal per-member, per-channel 12-month static wet-cell mask, and
builds deduplicated (member, origin) issue tables across leads L=2..23.

Notes:
- Python 3.9 compatible; CPU NumPy/SciPy only; no CLI.
- Archived NetCDF label variable "pr" is the 3-month Niño3.4 target, NOT
  precipitation.
- The 10 state series (degC) are XRO modal input proxies only, not other
  forecast targets.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.io import netcdf_file

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from indices import climate_indices as _ci  # noqa: E402

if __package__:
    from . import train_grid
elif "scripts.train_grid" in sys.modules:
    from scripts import train_grid
elif "train_grid" in sys.modules:
    import train_grid  # type: ignore[no-redef]
else:
    from scripts import train_grid

__all__ = ["load_source", "issue_index"]

_RECORD_MONTHS = 36
_OVERLAP_MONTHS = 24
_N_SEASONS = 12
_N_LAT = 24
_N_LON = 72
_MIN_LEAD = 2
_MAX_LEAD = 23
_N_STATES = 10

_INPUT_LEV = np.arange(1, _RECORD_MONTHS + 1)
_INPUT_LAT = np.arange(-55, 61, 5)
_INPUT_LON = np.arange(0, 360, 5)
_LABEL_LEV = np.arange(1, _N_SEASONS + 1)
_INPUT_AXES: Tuple[Tuple[str, np.ndarray], ...] = (
    ("lev", _INPUT_LEV),
    ("lat", _INPUT_LAT),
    ("lon", _INPUT_LON),
)

# 10 XRO modal input proxies (degC; 13 geographic boxes in total).
# Entry format: (state_index, name, channel_index, west_or_single_box, east_box_or_None).
# Channel 0 = SST, Channel 1 = T300. Boxes are (south, north, west, east) in degrees east.
_Box = Tuple[float, float, float, float]
_STATE_SPECS: Tuple[Tuple[int, str, int, _Box, Optional[_Box]], ...] = (
    (0, "NINO34", 0, (-5.0, 5.0, 190.0, 240.0), None),
    (1, "EQ_T300", 1, (-5.0, 5.0, 120.0, 280.0), None),
    (2, "NPMM", 0, (10.0, 25.0, 200.0, 240.0), None),
    (3, "SPMM", 0, (-25.0, -15.0, 250.0, 270.0), None),
    (4, "IOBW", 0, (-20.0, 20.0, 40.0, 100.0), None),
    (5, "IOD", 0, (-10.0, 10.0, 50.0, 70.0), (-10.0, 0.0, 90.0, 110.0)),
    (6, "SIOD", 0, (-25.0, -10.0, 65.0, 85.0), (-30.0, -5.0, 90.0, 120.0)),
    (7, "NTA", 0, (5.0, 25.0, 305.0, 345.0), None),
    (8, "ATL3", 0, (-3.0, 3.0, 340.0, 360.0), None),
    (9, "SASD", 0, (-40.0, -30.0, 330.0, 350.0), (-25.0, -15.0, 340.0, 360.0)),
)


def _require_plain_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a plain int, got {value!r}")
    return value


def _validate_layout(source: Any) -> Tuple[Dict[str, Any], int, int, Tuple[str, str]]:
    if not isinstance(source, str) or source not in train_grid.SOURCES:
        raise ValueError(f"Unknown source {source!r}")
    lay = train_grid.SOURCES[source]
    if not isinstance(lay, Mapping):
        raise ValueError(f"Invalid layout for source {source!r}")
    for key in ("rows", "segment", "input", "label", "channels"):
        if key not in lay:
            raise ValueError(f"Layout for {source!r} missing required key {key!r}")

    rows = _require_plain_int("rows", lay["rows"])
    segment = _require_plain_int("segment", lay["segment"])
    if rows < 1 or segment < 1 or rows % segment != 0:
        raise ValueError(
            f"Invalid layout for {source!r}: rows={rows} must be a positive multiple "
            f"of segment={segment}"
        )

    raw_channels = lay["channels"]
    if (
        isinstance(raw_channels, (str, bytes))
        or not isinstance(raw_channels, Sequence)
        or len(raw_channels) != 2
        or not all(isinstance(ch, str) and len(ch) > 0 for ch in raw_channels)
    ):
        raise ValueError(f"Layout for {source!r} must define 2 channel names, got {raw_channels!r}")

    if not isinstance(lay["input"], (str, Path)) or not str(lay["input"]):
        raise ValueError(f"Invalid input filename in layout for {source!r}")
    if not isinstance(lay["label"], (str, Path)) or not str(lay["label"]):
        raise ValueError(f"Invalid label filename in layout for {source!r}")

    return dict(lay), rows, segment, (str(raw_channels[0]), str(raw_channels[1]))


def _weighted_box_mean(
    series: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    label: str,
) -> np.ndarray:
    use = (weights > 0) & mask
    if not np.any(use):
        raise ValueError(f"No wet cells in box for {label}")
    return np.average(
        series[:, use].astype(np.float64, copy=False),
        axis=-1,
        weights=weights[use],
    )


def _compute_states(
    fields: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    source: str,
) -> np.ndarray:
    n_members, n_months = fields.shape[0], fields.shape[1]
    precomputed = [
        (
            idx,
            name,
            channel,
            _ci.area_weights(lat, lon, box_w),
            _ci.area_weights(lat, lon, box_e) if box_e is not None else None,
        )
        for idx, name, channel, box_w, box_e in _STATE_SPECS
    ]

    states = np.empty((n_members, n_months, _N_STATES), dtype=np.float32)
    for m in range(n_members):
        # Strictly causal static wet-cell masks built solely from months 0..11.
        masks = (
            np.any(fields[m, :12, 0] != 0, axis=0),
            np.any(fields[m, :12, 1] != 0, axis=0),
        )
        for idx, name, channel, w_w, w_e in precomputed:
            series = fields[m, :, channel]
            mask = masks[channel]
            west_label = f"{source} member {m} {name}_W" if w_e is not None else f"{source} member {m} {name}"
            mean_val = _weighted_box_mean(series, w_w, mask, west_label)
            if w_e is not None:
                mean_val = mean_val - _weighted_box_mean(
                    series, w_e, mask, f"{source} member {m} {name}_E"
                )
            states[m, :, idx] = mean_val.astype(np.float32)

    if not np.isfinite(states).all():
        raise ValueError(f"Non-finite values in computed states for {source}")
    return np.ascontiguousarray(states, dtype=np.float32)


def load_source(data: Path, source: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one archived source into deduplicated monthly fields, seasonal labels, and states.

    Opens ONLY the configured input and label NetCDF files for ``source`` without
    scanning ``data`` or accessing any other source.

    Returns:
        fields: C-contiguous float32 array of shape ``[M, 12*N+24, 2, 24, 72]``
            (channel 0 = SST, channel 1 = T300).
        labels: C-contiguous float32 array of shape ``[M, N, 12]`` (archived
            3-month Niño3.4 target from NetCDF variable ``"pr"``).
        states: C-contiguous float32 array of shape ``[M, 12*N+24, 10]`` (degC
            XRO modal input proxies).
    """
    lay, rows, segment, channels = _validate_layout(source)
    n_members = rows // segment
    n_months = 12 * segment + _OVERLAP_MONTHS
    max_abs = float(train_grid.MAX_ABS)

    data_dir = Path(data)
    input_path = data_dir / lay["input"]
    label_path = data_dir / lay["label"]

    fields = np.empty((n_members, n_months, 2, _N_LAT, _N_LON), dtype=np.float32)
    with netcdf_file(str(input_path), "r", mmap=True) as ds:
        var = None
        try:
            axes: Dict[str, np.ndarray] = {}
            for axis_name, expected in _INPUT_AXES:
                if axis_name not in ds.variables:
                    raise ValueError(f"Missing axis variable {axis_name!r} in {input_path.name}")
                axis_arr = np.array(ds.variables[axis_name].data, copy=True)
                if axis_arr.ndim != 1 or not np.array_equal(axis_arr, expected):
                    raise ValueError(f"Unexpected {axis_name} coordinates in {input_path.name}")
                axes[axis_name] = axis_arr

            for ch_name in channels:
                if ch_name not in ds.variables:
                    raise ValueError(f"Missing channel variable {ch_name!r} in {input_path.name}")
                var = ds.variables[ch_name]
                if var.shape != (rows, _RECORD_MONTHS, _N_LAT, _N_LON):
                    raise ValueError(
                        f"Unexpected shape for {ch_name!r} in {input_path.name}: {var.shape}"
                    )
                var = None

            for c, ch_name in enumerate(channels):
                var = ds.variables[ch_name]
                for m in range(n_members):
                    start = m * segment
                    stop = start + segment
                    block = np.array(var.data[start:stop], dtype=np.float32, copy=True)
                    if not np.isfinite(block).all() or float(np.max(np.abs(block))) > max_abs:
                        raise ValueError(
                            f"Non-finite or out-of-range values in {source} {ch_name!r} member {m}"
                        )
                    if segment > 1 and not np.array_equal(
                        block[1:, :_OVERLAP_MONTHS], block[:-1, 12:]
                    ):
                        raise ValueError(
                            f"24-month overlap mismatch in {source} {ch_name!r} member {m}"
                        )
                    fields[m, : 12 * segment, c] = block[:, :12].reshape(
                        12 * segment, _N_LAT, _N_LON
                    )
                    fields[m, 12 * segment :, c] = block[-1, 12:]
                var = None
        finally:
            del var

    with netcdf_file(str(label_path), "r", mmap=True) as ds:
        var = None
        try:
            if "lev" not in ds.variables:
                raise ValueError(f"Missing axis variable 'lev' in {label_path.name}")
            label_lev = np.array(ds.variables["lev"].data, copy=True)
            if label_lev.ndim != 1 or not np.array_equal(label_lev, _LABEL_LEV):
                raise ValueError(f"Unexpected lev coordinates in {label_path.name}")
            if "pr" not in ds.variables:
                raise ValueError(f"Missing label variable 'pr' in {label_path.name}")
            var = ds.variables["pr"]
            if var.shape != (rows, _N_SEASONS, 1, 1):
                raise ValueError(f"Unexpected label shape in {label_path.name}: {var.shape}")
            raw_labels = np.array(var.data[:, :, 0, 0], dtype=np.float32, copy=True)
            var = None
        finally:
            del var

    if not np.isfinite(raw_labels).all() or float(np.max(np.abs(raw_labels))) > max_abs:
        raise ValueError(f"Non-finite or out-of-range values in {source} labels")

    fields = np.ascontiguousarray(fields, dtype=np.float32)
    labels = np.ascontiguousarray(raw_labels.reshape(n_members, segment, _N_SEASONS), dtype=np.float32)
    states = _compute_states(fields, axes["lat"], axes["lon"], source)
    return fields, labels, states


def issue_index(
    n_members: int,
    n_rows: int,
    first: int,
    stop: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deduplicated (member, origin) forecast issues across leads L=2..23.

    Selects all target cells whose target-year row lies in ``[first, stop)``
    (0-based, left-closed right-open) for every member ``0..n_members-1`` and
    every seasonal month ``0..11``.

    Returns:
        member: C-contiguous int64 array of shape ``[n_issues]``.
        origin: C-contiguous int64 array of shape ``[n_issues]`` (0-based month
            index within ``member``; 3-frame input is ``origin-2 : origin+1``).
        row: C-contiguous int64 array of shape ``[n_issues, 22]`` (0 where invalid).
        month: C-contiguous int64 array of shape ``[n_issues, 22]`` (0 where invalid).
        valid: C-contiguous bool array of shape ``[n_issues, 22]``.
    """
    n_members = _require_plain_int("n_members", n_members)
    n_rows = _require_plain_int("n_rows", n_rows)
    first = _require_plain_int("first", first)
    stop = _require_plain_int("stop", stop)

    if n_members < 1:
        raise ValueError(f"n_members must be >= 1, got {n_members}")
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1, got {n_rows}")
    if not (0 <= first < stop <= n_rows):
        raise ValueError(
            f"Expected 0 <= first < stop <= n_rows, got first={first}, stop={stop}, n_rows={n_rows}"
        )

    origin_min = 12 * first + 2
    origin_max = 12 * stop + 22
    origins_per_member = np.arange(origin_min, origin_max + 1, dtype=np.int64)
    n_origins = int(origins_per_member.size)

    member = np.ascontiguousarray(
        np.repeat(np.arange(n_members, dtype=np.int64), n_origins),
        dtype=np.int64,
    )
    origin = np.ascontiguousarray(
        np.tile(origins_per_member, n_members),
        dtype=np.int64,
    )

    leads = np.arange(_MIN_LEAD, _MAX_LEAD + 1, dtype=np.int64)
    target_abs = origin[:, None] + leads[None, :] - 1
    raw_row = (target_abs - _OVERLAP_MONTHS) // 12
    raw_month = target_abs % 12

    valid = np.ascontiguousarray((raw_row >= first) & (raw_row < stop), dtype=np.bool_)
    zero = np.int64(0)
    row = np.ascontiguousarray(np.where(valid, raw_row, zero), dtype=np.int64)
    month = np.ascontiguousarray(np.where(valid, raw_month, zero), dtype=np.int64)
    return member, origin, row, month, valid
