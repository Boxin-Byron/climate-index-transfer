"""Spherical box means on regular rectilinear grids; inputs are monthly SSTA.

The last two axes are latitude, longitude. Coordinates are cell centres in
degrees. The field is taken to be constant within each grid cell. An explicit
static wet-cell mask is required, because zero is a valid anomaly.
"""
import numpy as np


# (south, north, west, east), with eastward longitude intervals.
BOXES = {
    "NINO34": (-5, 5, -170, -120),
    "ATL3": (-3, 3, -20, 0),
    "TNA": (5, 25, -55, -15),
    "DMI_W": (-10, 10, 50, 70),
    "DMI_E": (-10, 0, 90, 110),
}
NAMES = ("NINO34", "ATL3", "TNA", "DMI")


def _axis(values, is_longitude):
    coord = np.asarray(values, dtype=np.float64)
    if coord.ndim != 1 or coord.size < 2 or not np.isfinite(coord).all():
        raise ValueError("A finite 1-D coordinate vector with >= 2 centres is required")
    if is_longitude:
        coord = np.rad2deg(np.unwrap(np.deg2rad(coord)))
    elif np.any(np.abs(coord) > 90):
        raise ValueError("Latitude lies outside [-90, 90]")
    delta = np.diff(coord)
    step = (coord[-1] - coord[0]) / (len(coord) - 1)
    if step == 0 or not np.allclose(delta, step, atol=1e-8, rtol=1e-6):
        raise ValueError("Grid must be regularly spaced with no gaps or duplicate centres")
    if is_longitude and len(coord) * abs(step) > 360 + 1e-7:
        raise ValueError("Longitude grid covers the same meridian more than once")
    return coord, abs(step) / 2


def area_weights(lat, lon, box):
    """Return geometric cell-box overlap on the unit sphere in steradians.

    Reject partial coverage before accounting for land. Longitudes may wrap,
    so (-20, 0) and (340, 360) are equivalent.
    """
    y, dy = _axis(lat, False)
    x, dx = _axis(lon, True)
    south, north, west, east = map(float, box)
    if not (-90 <= south < north <= 90) or not (0 < abs(east - west) <= 360):
        raise ValueError("Invalid geographic bounds")
    width = (east - west) % 360 or 360
    south_edge = np.maximum(south, y - dy)
    north_edge = np.minimum(north, y + dy)
    strip = np.maximum(0, np.sin(np.deg2rad(north_edge)) - np.sin(np.deg2rad(south_edge)))
    # Place centres relative to the box, then intersect periodic cell copies.
    centre = (x - west) % 360
    arc = np.zeros_like(centre)
    for shift in (-360, 0, 360):
        arc += np.maximum(0, np.minimum(centre + shift + dx, width)
                          - np.maximum(centre + shift - dx, 0))
    arc[arc < 1e-10] = 0
    weights = strip[:, None] * np.deg2rad(arc)
    expected = np.deg2rad(width) * (np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))
    if not np.isclose(weights.sum(), expected, atol=0, rtol=1e-7):
        raise ValueError(f"Grid does not cover the entire box {box}")
    return weights


def _box_mean(ssta, weights, ocean_mask):
    mask = np.asarray(ocean_mask)
    if mask.shape != weights.shape or mask.dtype.kind != "b" or np.ma.is_masked(ocean_mask):
        raise ValueError("Provide an unambiguous boolean ocean_mask of shape (lat, lon)")
    if ssta.shape[-2:] != weights.shape:
        raise ValueError("SSTA spatial dimensions do not match coordinates")
    use = (weights > 0) & mask
    if not use.any():
        raise ValueError("No ocean cells in box")
    cells = np.ma.asarray(ssta[..., use], dtype=np.float64).filled(np.nan)
    # Incomplete wet-cell coverage invalidates that month. Do not silently
    # change the effective averaging area when one expected cell is absent.
    good = np.isfinite(cells).all(axis=-1)
    means = np.average(np.where(np.isfinite(cells), cells, 0), axis=-1, weights=weights[use])
    return np.where(good, means, np.nan)


def area_mean(ssta, lat, lon, box, *, ocean_mask):
    """Average one box over its static ocean area. Invalid months return NaN."""
    return _box_mean(np.asanyarray(ssta), area_weights(lat, lon, box), ocean_mask)


def climate_indices(ssta, lat, lon, *, ocean_mask):
    """Return four same-source indices. DMI = western minus eastern SSTA."""
    x = np.asanyarray(ssta)
    means = {key: area_mean(x, lat, lon, box, ocean_mask=ocean_mask)
             for key, box in BOXES.items()}
    means["DMI"] = means.pop("DMI_W") - means.pop("DMI_E")
    return means


def seasonal_labels(monthly):
    """Convert one continuous Jan–Dec series into [year - 2, JFM..DJF] targets.

    The first two years are input history. November and December of the final
    year lack a full target season. Call separately for each continuous member.
    """
    x = np.asarray(np.ma.asarray(monthly, dtype=np.float64).filled(np.nan))
    if x.ndim != 1 or len(x) < 36 or len(x) % 12:
        raise ValueError("Expected at least 3 complete years from one continuous member")
    tail = np.pad(x[24:], (0, 2), constant_values=np.nan)
    return ((tail[:-2] + tail[1:-1] + tail[2:]) / 3).reshape(-1, 12)
