"""Independent physical-state decomposition, ridge and rank-four forecast replay."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from validation import replay_rank_inner as rank_inner


ARMS = ("R", "U", "UG", "V", "VG")
GRID = (2, 24, 72)
need = rank_inner.need


def basis(source, member):
    """Construct the three wet-area-orthonormal patterns and dual projections."""
    lat = np.asarray(source.lat, dtype=np.float64)[:, None]
    lon = np.asarray(source.lon, dtype=np.float64)[None, :] % 360
    area = np.broadcast_to(np.cos(np.deg2rad(lat)), GRID[1:])
    wet = source.wet[member]
    equator = (abs(lat) <= 5) & (lon >= 120) & (lon <= 280)
    s = wet[0] & equator & (lon >= 190) & (lon <= 240)
    h = wet[1] & equator
    direction = np.broadcast_to(np.where(lon < 200, 1.0, -1.0), h.shape)
    need(
        s.any() and h.any() and np.any(h & (direction > 0)) and np.any(h & (direction < 0)),
        "missing wet physical-state support",
    )
    sw, hw = np.where(s, area, 0), np.where(h, area, 0)
    sw /= sw.sum()
    hw /= hw.sum()
    tilt = np.where(h, direction - (hw * direction).sum(), 0.0)
    tilt /= np.sqrt((hw * tilt**2).sum())
    patterns = np.zeros((3, *GRID), dtype=np.float64)
    patterns[0, 0] = s
    patterns[1, 1] = h
    patterns[2, 1] = tilt
    weights = np.zeros_like(patterns)
    weights[0, 0] = sw
    weights[1, 1] = hw
    weights[2, 1] = hw * tilt
    gram = weights.reshape(3, -1) @ patterns.reshape(3, -1).T
    need(np.allclose(gram, np.eye(3), atol=1e-12, rtol=0), "nonorthogonal physical-state basis")
    return patterns, weights


def remove_state(values, patterns, weights, wet):
    """Remove only the two affine temporal components of each spatial projection."""
    clean = np.where(wet, values, 0.0)
    monthly = np.einsum("btchw,kchw->btk", clean, weights)
    center = monthly.mean(axis=1)
    delta = monthly[:, 2] - monthly[:, 0]
    affine = center[:, None] + np.array([-0.5, 0.0, 0.5])[None, :, None] * delta[:, None]
    remainder = clean - np.einsum("btk,kchw->btchw", affine, patterns)
    return np.concatenate((center, delta), axis=1), remainder.astype(np.float32)


def project(x, background, source, member):
    """Extract raw coordinates and separate residuals, respecting each actual member."""
    member = np.asarray(member)
    if member.ndim == 0:
        member = np.full(len(x), member)
    need(
        x.shape == (len(x), 3, *GRID)
        and background.shape == (len(x), *GRID)
        and x.dtype == background.dtype == np.float32
        and member.shape == (len(x),)
        and np.issubdtype(member.dtype, np.integer)
        and np.all((member >= 0) & (member < len(source.wet)))
        and np.isfinite(x).all()
        and np.isfinite(background).all(),
        "invalid projection inputs",
    )
    coords = np.empty((len(x), 6), dtype=np.float64)
    raw, relative = np.empty_like(x), np.empty_like(x)
    for m in np.unique(member):
        select = member == m
        patterns, weights = basis(source, m)
        values = x[select].astype(np.float64)
        wet = source.wet[m]
        coords[select], raw[select] = remove_state(values, patterns, weights, wet)
        _, relative[select] = remove_state(
            values - background[select, None].astype(np.float64), patterns, weights, wet
        )
    return coords, raw, relative


def fields(source, ids, span, lead, season):
    """Extract member-ordered causal inputs, targets and pre-input historical maps."""
    ids = np.asarray(ids)
    start, stop = span
    need(
        ids.ndim == 1
        and len(ids) > 0
        and np.issubdtype(ids.dtype, np.integer)
        and len(set(ids)) == len(ids)
        and np.all((ids >= 0) & (ids < len(source.wet)))
        and 11 <= start < stop <= source.labels.shape[1]
        and lead in range(2, 24)
        and season in range(1, 13),
        "invalid state cell selection",
    )
    years = np.arange(start, stop)
    origin = 24 + 12 * years + season - lead
    need(origin[0] >= 134 and origin[-1] < source.fields.shape[1], "invalid causal input calendar")
    months = origin[:, None] - np.array([2, 1, 0])
    x = np.ascontiguousarray(source.fields[ids[:, None, None], months[None]])
    background = np.empty((len(ids), len(years), *GRID), dtype=np.float32)
    for i, m in enumerate(ids):
        # Consecutive years share nine of their ten complete historical 12-month blocks.
        timeline = source.fields[m, origin[0] - 134 : origin[-1] - 14]
        annual = timeline.reshape(len(years) + 9, 12, *GRID).sum(axis=1, dtype=np.float64)
        for j in range(len(years)):
            background[i, j] = annual[j : j + 10].sum(axis=0) / 120
    truth = np.ascontiguousarray(source.labels[ids, start:stop, season - 1].ravel(), dtype=np.float64)
    member = np.repeat(ids.astype(np.int64), len(years))
    x = x.reshape(-1, 3, *GRID)
    background = background.reshape(-1, *GRID)
    need(np.isfinite(truth).all(), "invalid state labels")
    coords, raw, relative = project(x, background, source, member)
    return SimpleNamespace(
        x=x, background=background, truth=truth, member=member, coords=coords, raw=raw, relative=relative
    )


def ridge(coords, truth):
    """Fit standardized ridge with an unpenalized mean, then return original-unit slopes."""
    need(
        coords.shape == (len(truth), 6)
        and truth.shape == (len(coords),)
        and len(truth) > 0
        and np.isfinite(coords).all()
        and np.isfinite(truth).all(),
        "invalid state ridge inputs",
    )
    mean = coords.mean(axis=0, dtype=np.float64)
    scale = coords.std(axis=0, dtype=np.float64)
    target_mean = truth.mean(dtype=np.float64)
    live = scale > 1e-8
    z = (coords[:, live] - mean[live]) / scale[live]
    penalty = np.sqrt(0.01 * len(truth)) * np.eye(z.shape[1])
    coeff = np.linalg.lstsq(
        np.vstack((z, penalty)), np.r_[truth - target_mean, np.zeros(z.shape[1])], rcond=None
    )[0]
    slopes = np.zeros(6, dtype=np.float64)
    slopes[live] = coeff / scale[live]
    return np.r_[target_mean - mean @ slopes, slopes]


def initial(task, arm):
    """Recreate the registered initialization without the new production wrapper."""
    import torch

    need(arm in ARMS, "unexpected state arm")
    net = rank_inner.initial_networks(task)[4]
    if arm == "R":
        return net.eval()
    wrapper = torch.nn.Module()
    wrapper.net = net
    with torch.no_grad():
        net.readout.weight.zero_()
        net.readout.bias.zero_()
    if arm in ("UG", "VG"):
        wrapper.gate = torch.nn.Parameter(torch.zeros(5, dtype=net.readout.weight.dtype))
    return wrapper.eval()


def load(task, arm, path, sha):
    """Check authenticated checkpoint tensors and return the registered state digest."""
    net = initial(task, arm)
    rank_inner.checkpoint(net, Path(path), sha)
    return net.eval(), rank_inner.initial_digest(net)


def forward(net, arm, x, coords, geom, member):
    """Replay the three named components with the common rank-four architecture."""
    import torch

    need(
        arm in ARMS
        and not net.training
        and len(x) > 0
        and x.shape == (len(x), 3, *GRID)
        and x.dtype == np.float32
        and coords.shape == (len(x), 6)
        and coords.dtype == np.float64
        and member.shape == (len(x),)
        and member.dtype == np.int64
        and np.all((member >= 0) & (member < len(geom.wet)))
        and np.isfinite(x).all()
        and np.isfinite(coords).all(),
        "invalid state forecast inputs",
    )
    rows = []
    with torch.no_grad():
        for start in range(0, len(x), 32):
            sl = slice(start, start + 32)
            values = torch.from_numpy(x[sl])
            g = geom.take(torch.from_numpy(member[sl]))
            if arm == "R":
                base = rank_inner.forward(net, values, g)
                rows.append(np.stack((base, np.zeros_like(base), np.zeros_like(base))))
                continue
            model = net.net
            local, second = model.branches(values, g)
            tokens = model.temporal(local, second) * g.block_valid.unsqueeze(-1)
            tokens = model.attention(tokens, g)
            z = g.readout(model.location_projection(tokens)).flatten(1)
            need(z.shape == (len(values), 32), "invalid rank-four state features")
            base = model.readout(z)[:, 0]
            direct, spatial = torch.zeros_like(base), torch.zeros_like(base)
            if arm in ("UG", "VG"):
                state = torch.from_numpy(coords[sl].astype(np.float32))
                heat = torch.tanh(state[:, 1])
                direct = heat * net.gate[0] * state[:, 5]
                spatial = heat * ((z[:, :4] - z[:, 4:8]) @ net.gate[1:])
            rows.append(torch.stack((base, direct, spatial)).numpy())
    output = np.concatenate(rows, axis=1).astype(np.float64)
    need(output.shape == (3, len(x)) and np.isfinite(output).all(), "invalid state forecast components")
    return output
