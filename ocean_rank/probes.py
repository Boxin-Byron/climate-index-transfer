"""Frozen rank and spatial information diagnostics."""

import numpy as np
import torch

from ocean import perturb
from ocean_geo import attribution as a
from ocean_rank.model import matrix, pooled, truncate


def patterns(soda):
    base, _ = a.thermal_patterns(soda)
    lat = np.asarray(soda.lat, dtype=np.float64)[:, None]
    lon = np.asarray(soda.lon)[None, :] % 360
    common = np.asarray(soda.wet[0], dtype=bool).all(axis=0)
    west = common & (abs(lat) <= 5) & (lon >= 120) & (lon <= 150)
    east = common & (abs(lat) <= 5) & (lon >= 155) & (lon <= 185)
    area = np.broadcast_to(np.cos(np.deg2rad(lat)), common.shape)
    aw, ae = area[west].sum(), area[east].sum()
    if aw <= 0 or ae <= 0:
        raise ValueError("Western contrast requires common wet cells on both sides")
    contrast = west.astype(float) - east.astype(float) * aw / ae
    contrast /= np.sqrt((area * contrast**2).sum() / (aw + ae))
    base["west"] = contrast
    return base


class _Identity:
    def apply(self, source, features):
        return source


@torch.no_grad()
def measure(net, fit, val, geom, patterns):
    if net.training or len(fit) != 70 or len(val) != 23:
        raise ValueError("Expected eval mode and 70/23 years")
    if np.any(fit.member != 0) or np.any(val.member != 0):
        raise ValueError("Expected one SODA mask")
    if not torch.equal(fit.wet, geom.wet.expand_as(fit.wet)) or not torch.equal(
        val.wet, geom.wet.expand_as(val.wet)
    ):
        raise ValueError("Cell masks differ from the compiled SODA mask")
    g = geom.take(torch.zeros(len(val), dtype=torch.long))
    fp, vp = a.paired_inputs(net, fit, geom), a.paired_inputs(net, val, geom)
    interventions, projection_ss = a.diagnostics(net, fp, vp, g, _Identity())
    m, (cut, singular) = matrix(net), truncate(net)
    bias = float(net.readout.bias.item())

    def evaluate(pair):
        state = pooled(net, pair, g).double().numpy()
        source = net.readout(net.features(*pair, g)).squeeze(-1).double().numpy()
        full = np.einsum("nrc,rc->n", state, m) + bias
        low = np.einsum("nrc,rc->n", state, cut) + bias
        return source, low, np.max(np.abs(source - full))

    forecast, truncated, error = evaluate(vp)
    if net.location_projection.out_features == 2 and np.max(np.abs(forecast - truncated)) > 1e-5:
        raise ValueError("Rank-two truncation differs from network")
    thermal, thermal_cut = [], []
    for name in ("heat", "tilt", "west"):
        for sign in (1, -1):
            x = perturb.apply_t300_perturbation(val.x.numpy(), patterns[name], sign * a.HEAT)
            if not np.array_equal(x[:, :, 0], val.x[:, :, 0].numpy()):
                raise ValueError("SST changed")
            source, low, diff = evaluate(net.branches(torch.from_numpy(x), g))
            thermal.append(source)
            thermal_cut.append(low)
            error = max(error, diff)
    if error > 1e-5:
        raise ValueError("Matrix reconstruction differs from network")

    # Average the native perturbation onto the actual common-wet blocks.
    native = torch.as_tensor(patterns["west"], dtype=torch.float64).flatten()
    weights = geom.common[0].flatten().double() * geom.area.flatten().double()
    totals = torch.zeros(302, dtype=torch.float64).scatter_add_(0, geom.block_index, native * weights)
    block = totals / geom.block_area[0].double().clamp_min(1e-30)
    block = block[None, :, None].expand(len(val), -1, 24)
    regional = g.readout(block)
    residual = float(regional.abs().max())
    impact = float(np.abs(np.einsum("nrc,rc->n", regional.numpy(), m)).max())
    if residual > 1e-6 or impact > 1e-5:
        raise ValueError("Western contrast changes an eight-region average for this mask")
    return dict(
        forecast=forecast,
        truncated=truncated,
        singular=singular,
        interventions=interventions,
        projection_ss=projection_ss,
        thermal=np.asarray(thermal),
        thermal_cut=np.asarray(thermal_cut),
        checks=np.array([error, residual, impact], dtype=np.float64),
    )
