"""Frozen branch interventions and thermal diagnostics on the SODA development span."""

from __future__ import annotations

import itertools

import numpy as np
import torch

from ocean import perturb
from ocean_cell.contract import require
from ocean_geo import contract as c

SHIFTS = (5, -5, 11, -11)
PATHS = (
    "local",
    "second",
    "local_physical",
    "local_learned",
    "second_physical",
    "second_learned",
    "local_conditional",
    "second_conditional",
)
PROJECTION_RIDGE = 0.1
HEAT = 0.2
THERMAL = ("heat_plus", "heat_minus", "tilt_plus", "tilt_minus")


def projected_residual(x_fit, y_fit, x_val, y_val):
    """Predict 12 monthly features of one branch from the other, block by block.

    Fit only on the 70 earlier years. Never regress on the validation targets.
    """
    n, nv = len(x_fit), len(x_val)
    require(
        x_fit.shape == y_fit.shape
        and x_val.shape == y_val.shape
        and x_fit.shape[1:] == x_val.shape[1:]
        and x_fit.shape[1] == 3
        and x_fit.shape[-1] == 4,
        "Expected three months by four channels",
    )

    def blocks(v):
        return v.transpose(2, 0, 1, 3).reshape(v.shape[2], len(v), 12).astype(np.float64)

    x, y, v, u = (blocks(q) for q in (x_fit, y_fit, x_val, y_val))
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)

    def scaled(a):
        return np.divide(a - xm, sd, out=np.zeros_like(a), where=sd > c.CONFIG["scale_floor"])

    z = scaled(x)
    trans = z.transpose(0, 2, 1)
    w = np.linalg.solve(trans @ z / n + PROJECTION_RIDGE * np.eye(12), trans @ (y - ym) / n)
    pred = ym + scaled(v) @ w
    require(np.isfinite(pred).all(), "Nonfinite conditional branch projection")
    residual = u - pred
    # Expose both SSEs for an honest validation diagnostic of projection quality.
    ss = np.array([np.sum(residual**2), np.sum((u - ym) ** 2)])
    return residual.reshape(-1, nv, 3, 4).transpose(1, 2, 0, 3).copy(), ss


def shifted(local, second, residuals, path, amount):
    """A positive shift is torch.roll along the year dimension, over all three months."""
    require(path in PATHS and amount in SHIFTS, "Unexpected branch or shift")
    require(
        local.shape == second.shape and local.shape[1] == 3 and local.shape[-1] == 4, "Bad branch layout"
    )
    which = 0 if path.startswith("local") else 1
    result = [local, second]
    y = result[which]
    if path.endswith("conditional"):
        v = residuals[which]
        require(v.shape == y.shape, "Unexpected residual layout")
        result[which] = (y.double() - v + torch.roll(v, shifts=amount, dims=0)).to(y.dtype)
    elif path.endswith("physical") or path.endswith("learned"):
        s = slice(0, 2) if path.endswith("physical") else slice(2, 4)
        changed = y.clone()
        changed[..., s] = torch.roll(y[..., s], shifts=amount, dims=0)
        result[which] = changed
    else:
        result[which] = torch.roll(y, shifts=amount, dims=0)
    return tuple(result)


def thermal_patterns(soda):
    domain = perturb.make_box_mask(soda.lat, soda.lon, -5, 5, 190, 240)
    weights = perturb.normalized_area_weights(soda.lat, domain & soda.wet[0, 0])
    p = perturb.build_perturbation_patterns(soda.lat, soda.lon, soda.wet[0, 1], delta=HEAT)
    return {k: p[k + "_unit"] for k in ("heat", "tilt")}, weights


def thermal_inputs(x, patterns):
    result = []
    for shape, sign in itertools.product(("heat", "tilt"), (1, -1)):
        arr = perturb.apply_t300_perturbation(x.numpy(), patterns[shape], sign * HEAT)
        require(np.array_equal(arr[:, :, 0], x[:, :, 0].numpy()), "Unexpected SST change")
        result.append(torch.from_numpy(arr))
    return result


def paired_inputs(net, samples, geom):
    output = []
    for offset in range(0, len(samples), c.CONFIG["batch"]):
        sl = slice(offset, offset + c.CONFIG["batch"])
        g = geom.take(torch.from_numpy(samples.member[sl]))
        output.append(net.branches(samples.x[sl], g))
    return tuple(torch.cat(p, dim=0) for p in zip(*output))


def diagnostics(net, fit_pair, val_pair, g, adjustment):
    f0, f1 = (q.numpy() for q in fit_pair)
    v0, v1 = (q.numpy() for q in val_pair)
    residuals = []
    quality = []
    for args in ((f1, f0, v1, v0), (f0, f1, v0, v1)):
        residual, ss = projected_residual(*args)
        residuals.append(torch.from_numpy(residual))
        quality.append(ss)
    preds = np.empty((len(PATHS), len(SHIFTS), len(v0)), np.float64)
    for i, path in enumerate(PATHS):
        for j, amount in enumerate(SHIFTS):
            local, second = shifted(*val_pair, residuals, path, amount)
            z = net.features(local, second, g)
            f = net.readout(z).squeeze(-1).numpy()
            preds[i, j] = adjustment.apply(f, z.numpy())
    return preds, np.stack(quality)


def controlled_temperature(net, val_x, g, patterns, correction):
    rows = []
    for x in thermal_inputs(val_x, patterns):
        z = net.features(*net.branches(x, g), g)
        source = net.readout(z).squeeze(-1).numpy()
        rows.append(correction.apply(source, z.numpy()))
    return np.stack(rows)
