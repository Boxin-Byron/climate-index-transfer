"""A causal 120-month reference and six resolved coordinates per three-frame sample."""

from dataclasses import dataclass

import numpy as np
import torch

from ocean_cell.contract import require
from ocean_state import model, probe

ALL = tuple(range(21))
CAL = probe.TRAIN[::3]
INNER = tuple(i for i in probe.TRAIN if i not in CAL)
LATE = (114, 141)
RUNS = {"main": (ALL, (11, 141)), "inner": (INNER, probe.EARLY), "members": (probe.TRAIN, probe.EARLY)}
EVAL = {"cal": (CAL, probe.EARLY), "early": (ALL, probe.EARLY), "late": (ALL, LATE)}
SODA = ((11, 52), (57, 72), (77, 100))


@dataclass
class Sample:
    x: torch.Tensor
    background: torch.Tensor
    member: torch.Tensor
    y: torch.Tensor
    coords: torch.Tensor
    raw: torch.Tensor
    relative: torch.Tensor

    def __len__(self):
        return len(self.y)


def parts(x, background, member, geom):
    fields = []
    for start in range(0, len(x), 128):
        sl = slice(start, start + 128)
        fields.append(model.decompose(x[sl], background[sl], geom.take(member[sl])))
    return tuple(torch.cat(v) for v in zip(*fields))


def extract(source, geom, ids, span, lead, season):
    ids = tuple(ids)
    require(
        len(set(ids)) == len(ids) > 0 and min(ids) >= 0 and max(ids) < len(source.fields),
        "Invalid member support",
    )
    require(11 <= span[0] < span[1] <= source.labels.shape[1], "Invalid target support")
    origins = probe.calendar(lead, season, span)
    times = origins[:, None] + np.arange(-2, 1)
    require(
        origins[-1] < source.fields.shape[1] and (np.diff(origins) == 12).all(), "Causal window invalid"
    )
    member = torch.from_numpy(np.repeat(np.asarray(ids, dtype=np.int64), len(origins)))
    x = np.empty((len(ids), len(origins), 3, 2, 24, 72), np.float32)
    background = np.empty((len(ids), len(origins), 2, 24, 72), np.float32)
    for i, idx in enumerate(ids):
        series = source.fields[idx]
        x[i] = series[times]
        # Each row advances twelve months. Ten disjoint annual totals give a trailing mean.
        start = origins[0] - 134
        stop = origins[-1] - 14
        totals = series[start:stop].reshape(-1, 12, 2, 24, 72).sum(1, dtype=np.float64)
        shifted = np.lib.stride_tricks.sliding_window_view(totals, 10, axis=0)
        background[i] = shifted.sum(-1) / 120
    x = torch.from_numpy(x.reshape(-1, 3, 2, 24, 72))
    b = torch.from_numpy(background.reshape(-1, 2, 24, 72))
    y = torch.from_numpy(source.labels[list(ids), slice(*span), season - 1].reshape(-1).copy())
    require(y.dtype == torch.float32 and torch.isfinite(y).all(), "Invalid target")
    return Sample(x, b, member, y, *parts(x, b, member, geom))


def ridge(data):
    x = data.coords.numpy()
    y = data.y.double().numpy()
    mu = x.mean(0)
    sd = x.std(0)
    inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-8)
    z = (x - mu) * inv
    coef = np.linalg.solve(z.T @ z + len(y) * 0.01 * np.eye(6), z.T @ (y - y.mean())) * inv
    params = np.r_[y.mean() - mu @ coef, coef]
    require(np.isfinite(params).all(), "Invalid state coefficients")
    return params


def anchor(data, theta):
    return data.coords @ torch.from_numpy(theta[1:]) + float(theta[0])


def inputs(data, arm):
    if arm == "R":
        return data.x
    if arm in ("U", "UG"):
        return data.raw
    if arm in ("V", "VG"):
        return data.relative
    raise ValueError("Unknown predictor")


def summary(data):
    # A compact per-member check of the actual tensors, including every month and both variables.
    ids = torch.unique_consecutive(data.member)

    def moments(tensor):
        a = tensor.reshape(len(ids), -1)
        return torch.stack((a.mean(1), a.square().mean(1)), 1).numpy()

    return np.stack(
        [moments(v.double()) for v in (data.y, data.coords, data.background, data.raw, data.relative)], 1
    )
