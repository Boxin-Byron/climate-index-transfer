"""Candidate member-local low-frequency input perturbations, without targets."""

import numpy as np
import torch

YEARS = 139
BLOCKS = np.array_split(np.arange(YEARS), 9)
BLOCK_OF = np.concatenate([np.full(len(block), i, dtype=np.int64) for i, block in enumerate(BLOCKS)])


def taper():
    lat = np.arange(-55, 65, 5, dtype=np.float64)[:, None]
    lon = np.arange(0, 360, 5, dtype=np.float64)[None, :]
    distance = np.maximum.reduce(
        np.broadcast_arrays(np.abs(lat) - 5, 120 - lon, lon - 280, np.zeros((24, 72)))
    )
    return np.clip(distance / 10, 0, 1)


def groups():
    lat = np.abs(np.arange(-55, 65, 5))[:, None]
    lon = np.arange(0, 360, 5)[None, :]
    pacific = (lon >= 120) & (lon <= 280)
    equator = (lat <= 5) & pacific
    flanks = (lat > 5) & (lat <= 20) & pacific
    return np.stack((equator, flanks, ~(equator | flanks)))


def _members(member):
    if not isinstance(member, np.ndarray) or member.dtype != np.int64 or member.ndim != 1:
        raise ValueError("member must be a one-dimensional int64 array")
    if len(member) == 0 or len(member) % YEARS:
        raise ValueError("expected complete 139-year member segments")
    groups = member.reshape(-1, YEARS)
    ids = groups[:, 0]
    if (ids < 0).any() or len(np.unique(ids)) != len(ids) or not np.all(groups == ids[:, None]):
        raise ValueError("members must form distinct consecutive segments")
    return ids


def templates(x, member, wet):
    ids = _members(member)
    if (
        not torch.is_tensor(x)
        or x.device.type != "cpu"
        or x.dtype != torch.float32
        or tuple(x.shape) != (len(member), 3, 2, 24, 72)
    ):
        raise ValueError("invalid input tensor")
    if (
        not torch.is_tensor(wet)
        or wet.device.type != "cpu"
        or wet.dtype != torch.bool
        or tuple(wet.shape) != (len(member), 2, 24, 72)
    ):
        raise ValueError("invalid wet mask")
    weights = taper()
    result = np.empty((len(ids), 9, 2, 24, 72), dtype=np.float32)
    for i in range(len(ids)):
        start = i * YEARS
        mask = wet[start].numpy()
        if not torch.all(wet[start : start + YEARS] == wet[start]):
            raise ValueError("member mask changes across samples")
        values = x[start : start + YEARS].numpy()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite input")
        for j, block in enumerate(BLOCKS):
            result[i, j] = values[block].mean(axis=(0, 1), dtype=np.float64) * weights * mask
    return torch.from_numpy(result)


def plan(key, epoch, member):
    ids = _members(member)
    if type(epoch) is not int or epoch < 1:
        raise ValueError("epoch must be a positive integer")
    draws = np.full((len(member), 2), -1, dtype=np.int64)
    for i, member_id in enumerate(ids):
        rng = np.random.default_rng(key.random_seed("shift", "perturb", epoch, int(member_id)))
        for year, block in enumerate(BLOCK_OF):
            if rng.random() < 0.5:
                allowed = np.flatnonzero(np.abs(np.arange(9) - block) > 1)
                draws[i * YEARS + year] = rng.choice(allowed, size=2, replace=False)
    return draws


def apply(x, bank, draws, idx):
    if (
        not torch.is_tensor(x)
        or x.device.type != "cpu"
        or x.dtype != torch.float32
        or x.ndim != 5
        or tuple(x.shape[1:]) != (3, 2, 24, 72)
        or x.shape[0] % YEARS
    ):
        raise ValueError("invalid full input tensor")
    if (
        not torch.is_tensor(bank)
        or bank.device.type != "cpu"
        or bank.dtype != torch.float32
        or tuple(bank.shape) != (len(x) // YEARS, 9, 2, 24, 72)
    ):
        raise ValueError("invalid template bank")
    if not isinstance(draws, np.ndarray) or draws.dtype != np.int64 or draws.shape != (len(x), 2):
        raise ValueError("invalid draw plan")
    blocks = np.tile(BLOCK_OF, len(x) // YEARS)
    a, b = draws[:, 0], draws[:, 1]
    idle = (a == -1) & (b == -1)
    valid = (
        (a >= 0)
        & (a < 9)
        & (b >= 0)
        & (b < 9)
        & (a != b)
        & (np.abs(a - blocks) > 1)
        & (np.abs(b - blocks) > 1)
    )
    if not np.all(idle | valid):
        raise ValueError("invalid donor selection")
    if (
        not torch.is_tensor(idx)
        or idx.device.type != "cpu"
        or idx.dtype != torch.long
        or idx.ndim != 1
        or (len(idx) and (int(idx.min()) < 0 or int(idx.max()) >= len(x)))
    ):
        raise ValueError("invalid batch indices")
    out = x[idx].clone()
    selected = draws[idx.numpy()]
    active = selected[:, 0] >= 0
    if active.any():
        positions = torch.from_numpy(np.flatnonzero(active))
        members = idx[positions] // YEARS
        pairs = selected[active]
        offset = bank[members, pairs[:, 0]] - bank[members, pairs[:, 1]]
        out[positions] += offset[:, None]
    return out
