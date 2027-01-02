"""Fixed, non-overlapping development folds. No historical hindcast reader here."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from ocean.data import Archive, SOURCES
from ocean.train import derive_torch_seed
from ocean_cell.contract import require
from ocean_cell.training import extract_cell

# Zero-based archive member indices, in file order.
HELD = (6, 13, 20)
TRAIN = tuple(i for i in range(21) if i not in HELD)
FOLDS = {
    "source": ("CMIP5", (2, 111), TRAIN),
    "late": ("CMIP5", (116, 141), TRAIN),
    "held_early": ("CMIP5", (2, 111), HELD),
    "held_late": ("CMIP5", (116, 141), HELD),
    "full": ("CMIP5", (2, 141), tuple(range(21))),
    "inner_fit": ("SODA", (2, 52), (0,)),
    "inner_check": ("SODA", (57, 72), (0,)),
    "outer_fit": ("SODA", (2, 72), (0,)),
    "outer_check": ("SODA", (77, 100), (0,)),
}


@dataclass(frozen=True)
class Cell:
    lead: int
    season: int  # first month of target, 1..12
    seed: int

    def __post_init__(self):
        for value, valid in ((self.lead, range(2, 24)), (self.season, range(1, 13)),
                             (self.seed, range(42, 47))):
            require(type(value) is int and value in valid, "Invalid forecast condition or seed")

    def rng(self, *tags) -> int:
        return derive_torch_seed(self.seed, "fusion-v1", self.lead, self.season, *tags)

    def months(self, row: int):
        start = 24 + row * 12 + self.season - 1
        last = start + 1 - self.lead
        return (last - 2, last - 1, last), (start, start + 1, start + 2)


def calendar(name: str, indices):
    first = SOURCES[name].origin_year
    return [f"{first + i // 12:04d}-{1 + i % 12:02d}" for i in indices]


def check_windows():
    """Compare the latest fit target against the earliest subsequent input over all cells."""
    require(set(TRAIN).isdisjoint(HELD) and len(TRAIN) == 18, "Member split")
    result = {}
    for fit, check in (("source", "late"), ("inner_fit", "inner_check"), ("outer_fit", "outer_check")):
        name, (a, b), members = FOLDS[fit]
        other, (c, d), later_members = FOLDS[check]
        spec = SOURCES[name]
        require(name == other and members == later_members and 0 <= a < b <= c < d <= spec.rows,
                "Fold crosses archives or members")
        last = Cell(2, 12, 42).months(b - 1)[1][-1]
        first = Cell(23, 1, 42).months(c)[0][0]
        require(last < first, "Overlapping input and target spans")
        result[fit] = first - last - 1
    return result


def examples(archive: Archive, fold: str, cell: Cell):
    name, bounds, members = FOLDS[fold]
    require(archive.name == name, "Wrong archive for fold")
    spec = SOURCES[name]
    require(archive.labels.shape == (spec.members, spec.rows, 12), "Archive shape mismatch")
    # Reuse the archive's original three-month labels and causal window construction.
    data = extract_cell(archive, bounds, cell)
    take = np.flatnonzero(np.isin(data.member, members))
    index = torch.from_numpy(take)
    rows, group = data.row[take], data.member[take]
    size = bounds[1] - bounds[0]
    require(np.array_equal(group, np.repeat(members, size)), "Invalid member order")
    require(np.array_equal(rows, np.tile(np.arange(*bounds), len(members))), "Invalid years")
    origin = data.origin[take]
    require(np.array_equal(origin, 12 * (rows + 2) + cell.season - cell.lead), "Month alignment")
    x, wet = data.x[index], data.wet[index]
    require(torch.all(wet.flatten(2).any(2)).item(), "An input channel has no ocean cells")
    require(not x.masked_select(~wet[:, None]).count_nonzero().item(), "Unexpected dry-cell signal")
    return replace(data, x=x, wet=wet, y=data.y[index], member=torch.from_numpy(group),
                   row=rows, origin=origin)


def source_rms(data):
    """RMS for each variable, giving equal weight to the 18 source members."""
    require(np.array_equal(data.member.numpy(), np.repeat(TRAIN, 109)) and
            np.array_equal(data.row, np.tile(np.arange(2, 111), len(TRAIN))),
            "RMS may only use the source fitting fold")
    energy = []
    for frames, mask in zip(data.x.split(109), data.wet.split(109)):
        require(torch.equal(mask, mask[:1].expand_as(mask)), "Mask changed across years")
        # At a fixed lead and target season windows are disjoint across years.
        values = frames.double().square().sum(dim=(0, 1, 3, 4))
        energy.append(values / (mask[0].sum(dim=(1, 2)) * 109 * 3))
    scale = torch.stack(energy).mean(dim=0).sqrt().float()
    require(bool(torch.isfinite(scale).all() and (scale > 0).all()), "Invalid input scales")
    return scale


def normalized(data, scale):
    require(scale.shape == (2,) and bool(torch.isfinite(scale).all() and (scale > 0).all()),
            "Invalid input scales")
    return replace(data, x=data.x / scale.view(1, 1, 2, 1, 1))
