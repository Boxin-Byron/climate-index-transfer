"""Static 5-degree geography and member-specific wet-area operators."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch


GRID_LAT, GRID_LON = 24, 72
N_CELLS = GRID_LAT * GRID_LON
N_BLOCKS, N_REGIONS = 302, 8


def _nonzero_denominator(area: torch.Tensor) -> torch.Tensor:
    return torch.where(area > 0, area, 1.0)


def _sum_by_block(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return x.new_zeros((*x.shape[:-1], N_BLOCKS)).scatter_add(-1, index.expand_as(x), x)


@dataclass(frozen=True)
class _Geometry:
    area: torch.Tensor  # [24,72], relative cell area
    block_index: torch.Tensor  # [1728]
    position: torch.Tensor  # [302,24], geometric block centers
    neighbor_index: torch.Tensor  # [302,K], padded with self
    edge_first: torch.Tensor  # native cell index of directed edge source
    edge_second: torch.Tensor  # native cell index of directed edge destination
    edge_slot: torch.Tensor  # corresponding flattened sparse-neighbor slot
    region_membership: torch.Tensor  # [8,1728], float 0 or 1
    native_position: torch.Tensor  # [1728,3], coordinates for G-B


@lru_cache(maxsize=1)
def _geometry() -> _Geometry:
    lat = torch.arange(-55.0, 65.0, 5.0, dtype=torch.float64)
    lon = torch.arange(0.0, 360.0, 5.0, dtype=torch.float64)
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    area = lat_grid.deg2rad().cos().float()

    # Longitude groups on the five equatorial rows contain 3, 1, or 3
    # consecutive native cells, respectively west of, inside, and east of
    # the 120E--280E band. Outside those rows the groups contain four cells.
    equatorial_lons = [[j, j + 1, j + 2] for j in range(0, 24, 3)]
    equatorial_lons += [[j] for j in range(24, 57)]
    equatorial_lons += [[j, j + 1, j + 2] for j in range(57, 72, 3)]
    outer_lons = [list(range(j, j + 4)) for j in range(0, 72, 4)]
    lat_bands = [list(range(0, 6)), list(range(6, 9))]
    lat_bands += [[i] for i in range(9, 14)]
    lat_bands += [list(range(14, 17)), list(range(17, 24))]

    block_map = torch.full((GRID_LAT, GRID_LON), -1, dtype=torch.long)
    centers = []
    for rows in lat_bands:
        lat_center = lat[rows].mean()
        lon_groups = equatorial_lons if len(rows) == 1 else outer_lons
        for cols in lon_groups:
            block_map[torch.tensor(rows)[:, None], torch.tensor(cols)] = len(centers)
            # Every group is contiguous and none crosses the periodic seam.
            centers.append(torch.stack((lat_center, lon[cols].mean())))
    assert len(centers) == N_BLOCKS and (block_map >= 0).all()
    angles = torch.stack(centers).deg2rad()
    harmonics = angles[:, None, :] * torch.arange(1, 7, dtype=angles.dtype)[None, :, None]
    position = torch.stack((harmonics.sin(), harmonics.cos()), dim=-1).flatten(1).float()

    ids = block_map.flatten().tolist()
    neighbors = [{i} for i in range(N_BLOCKS)]
    directed_edges = []
    for row in range(GRID_LAT):
        for col in range(GRID_LON):
            first = row * GRID_LON + col
            adjacent = [row * GRID_LON + (col + 1) % GRID_LON]
            if row + 1 < GRID_LAT:
                adjacent.append(first + GRID_LON)
            for second in adjacent:
                a, b = ids[first], ids[second]
                if a != b:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
                    directed_edges.extend(((first, second), (second, first)))
    ordered = [[i] + sorted(group - {i}) for i, group in enumerate(neighbors)]
    width = max(map(len, ordered))
    neighbor_index = torch.tensor(
        [group + [i] * (width - len(group)) for i, group in enumerate(ordered)], dtype=torch.long
    )
    lookup = [{neighbor: slot for slot, neighbor in enumerate(group)} for group in ordered]
    edge_first, edge_second = torch.tensor(directed_edges, dtype=torch.long).T
    edge_slot = torch.tensor(
        [ids[a] * width + lookup[ids[a]][ids[b]] for a, b in directed_edges], dtype=torch.long
    )

    pacific = (lon_grid >= 120) & (lon_grid <= 280)
    equator = (lat_grid.abs() <= 5) & pacific
    flanks = (lat_grid.abs() > 5) & (lat_grid.abs() <= 20) & pacific
    tropical = lat_grid.abs() <= 20
    regions = torch.stack(
        (
            equator & (lon_grid < 200),
            equator & (lon_grid >= 200),
            equator & (lon_grid >= 190) & (lon_grid <= 240),
            flanks & (lat_grid < 0),
            flanks & (lat_grid > 0),
            tropical & (lon_grid >= 40) & (lon_grid <= 110),
            tropical & (lon_grid >= 305) & (lon_grid <= 345),
        )
    )
    regions = torch.cat((regions, ~regions.any(dim=0, keepdim=True)))
    native_position = (
        torch.stack((lat_grid / 60.0, lon_grid.deg2rad().sin(), lon_grid.deg2rad().cos()), dim=-1)
        .reshape(N_CELLS, 3)
        .float()
    )
    return _Geometry(
        area,
        block_map.flatten(),
        position,
        neighbor_index,
        edge_first,
        edge_second,
        edge_slot,
        regions.flatten(1).float(),
        native_position,
    )


@dataclass(frozen=True)
class Grid:
    """Static geography and areas for a collection of member masks or a batch."""

    wet: torch.Tensor  # [B,2,24,72]
    common: torch.Tensor  # [B,24,72]
    block_area: torch.Tensor  # [B,302], common wet area
    block_valid: torch.Tensor  # [B,302]
    neighbor_active: torch.Tensor  # [B,302,K]
    region_block_area: torch.Tensor  # [B,8,302], common wet overlap area
    region_valid: torch.Tensor  # [B,8], usable for region attention
    region_position: torch.Tensor  # [B,8,3], common wet coordinate means
    _wet_area: torch.Tensor  # [B,2,1728]
    _region_area: torch.Tensor  # [B,2,8], per-variable wet area
    _pool_weight: torch.Tensor  # [B,3,1728], normalized within block
    _geo: _Geometry

    @property
    def area(self) -> torch.Tensor:
        return self._geo.area

    @property
    def block_index(self) -> torch.Tensor:
        return self._geo.block_index

    @property
    def position(self) -> torch.Tensor:
        return self._geo.position

    @property
    def neighbor_index(self) -> torch.Tensor:
        return self._geo.neighbor_index

    @property
    def region_membership(self) -> torch.Tensor:
        return self._geo.region_membership.bool().view(N_REGIONS, GRID_LAT, GRID_LON)

    def take(self, member: torch.Tensor) -> Grid:
        """Gather only mask-dependent rows, leaving fixed geography shared."""
        return Grid(
            self.wet.index_select(0, member),
            self.common.index_select(0, member),
            self.block_area.index_select(0, member),
            self.block_valid.index_select(0, member),
            self.neighbor_active.index_select(0, member),
            self.region_block_area.index_select(0, member),
            self.region_valid.index_select(0, member),
            self.region_position.index_select(0, member),
            self._wet_area.index_select(0, member),
            self._region_area.index_select(0, member),
            self._pool_weight.index_select(0, member),
            self._geo,
        )

    def wet_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Per-variable wet means of [B,T,2,24,72], retaining singleton axes."""
        weights = self._wet_area[:, None]
        values = x.flatten(-2).masked_fill(~self.wet[:, None].flatten(-2), 0.0)
        total = (values * weights).sum(dim=-1)
        return (total / _nonzero_denominator(weights.sum(dim=-1)))[..., None, None]

    def zonal_mean(self, x: torch.Tensor, width: int) -> torch.Tensor:
        """Three- or five-cell same-latitude mean over each variable's wet cells."""
        if width not in (3, 5):
            raise ValueError("zonal mean width must be 3 or 5")
        wet = self.wet[:, None]
        weighted = x.masked_fill(~wet, 0.0)
        # Factors of cos(latitude) cancel on a single latitude row.
        numerator, denominator = weighted, wet.to(dtype=x.dtype)
        for offset in range(1, width // 2 + 1):
            for shift in (-offset, offset):
                numerator = numerator + weighted.roll(shift, dims=-1)
                denominator = denominator + wet.roll(shift, dims=-1)
        return (numerator / _nonzero_denominator(denominator)).masked_fill(~wet, 0.0)

    def region_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Per-variable wet means of [B,T,2,24,72], returning [B,T,8,2]."""
        values = x.flatten(-2).masked_fill(~self.wet[:, None].flatten(-2), 0.0)
        weights = self._wet_area[:, None].to(x.dtype)
        total = (values * weights) @ self._geo.region_membership.T.to(x.dtype)
        means = total / _nonzero_denominator(self._region_area[:, None].to(x.dtype))
        return means.transpose(-1, -2)

    def region_broadcast(self, x: torch.Tensor, *, mixed: bool = False) -> torch.Tensor:
        """Write [B,T,8,2] values back on wet cells, averaging valid overlaps.

        Fixed temperature channels use each variable's region support. Learned
        mixed channels require common wet support in both region and cell.
        """
        valid = self.region_valid[:, None] if mixed else (self._region_area > 0)
        valid = valid[:, None]
        region = self._geo.region_membership.to(x.dtype)
        values = x.transpose(-1, -2).masked_fill(~valid, 0.0)
        numerator = values @ region
        denominator = valid.to(x.dtype) @ region
        wet = self.common[:, None, None] if mixed else self.wet[:, None]
        return (
            (numerator / _nonzero_denominator(denominator))
            .reshape(x.shape[0], x.shape[1], 2, GRID_LAT, GRID_LON)
            .masked_fill(~wet, 0.0)
        )

    def pool(self, x: torch.Tensor) -> torch.Tensor:
        """Pool [B,T,4 or 8,24,72] branch features to [B,T,302,C].

        The first two channels in each branch have their variable's individual
        wet support. The two mixed learned channels use common wet support.
        """
        channels = x.shape[-3]
        if channels not in (4, 8):
            raise ValueError("pool expects one or two four-channel branches")
        indices = [0, 1, 2, 2] * (channels // 4)
        weight = self._pool_weight[:, None, indices].to(x.dtype)
        values = x.flatten(-2).masked_fill(weight <= 0, 0.0)
        pooled = _sum_by_block(values * weight, self.block_index).transpose(-1, -2)
        return pooled.masked_fill(~self.block_valid[:, None, :, None], 0.0)

    def readout(self, x: torch.Tensor) -> torch.Tensor:
        """Average [B,302,C] block states within each wet region to [B,8,C]."""
        weights = self.region_block_area.to(x.dtype)
        weights = weights / _nonzero_denominator(weights.sum(dim=-1, keepdim=True))
        x = x.masked_fill(~self.block_valid[..., None], 0.0)
        return weights @ x


def compile_grid(wet: torch.Tensor) -> Grid:
    """Compile CPU boolean wet masks [M,2,24,72] once per source member set."""
    if (
        wet.device.type != "cpu"
        or wet.dtype != torch.bool
        or wet.ndim != 4
        or wet.shape[1:] != (2, GRID_LAT, GRID_LON)
        or wet.shape[0] == 0
    ):
        raise ValueError("wet must be a nonempty CPU boolean tensor [M,2,24,72]")
    wet = wet.clone()
    geo = _geometry()
    common = wet.all(dim=1)
    wet_area = wet.flatten(-2) * geo.area.flatten()
    common_area = common.flatten(-2) * geo.area.flatten()
    pool_area = torch.cat((wet_area, common_area[:, None]), dim=1)
    block_areas = _sum_by_block(pool_area, geo.block_index)
    block_area = block_areas[:, 2]
    block_valid = block_area > 0
    pool_weight = pool_area / _nonzero_denominator(block_areas[..., geo.block_index])

    edge_active = common.flatten(-2)[:, geo.edge_first] & common.flatten(-2)[:, geo.edge_second]
    width = geo.neighbor_index.shape[1]
    edge_counts = torch.zeros(wet.shape[0], N_BLOCKS * width, dtype=torch.int32)
    edge_counts.scatter_add_(1, geo.edge_slot.expand_as(edge_active), edge_active.to(torch.int32))
    neighbor_active = edge_counts.view(wet.shape[0], N_BLOCKS, width) > 0
    neighbor_active[..., 0] = block_valid

    region_area = wet_area @ geo.region_membership.T
    region_common = common_area[:, None] * geo.region_membership
    region_block_area = _sum_by_block(region_common, geo.block_index)
    region_common_area = region_common.sum(dim=-1)
    region_valid = (region_area > 0).all(dim=1) & (region_common_area > 0)
    region_position = (region_common @ geo.native_position) / _nonzero_denominator(
        region_common_area[..., None]
    )
    return Grid(
        wet,
        common,
        block_area,
        block_valid,
        neighbor_active,
        region_block_area,
        region_valid,
        region_position,
        wet_area,
        region_area,
        pool_weight,
        geo,
    )
