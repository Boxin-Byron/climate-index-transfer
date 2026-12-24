"""Seasonal field regression with local temporal gates and global spatial pooling."""

import math

import torch
from torch import nn


class FieldAttention(nn.Module):
    """Predict one index from [batch, oldest-to-newest month, SST/T300, lat, lon]."""

    def __init__(self, months=3, *, interaction=True):
        super().__init__()
        if months not in (3, 6, 12):
            raise ValueError("months must be 3, 6 or 12")
        self.months = months
        self.interaction = interaction
        # No overlap or padding: 4 x 6 grid points per token, 6 x 12 tokens per map.
        self.patches = nn.Conv2d(2, 16, kernel_size=(4, 6), stride=(4, 6), bias=False)
        self.global_embed = nn.Linear(2, 16)
        self.lag = nn.Parameter(torch.empty(months, 16))
        nn.init.normal_(self.lag, std=0.2)
        self.calendar = nn.Linear(2, 16, bias=False)
        self.geography = nn.Linear(4, 16, bias=False)
        self.time_gate = nn.Linear(16, 4, bias=False)
        self.space_gate = nn.Linear(16, 4, bias=False)
        self.values = nn.Linear(16, 8, bias=False)
        self.spatial_head = nn.Sequential(nn.Linear(72 * 8, 96), nn.Tanh(), nn.Linear(96, 1))
        self.global_head = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))

        angle = torch.arange(12, dtype=torch.float32) * (math.pi / 6)
        self.register_buffer("phase", torch.stack([angle.sin(), angle.cos()], dim=1))
        # Centres of the archive's grid-point blocks, ordered latitude then longitude.
        lat = torch.deg2rad(torch.arange(6) * 20.0 - 47.5).repeat_interleave(12)
        lon = torch.deg2rad(torch.arange(12) * 30.0 + 12.5).repeat(6)
        self.register_buffer("coords", torch.stack(
            [lat.sin(), lat.cos(), lon.sin(), lon.cos()], dim=1))

    def _pool_time(self, z, season):
        # Four content-dependent distributions over lags, one per four channels.
        context = z + self.lag[None, :, None] + season[:, None, None]
        weights = self.time_gate(torch.tanh(context)).softmax(dim=1)
        v = z.unflatten(-1, (4, 4))
        return (weights.unsqueeze(-1) * v).sum(dim=1).flatten(-2)

    def _encode(self, frames):
        return self.patches(frames).flatten(2).transpose(1, 2)

    def forward(self, x, month):
        if x.ndim != 5 or tuple(x.shape[1:]) != (self.months, 2, 24, 72):
            raise ValueError(f"Expected [B, {self.months}, 2, 24, 72]")
        if month.shape != (len(x),) or month.dtype != torch.long:
            raise ValueError("month must be a torch.long vector with one entry per sample")
        # index_select rejects negative as well as out-of-range month indices.
        season = self.calendar(self.phase.index_select(0, month))
        ocean = self.global_embed(x.mean(dim=(-2, -1))).unsqueeze(2)
        if self.interaction:
            patches = self._encode(x.flatten(0, 1)).unflatten(0, (len(x), self.months))
            pooled = self._pool_time(torch.cat((ocean, patches), dim=2), season)
            global_state, local = pooled[:, 0], pooled[:, 1:]
        else:
            # Additive control: neither head can recover which region changed when.
            # Pool raw fields BEFORE nonlinearities. Keep every trainable layer active.
            global_state = self._pool_time(ocean, season)[:, 0]
            local = self._encode(x.mean(dim=1))

        context = local + self.geography(self.coords) + season[:, None]
        gates = self.space_gate(torch.tanh(context)).softmax(dim=1)
        # Each head gates two values. Unit-mean gates keep a uniform map at natural scale.
        values = self.values(local).unflatten(-1, (4, 2))
        field = (72 * gates.unsqueeze(-1) * values).flatten(1)
        return (self.spatial_head(field) + self.global_head(global_state)).squeeze(-1)
