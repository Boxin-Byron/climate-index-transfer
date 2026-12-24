import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from netCDF4 import Dataset

from NeuralOTA.NeuralOTA import NeuralOTA
from XRO_Coupler.XRO_Coupler import XROCoupler

class DeepENSO(nn.Module):
    def __init__(self, in_channels=21, out_channels=21, depths=None, land_mask=None, total_lead=30):
        super(DeepENSO, self).__init__()
        self.neural_ota = NeuralOTA(in_channels=in_channels, out_channels=out_channels)
        self.ro_coupler = XROCoupler(depths=depths, land_mask=land_mask)
        self.total_lead = total_lead

    def forward(self, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
            Rollout from time 1 to lead.

            * x0: (batch, depth, lat, lon).
            * Returns tuple:
              - maps: (batch, lead, depth, lat, lon)
              - ro: (batch, lead, N_ro_modes)
        """
        maps = []
        ros = []
        inp = x0
        for _ in range(self.total_lead):
            out_patterns = self.neural_ota(inp)
            out_map = out_patterns
            out_ro = self.ro_coupler(out_map)
            maps.append(out_map)
            ros.append(out_ro)
            inp = out_map

        maps = torch.stack(maps, dim=1)
        ros = torch.stack(ros, dim=1)
        return maps, ros


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.mps.is_available() else "cpu")
    model = DeepENSO().to(device)
    # print(model)
    x0 = torch.randn(1, 21, 32, 72).to(device)
    a, b = model(x0)
    print(a.shape, b.shape)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")
