import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from netCDF4 import Dataset


from NeuralOTA.NeuralOTA import NeuralOTA

class XROCoupler(nn.Module):
    """
        XROCoupler extracts climate mode indices from the output of NeuralOTA.

        It supports three models: XRO, NRO, and LRO. Given a 4D tensor (batch, depth, lat, lon) [batch is actually shuffled time],
        it computes spatial averages over predefined regions associated with different
        ocean-atmosphere modes (e.g., Niño3.4, OHCA, NPMM). For the OHCA index, it performs
        trapezoidal integration over the vertical layers to represnt the 20°C isotherm depth anomaly.

        In XRO mode, it outputs 10 indices derived from 13 regional averages and their
        dipole combinations.
    """

    def __init__(self, depths=None, land_mask=None):
        super().__init__()

        if depths is None:
            depths = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
                      180, 210, 240, 270, 300]
        # Create a non-trainable tensor named depths in the module and save it as part of the model state
        # it moves with .to(device) or .cuda()
        self.register_buffer("depths", torch.tensor(depths, dtype=torch.float32))

        if land_mask is None:
            # The values in the land_mask should be (lat, lon):
                # *** 1.0 where you want to include points
                # *** 0.0 where you want to exclude them
            landsea_mask_data = Dataset('../LandSeaMask/new_landsea_mask_5deg.nc')
            tgt_mask = landsea_mask_data.variables['mask'][11:43, :]
            land_mask = np.where(np.isnan(tgt_mask), 0.0, 1.0)

        self.register_buffer("land_mask", torch.tensor(land_mask, dtype=torch.float32))

        self.climate_modes_range = (
            # [[ocean vertical layers], [lat_range], [lon_range]] for cliamte modes in NeuralOTA outputs
            # Output global map has 21 vertical layers:[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
            #                                           180, 210, 240, 270, 300] (21)
            # Map latitude ranges from 35°N to 40°S. From 35°N to 10°N and from 10°S to 40°S, the interval is 5°.
            #              Between 10°N and 10°S, the interval is 1°. There are 32 values in total. (32)
            # Map longitude ranges from 25°E (start) to 180°W (middle) to 20°E (end) at intervals of 5° (72)
            # Map shape: (Batch, 21, 32, 72), which is also the input shape of NeuralOTA

            # Niño3.4: 5°S–5°N, 170°–120°W
            [[0, 1], [10, 21], [33, 44]],
            # OHCA (we replace 20°C thermocline depth anomaly with OHCA(T300)): 5°S–5°N, 120°E–80°W
            [[0, len(depths)], [10, 21], [19, 52]],
            # NPMM: 10°-25°N, 160°-120°W
            [[0, 1], [2, 6], [35, 44]],
            # SPMM: 25°-15°S, 110°-90°W
            [[0, 1], [26, 29], [45, 50]],
            # IOBW: 20°S–20°N, 40°–100°E
            [[0, 1], [3, 28], [3, 16]],
            # IOD_W: 10°S–10°N, 50°–70°E
            [[0, 1], [5, 26], [5, 10]],
            # IOD_E: 10°S–0°, 90°–110°E
            [[0, 1], [15, 26], [13, 18]],
            # SIOD_W: 25°–10°S, 65°–85°E
            [[0, 1], [25, 29], [5, 13]],
            # SIOD_E: 30°–5°S, 90°–120°E
            [[0, 1], [20, 30], [13, 20]],
            # NTA: 5°–25°N, 55°–15°W
            [[0, 1], [2, 11], [56, 65]],
            # ALT3: 3°S–3°N, 20°W–0°
            [[0, 1], [12, 19], [63, 68]],
            # SASD_W: 40°–30°S, 30°W–10°W
            [[0, 1], [29, 32], [61, 66]],
            # SASD_E: 15°–25°S, 20°W–0°
            [[0, 1], [26, 29], [63, 68]],
        )

    @ staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor, dims):
        while mask.dim() < values.dim():
            mask = mask.unsqueeze(0)
        masked_vals = values * mask
        count = mask.sum(dim=dims).clamp_min(1)
        return masked_vals.sum(dim=dims) / count

    def _mode_value(self, idx: int, sub_x: torch.Tensor, sub_mask: torch.Tensor | None) -> torch.Tensor:
        """
            Return one index for one climate mode.

            * sub_x has shape (batch, depth, lat, lon).
            * For OHCA (idx == 1) we use depth‑weighted trapezoid integration,
              then divide by total depth so the result is an average.
            * All other modes use the simple mean across depth and area.
            * land is masked when calculating the cliamte index if land_mask in not None.
        """
        if idx == 1:  # OHCA
            # integrate along depth then divide by total depth
            integ = torch.trapz(sub_x, self.depths, dim=1) / self.depths[-1]  # (batch, lat, lon)
            return self._masked_mean(integ, sub_mask, dims=(1, 2)) # (batch,)

        return self._masked_mean(sub_x, sub_mask, dims=(1, 2, 3)) # (batch,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        mode_vals = []
        for idx, (layer, lat, lon) in enumerate(self.climate_modes_range):
            region = x[:, slice(*layer), slice(*lat), slice(*lon)]
            region_mask = self.land_mask[slice(*lat), slice(*lon)].to(region.dtype)
            mode_vals.append(self._mode_value(idx, region, region_mask))

        mt = torch.stack(mode_vals, dim=1)

        # IOD west − east
        iod = mt[:, 5] - mt[:, 6]
        # SIOD west − east
        siod = mt[:, 7] - mt[:, 8]
        # SASD west - east
        sasd = mt[:, 11] - mt[:, 12]

        ro_vals = torch.cat([
            mt[:, 0].unsqueeze(1),  # Niño3.4
            mt[:, 1].unsqueeze(1),  # OHCA(0-300m)
            mt[:, 2].unsqueeze(1),  # NPMM
            mt[:, 3].unsqueeze(1),  # SPMM
            mt[:, 4].unsqueeze(1),  # IOBW
            iod.unsqueeze(1),  # IOD
            siod.unsqueeze(1),  # SIOD
            mt[:, 9].unsqueeze(1),  # NTA
            mt[:, 10].unsqueeze(1),  # ATL3
            sasd.unsqueeze(1)  # SASD
        ], dim=1)  # (batch, 10)

        return ro_vals