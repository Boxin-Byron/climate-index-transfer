"""Read-only sensitivity check using saved post-transfer weights and a fixed earlier climatology."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from audit_ham import SEASONS, netcdf_path, paired_intervals, scores


def frozen_network(width, hidden):
    from torch import nn

    # Preserve channel order and flatten order for the archived state_dicts.
    return nn.Sequential(
        nn.Conv2d(6, width, (8, 4), padding="same"), nn.Tanh(), nn.MaxPool2d(2),
        nn.Conv2d(width, width, (4, 2), padding="same"), nn.Tanh(), nn.MaxPool2d(2),
        nn.Conv2d(width, width, (4, 2), padding="same"), nn.Tanh(), nn.Flatten(),
        nn.Linear(108 * width, hidden), nn.Tanh(), nn.Linear(hidden, 1),
    )


def replay(root, device):
    import torch

    with netcdf_file(netcdf_path(root, "GODAS.input*.nc"), mmap=False) as nc:
        x = np.stack([nc.variables[k][:] for k in ("sst", "t300")], axis=1).astype("f4")
    with netcdf_file(netcdf_path(root, "GODAS.label.12mon*.nc"), mmap=False) as nc:
        y = nc.variables["pr"][:, :, 0, 0].astype(float)
    # Row zero ends in Dec 1982. The final 12 months of rows 0..9 cover 1982–1991.
    clim = x[:10, :, 24:].mean(0, dtype=float)
    y_clim = y[:10].mean(0)
    # The last calibration target ends in Feb 1992. First tested input starts in May 1992.
    test = 1993 - 1982
    results, max_difference = [], 0.0
    for j, season in enumerate(SEASONS):
        ix = np.arange(j + 16, j + 19)
        raw = x[:, :, ix]
        past = (raw - clim[:, ix % 12]).astype("f4")
        tensors = [torch.tensor(a.reshape(36, 6, 24, 72).transpose(0, 1, 3, 2), device=device)
                   .contiguous(memory_format=torch.channels_last) for a in (raw, past)]
        files = sorted((root / "results" / "lead07_ensemble" / season).glob("C*H*_seed*.json"))
        assert len(files) == 12
        runs = []
        for f in files:
            meta = json.loads(f.read_text(encoding="utf-8"))
            assert meta["season"] == season and meta["lead"] == 7
            np.testing.assert_array_equal(meta["truth"], y[2:, j])
            model = frozen_network(meta["c"], meta["h"]).to(device, memory_format=torch.channels_last)
            model.load_state_dict(torch.load(f.with_suffix(".pt"), weights_only=True, map_location="cpu"))
            model.eval()
            pair = np.stack([model(t).flatten().cpu().numpy().astype(float) for t in tensors])
            max_difference = max(max_difference, abs(pair[0, 2:] - meta["SODA"]).max())
            runs.append(pair[:, test:])
        results.append(np.mean(runs, axis=0))
    print("device, largest original-replay error", device, max_difference)
    pred = np.stack(results, axis=1)
    obs = y[test:].T
    print("diagnostic only, input shift alone / target shift alone",
          scores(np.stack([pred[1], pred[0] + y_clim[:, None]]), obs).mean(1))
    # Put both forecasts on the original target scale for the paired comparison.
    pred[1] += y_clim[:, None]
    print("1993–2017 original versus earlier climatology, mean r and RMSE", scores(pred, obs).mean(1))
    print("paired change (early minus original), 95% intervals", paired_intervals(pred, obs, 3))
    print("RMS prediction difference", np.sqrt(np.mean((pred[1] - pred[0])**2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    archive = args.root / "results" / "lead07_ensemble"
    members = sorted(archive.glob("*/C*H*_seed*.json"))
    if len(members) != 144 or not all(p.with_suffix(".pt").is_file() for p in members):
        parser.error("Replay needs 144 archived JSON/PT pairs. For scores without weights, "
                     "run python replication/check_defense_numbers.py.")
    import torch

    torch.set_num_threads(2)
    with torch.inference_mode():
        replay(args.root, args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
