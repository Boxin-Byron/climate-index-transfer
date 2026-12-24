"""PyTorch replication of a single Ham CNN. Training requires a new output directory."""
import argparse
import json
from pathlib import Path

import numpy as np

from _archive import DATA, YEARS, new_directory, unique


def samples(name, lead=7, season=12, *, data_dir=DATA, device=None):
    import torch
    from scipy.io import netcdf_file

    if not (2 <= lead <= 23 and 1 <= season <= 12):
        raise ValueError("Expected lead 2–23 and target season 1–12 (JFM–DJF)")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    start = 23 - lead + season - 1
    with netcdf_file(unique(data_dir, name + ".input.*mon*.nc")) as f:
        fields = ("sst1" if name == "CMIP5" else "sst", "t300")
        x = np.concatenate([f.variables[k].data[:, start:start+3] for k in fields], axis=1).astype("f4")
    with netcdf_file(unique(data_dir, name + ".label.*mon*.nc")) as f:
        y = f.variables["pr"].data[:, season-1, 0, 0].astype("f4")
    assert x.shape == (len(y), 6, 24, 72) and np.isfinite(x).all() and np.max(abs(x)) < 100
    assert np.isfinite(y).all() and np.max(abs(y)) < 100
    xx = torch.tensor(x.transpose(0, 1, 3, 2), device=device).contiguous(memory_format=torch.channels_last)
    return xx, torch.tensor(y, device=device)


def network(c=30, h=30, *, device=None):
    import torch
    from torch import nn

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    layers = []
    for i in range(3):
        layers.extend([nn.Conv2d(6 if i == 0 else c, c, (8, 4) if i == 0 else (4, 2), padding="same"), nn.Tanh()])
        if i < 2:
            layers.append(nn.MaxPool2d(2))
    model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(108*c, h), nn.Tanh(), nn.Linear(h, 1))
    for p in model.parameters():
        if p.ndim > 1:
            nn.init.normal_(p)
        else:
            nn.init.uniform_(p, -.01, .01)
    expected = {(30, 30): 117511, (30, 50): 182351, (50, 30): 211811, (50, 50): 319851}
    assert sum(p.numel() for p in model.parameters()) == expected[c, h]
    return model.to(device, memory_format=torch.channels_last)


def fit(data, c=30, h=30, seed=42, epochs=700):
    import torch

    torch.manual_seed(seed)
    model = network(c, h, device=data["CMIP5"][0].device)
    # Match TF1 RMSProp: mean square initialized to one, state retained during transfer.
    params = list(model.parameters())
    rms = [torch.ones_like(p) for p in params]

    def train(name, n_epochs, bs):
        x, y = data[name]
        for _ in range(n_epochs):
            # The original template drops the incomplete final batch in every epoch.
            for start in range(0, len(x) - bs + 1, bs):
                model.zero_grad(set_to_none=True)
                loss = (model(x[start:start+bs]).flatten() - y[start:start+bs]).square().mean()
                loss.backward()
                with torch.no_grad():
                    grads = [p.grad for p in params]
                    torch._foreach_mul_(rms, .9)
                    torch._foreach_addcmul_(rms, grads, grads, value=.1)
                    denom = torch._foreach_sqrt(torch._foreach_add(rms, 1e-10))
                    torch._foreach_addcdiv_(params, grads, denom, value=-.005)

    xx, yy = data["GODAS"]
    truth = yy[2:].cpu().numpy()
    pred = {}
    for name, n_epochs, batch in [("CMIP5", epochs, 400), ("SODA", 20, 20)]:
        train(name, n_epochs, batch)
        with torch.no_grad():
            a = model(xx).flatten()[2:].cpu().numpy()
        assert len(a) == 34 and np.isfinite(a).all()
        pred[name] = a.tolist()
    return model, truth, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for a 700-epoch DJF run")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = new_directory(args.out)
    inputs = {name: samples(name, data_dir=args.data_dir, device=device) for name in ("CMIP5", "SODA", "GODAS")}
    model, truth, pred = fit(inputs)
    for name, values in pred.items():
        a = np.array(values)
        print(device, name, "r", np.corrcoef(a, truth)[0, 1], "rmse", np.sqrt(np.mean((a-truth)**2)))
    record = dict(year=YEARS, truth=truth.tolist(), **pred)
    (out / "winter.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    torch.save(model.state_dict(), out / "winter_C30H30.pt")


if __name__ == "__main__":
    main()
