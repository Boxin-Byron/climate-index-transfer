"""Single-seed CPU experiment. Save all states before opening the evaluation set."""
import argparse
import csv
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch
from torch import nn
import torch.nn.functional as F

from windows import LEAD, SEASONS, samples


class ConvStep(nn.Module):
    """Periodic in longitude; latitude is not periodic."""
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Conv2d(n_in, n_out, (3, 5), stride=2, padding=(1, 0))

    def forward(self, x):
        return F.silu(self.conv(F.pad(x, (2, 2, 0, 0), mode="circular")))


class Forecast(nn.Module):
    def __init__(self, temporal="lstm"):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvStep(2, 8), ConvStep(8, 12), nn.Flatten(),
            nn.Linear(12 * 6 * 18, 32), nn.Tanh(),
        )
        angle = torch.arange(12, dtype=torch.float32) * (math.pi / 6)
        self.register_buffer("phase", torch.stack([angle.sin(), angle.cos()], dim=1))
        self.temporal = temporal
        if temporal == "lstm":
            self.sequence = nn.LSTM(34, 32, batch_first=True)
            self.head = nn.Linear(32, 1)
        elif temporal == "mlp":
            # Approximate the LSTM parameter budget while removing recurrence.
            self.sequence = nn.Sequential(nn.Flatten(), nn.Linear(3 * 34, 84), nn.Tanh())
            self.head = nn.Linear(84, 1)
        else:
            raise ValueError(temporal)

    def forward(self, x, month):
        # x is [batch, 3 ordered months, 2 variables, 24 latitudes, 72 longitudes].
        frames = x.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        features = self.encoder(frames).reshape(len(x), 3, 32)
        calendar = self.phase[month, None, :].expand(-1, 3, -1)
        z = self.sequence(torch.cat([features, calendar], dim=2))
        if self.temporal == "lstm":
            z = z[0][:, -1]
        return self.head(z).squeeze(1)


def fit(model, dataset, stage, epochs, lr, batch_size, seed):
    x, y, valid = dataset
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    losses = []
    for epoch in range(epochs):
        start = perf_counter()
        order = valid[torch.randperm(len(valid), generator=generator)]
        total = 0.0
        for batch in order.split(batch_size):
            row, month = batch.unbind(1)
            opt.zero_grad(set_to_none=True)
            pred = model(x[row, month], month)
            loss = F.mse_loss(pred, y[row, month])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid {stage} training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(batch)
        losses.append(total / len(valid))
        print(f"{stage} {epoch + 1}/{epochs} n={len(valid)} train_mse={losses[-1]:.6f} "
              f"seconds={perf_counter() - start:.2f}", flush=True)
    return losses


@torch.inference_mode()
def predict(model, dataset, batch_size):
    model.eval()
    x, _, valid = dataset
    values = []
    for batch in valid.split(batch_size):
        row, month = batch.unbind(1)
        values.append(model(x[row, month], month))
    out = torch.cat(values).numpy().astype(float)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite prediction")
    return out


def scores(pred, truth):
    if len(truth) < 2 or not np.std(truth) or not np.std(pred):
        raise ValueError("Undefined seasonal correlation, check labels and predictions")
    return [np.corrcoef(pred, truth)[0, 1], np.mean((pred - truth) ** 2) ** 0.5]


def write_csv(path, header, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def evaluate(models, dataset, out, seed, batch_size):
    _, y, valid = dataset
    row, month = valid.numpy().T
    truth = y.numpy()[row, month].astype(float)
    pred = [predict(m, dataset, batch_size) for m in models.values()]
    summary = []
    for k, season in enumerate(SEASONS):
        keep = month == k
        metrics = [v for p in pred for v in scores(p[keep], truth[keep])]
        summary.append([season, int(keep.sum()), *metrics])
    means = np.mean([s[2:] for s in summary], axis=0)
    summary.append(["season_mean", len(truth), *means])
    write_csv(
        out / "predictions.csv", ["year", "season", "month", "lead", "seed", "truth", *models],
        ([1984 + int(i), SEASONS[j], j + 1, LEAD, seed, truth[k], *(p[k] for p in pred)]
         for k, (i, j) in enumerate(zip(row, month))),
    )
    write_csv(
        out / "summary.csv",
        ["season", "n", "pre_r", "pre_rmse", "post_r", "post_rmse", "scratch_r", "scratch_rmse"],
        summary,
    )
    print(f"N={len(truth)} mean seasonal r / RMSE (CMIP5, SODA, SODA_only) {means}", flush=True)


def main(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    if args.smoke:
        args.pre_epochs = args.ft_epochs = 1
    model = Forecast(args.temporal)
    scratch = deepcopy(model)
    info = {
        "args": vars(args), "torch": torch.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "lead": LEAD, "input": ["SSTa", "T300a"],
        "target": args.target_dir.name if args.target_dir else "archived_Nino34",
        "parameters": sum(p.numel() for p in model.parameters()),
        "code_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                        for p in [Path(__file__), Path(__file__).with_name("windows.py")]},
        "slurm_job": os.getenv("SLURM_JOB_ID"),
        "train_mse": {}, "n_train": {},
    }
    print(json.dumps(info, default=str), flush=True)
    cmip = samples(args.data, "CMIP5", args.target_dir, args.smoke)
    info["n_train"]["CMIP5"] = len(cmip[2])
    info["train_mse"]["CMIP5"] = fit(model, cmip, "CMIP5", args.pre_epochs,
                                     args.pre_lr, args.batch_size, args.seed)
    del cmip
    pre = deepcopy(model)
    soda = samples(args.data, "SODA", args.target_dir, args.smoke)
    info["n_train"]["SODA"] = len(soda[2])
    for name, net in [("SODA", model), ("SODA_only", scratch)]:
        info["train_mse"][name] = fit(net, soda, name, args.ft_epochs, args.ft_lr,
                                      args.batch_size, args.seed + 1)
    del soda
    models = {"CMIP5": pre, "SODA": model, "SODA_only": scratch}
    for name, net in models.items():
        net.eval().requires_grad_(False)
        torch.save(net.state_dict(), args.out / f"{name}.pt")
    (args.out / "run.json").write_text(
        json.dumps(info, indent=2, default=str, allow_nan=False), encoding="utf-8")
    if args.smoke:
        print("Smoke run finished; no GODAS data opened.", flush=True)
        return
    # No early stopping, threshold calibration, or choice of model uses GODAS.
    test = samples(args.data, "GODAS", args.target_dir)
    evaluate(models, test, args.out, args.seed, args.batch_size)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-dir", type=Path, help="Folder of source-specific aligned .npy targets")
    ap.add_argument("--temporal", choices=("lstm", "mlp"), default="lstm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--pre-epochs", type=int, default=8)
    ap.add_argument("--ft-epochs", type=int, default=5)
    ap.add_argument("--pre-lr", type=float, default=0.002)
    ap.add_argument("--ft-lr", type=float, default=0.0005)
    ap.add_argument("--smoke", action="store_true", help="8 records per training set, no test data")
    args = ap.parse_args()
    if min(args.threads, args.batch_size, args.pre_epochs, args.ft_epochs) < 1:
        ap.error("Threads, batch size and epoch counts must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.pre_lr, args.ft_lr)):
        ap.error("Learning rates must be finite and positive")
    return args


if __name__ == "__main__":
    main(parse_args())
