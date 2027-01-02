"""Training-only technical check for the April–June to DJF cell. Never select skill here."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import torch

from ocean.data import load_archive, verify_dev_checksums
from ocean.train import _atomic_save_torch, configure_cpu, get_peak_rss_mb
from ocean_cell.contract import digest, require, runtime, seal

from .model import build, k_reference
from .optimization import calibrate, make_optimizer, train_epoch
from .windows import Cell, calendar, check_windows, examples, normalized, source_rms

PILOT = Cell(7, 12, 42)
HERE = Path(__file__).resolve().parent
ATOL = 2e-5
ORTHO_TOL = 2e-5
FILES = ("ocean/__init__.py", "ocean/data.py", "ocean/train.py", "ocean_cell/__init__.py",
         "ocean_cell/contract.py", "ocean_cell/training.py", "docs/zenodo-4646653.json",
         "ocean_fusion/__init__.py", "ocean_fusion/PLAN.md", "ocean_fusion/model.py",
         "ocean_fusion/optimization.py", "ocean_fusion/windows.py", "ocean_fusion/pilot.py")


def sources():
    return {filename: digest(HERE.parent / filename) for filename in FILES}


def signature(net):
    h = hashlib.sha256()
    for name, tensor in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def checkpoint(net, path):
    _atomic_save_torch(path, net.state_dict())
    decoded = torch.load(path, map_location="cpu", weights_only=True)
    copy = build(net.kind, 0)
    copy.load_state_dict(decoded, strict=True)
    require(signature(copy) == signature(net), "State readback mismatch")
    return copy.eval()


def max_error(a, b, message, limit=ATOL):
    error = float((a - b).abs().max())
    require(error <= limit, message)
    return error


@torch.no_grad()
def identities(net, data):
    """Check full-model input identities; no labels enter these diagnostics."""
    x, wet = data.x[:4], data.wet[:4]
    net.eval()
    u, t = build("U", 0).eval(), build("T", 0).eval()
    for candidate in (u, t):
        candidate.load_state_dict(net.state_dict(), strict=True)
    base, dev = k_reference(x)
    reconstruction = max_error(base + dev, x, "Invalid K decomposition")
    straight = x.clone()
    straight[:, :, 1] = x[:, 2:3, 1]
    zero = max_error(u(straight, wet), t(straight, wet), "U and T differ at K=0")
    # Exact opposite departures around one identical reference, including max-pool ties.
    center = x.clone()
    center[:, :, 1].zero_()
    affine = max_error((t(center + dev, wet) + t(center - dev, wet)) / 2,
                       t(center, wet), "T is not affine along the departure")
    orthogonal = max_error(net.basis @ net.basis.mT, torch.eye(32), "Lost orthogonality", ORTHO_TOL)
    weights = u.attention_weights(x, wet)
    row_sum = max_error(weights.sum(-1), torch.ones_like(weights[..., 0]), "Attention normalization")
    return dict(reconstruction=reconstruction, zero_departure=zero, affinity=affine,
                orthogonality=orthogonal, row_sum=row_sum,
                attention_shift=float((weights - u.log_b.exp()).abs().max()))


def update_report(run, expected):
    require(run["steps"] == len(run["diagnostics"]) == expected, "Incomplete epoch")
    stats = run["diagnostics"]
    peaks = {name: {stat: max(s["blocks"][name][stat] for s in stats)
                    for stat in ("gradient_norm", "update_norm")} for name in stats[0]["blocks"]}
    require(len(peaks) == 8, "Missing block diagnostics")
    require(max(s["clipped_gradient_norm"] for s in stats) <= 1 + ATOL, "Gradient clip")
    return peaks


def run(kind, data, out, threads):
    require(kind in ("U", "T"), "Only U and T may use the technical pilot")
    require(1 <= threads <= 4, "Pilot CPU limit")
    data, out = Path(data), Path(out)
    require(data.resolve() not in out.resolve().parents and out.resolve() != data.resolve(),
            "Keep run and inputs separate")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    configure_cpu(threads)
    code = sources()
    files = verify_dev_checksums(data)
    gaps = check_windows()
    archive = load_archive(data, "CMIP5")
    raw = examples(archive, "source", PILOT)
    del archive
    scale = source_rms(raw)
    train = normalized(raw, scale)
    del raw
    soda = normalized(examples(load_archive(data, "SODA"), "inner_fit", PILOT), scale)
    require(len(train) == 1962 and len(soda) == 50, "Unexpected fitting counts")
    dates = {}
    for name, subset in (("CMIP5", train), ("SODA", soda)):
        dates[name] = []
        for i in (0, -1):
            inputs, target = PILOT.months(int(subset.row[i]))
            xcal, ycal = calendar(name, inputs), calendar(name, target)
            require(inputs[-1] == subset.origin[i] and [v[5:] for v in xcal] == ["04", "05", "06"]
                    and [v[5:] for v in ycal] == ["12", "01", "02"] and
                    xcal[-1][:4] == ycal[0][:4] and int(ycal[-1][:4]) == int(ycal[0][:4]) + 1,
                    "Calendar mismatch")
            dates[name].append([xcal, ycal])
    print("Verified fitting dates, masks and checksums", kind, flush=True)
    net = build(kind, PILOT.rng("init"))
    require(net.free_coordinates == 171783, "Wrong model capacity")
    init_time = time.perf_counter()
    init_cpu = time.process_time()
    calibration = calibrate(net, train.x, train.wet)
    flags = []
    if calibration["spectrum"]["zero_channels"] or calibration["joint"]["zero"] or calibration["lift"]["zero"]:
        flags.append("zero_initial_energy")
    elapsed_cpu = time.process_time() - init_cpu
    elapsed_cal = time.perf_counter() - init_time
    initial = signature(net)
    checkpoint(net, out / "initial.pt")
    checks = {"initial": identities(net, train)}
    require(checks["initial"]["attention_shift"] <= 1e-6, "Non-neutral attention at initialization")
    print("Calibration and input identities passed", round(elapsed_cal, 2), flush=True)
    stages = {}
    for phase, subset, is_source, steps in (("source", train, True, 92), ("transfer", soda, False, 3)):
        opt = make_optimizer(net, is_source)
        seed = PILOT.rng(phase, 1)
        tracked = ("spectral", "query.weight", "key.weight", "ff1.weight", "ff2.weight")
        before = {name: net.get_parameter(name).detach().clone() for name in tracked}
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        run_info = train_epoch(net, opt, subset.x, subset.wet, subset.y, subset.member,
                               is_source, seed, diagnostics=True)
        elapsed = time.perf_counter() - t0
        cpu_time = time.process_time() - cpu0
        changes = {name: float((net.get_parameter(name).detach() - old).norm())
                   for name, old in before.items()}
        changes["imaginary_coordinates"] = float(
            (net.spectral.detach() - before["spectral"])[..., 37:].norm())
        peaks = update_report(run_info, steps)
        seal(out, phase + "_updates", run_info)
        checks[phase] = identities(net, subset)
        if checks[phase]["attention_shift"] <= 1e-6:
            flags.append(phase + "_static_attention")
        for name, block in peaks.items():
            if min(block.values()) == 0:
                flags.append(phase + "_zero_block_" + name)
        for name, value in changes.items():
            if value == 0:
                flags.append(phase + "_zero_change_" + name)
        restored = checkpoint(net, out / (phase + ".pt"))
        with torch.no_grad():
            x, w = subset.x[:4], subset.wet[:4]
            checks[phase]["replay"] = max_error(net(x, w), restored(x, w), "Replay mismatch")
        stages[phase] = dict(examples=len(subset), steps=steps, batch_seed=seed,
                             seconds=elapsed, cpu_seconds=cpu_time, changes=changes,
                             block_peaks=peaks, state=signature(net))
        print("Verified updates and replay", kind, phase, steps, round(elapsed, 2), flush=True)
    require(sources() == code, "Source changed during pilot")
    report = dict(kind=kind, cell=vars(PILOT), version=1, code=code, runtime=runtime(),
                  archives=files, calendar=dates, gap_months=gaps, scale=scale.tolist(),
                  free_coordinates=net.free_coordinates, threads=threads, checks=checks,
                  calibration=calibration, initial=initial, stages=stages,
                  seconds_total=time.perf_counter() - start, calibration_seconds=elapsed_cal,
                  calibration_cpu_seconds=elapsed_cpu, peak_mib=get_peak_rss_mb(),
                  status="review" if flags else "passed", flags=flags, selection_eligible=False,
                  files={p.name: digest(p) for p in sorted(out.iterdir())})
    print("Sealed technical record", seal(out, "pilot", report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("U", "T"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    run(args.kind, args.data, args.out, args.threads)


if __name__ == "__main__":
    main()
