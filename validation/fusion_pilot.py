"""Independent audit of the two fitting-only Fusion pilots; no skill scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.io import netcdf_file

from ocean.data import verify_dev_checksums
from ocean.train import configure_cpu
from ocean_cell.contract import digest, read_seal, regular, runtime, seal
from ocean_fusion.model import build
from ocean_fusion.optimization import batches as training_batches


REPO = Path(__file__).resolve().parents[1]
TOL = 2e-5
STAGES = {"source": (1962, 92), "transfer": (50, 3)}
BLOCKS = {"basis", "spectral", "attention", "feedforward", "joint", "conv", "position", "head"}
TRACKED = ("spectral", "query.weight", "key.weight", "ff1.weight", "ff2.weight")
FILES = ("ocean/__init__.py", "ocean/data.py", "ocean/train.py", "ocean_cell/__init__.py",
         "ocean_cell/contract.py", "ocean_cell/training.py", "docs/zenodo-4646653.json",
         "ocean_fusion/__init__.py", "ocean_fusion/PLAN.md", "ocean_fusion/model.py",
         "ocean_fusion/optimization.py", "ocean_fusion/windows.py", "ocean_fusion/pilot.py")
ARTIFACTS = {"initial.pt", "source.pt", "transfer.pt", "source_updates.json",
             "source_updates.sha256", "transfer_updates.json", "transfer_updates.sha256"}
MEMBERS = tuple(i for i in range(21) if i not in (6, 13, 20))
CELL = {"lead": 7, "season": 12, "seed": 42}
SOURCES = {
    "CMIP5": ("CMIP5.input.36mon.1861_2001.nc", "CMIP5.label.12mon.1863_2003.nc",
              "sst1", 141, 1861, MEMBERS, 111),
    "SODA": ("SODA.input.36mon.1871_1970.nc", "SODA.label.12mon.1873_1972.nc",
             "sst", 100, 1871, (0,), 52),
}


class AuditError(ValueError):
    """An audit failure with a public, path-free explanation."""


def need(condition, message):
    if not condition:
        raise AuditError(message)


def close(a, b, message, atol=TOL):
    need(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=TOL, atol=atol), message)


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def seed_for(*tags):
    payload = "::".join(map(str, (42, "fusion-v1", 7, 12, *tags))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def dates(origin_year, row):
    # Each original row begins in January, with target-year January at month 24.
    year = origin_year + row + 2
    return [[f"{year:04d}-{month:02d}" for month in (4, 5, 6)],
            [f"{year:04d}-12", f"{year + 1:04d}-01", f"{year + 1:04d}-02"]]


def fit_rows(inputs, labels, offset, stop):
    """Direct original row index, independent of reconstructed monthly timelines."""
    head = [np.asarray(v[offset, :12]) for v in inputs]
    need(all(np.isfinite(v).all() for v in head), "Nonfinite mask reference months")
    mask = np.stack([np.any(v != 0, axis=0) for v in head])
    frames = np.stack([np.asarray(v[offset + 2:offset + stop, 27:30], dtype=np.float32)
                       for v in inputs], axis=2)
    target = np.asarray(labels[offset + 2:offset + stop, 11], dtype=np.float32)
    need(frames.shape == (stop - 2, 3, 2, 24, 72) and target.size == stop - 2,
         "Fitting row shape mismatch")
    need(np.isfinite(frames).all() and np.isfinite(target).all() and mask.any((1, 2)).all(),
         "Nonfinite input or target, or empty wet mask")
    need(not np.any(frames[:, :, ~mask]), "Nonzero dry cells in fitting rows")
    energy = np.square(frames.astype(np.float64)).sum(axis=(0, 1, 3, 4))
    energy /= 3 * len(frames) * mask.sum((1, 2))
    return frames, np.broadcast_to(mask, (len(frames), *mask.shape)).copy(), energy


def read_fitting(data, name):
    input_file, label_file, sst, stride, origin, members, stop = SOURCES[name]
    frames, masks, energies = [], [], []
    with netcdf_file(str(data / input_file), "r", mmap=True) as nc, \
            netcdf_file(str(data / label_file), "r", mmap=True) as lc:
        close(nc.variables["lat"][:], np.arange(-55, 65, 5), "Latitude mismatch")
        close(nc.variables["lon"][:], np.arange(0, 360, 5), "Longitude mismatch")
        close(nc.variables["lev"][:], np.arange(1, 37), "Input month coordinate")
        close(lc.variables["lev"][:], np.arange(1, 13), "Target month coordinate")
        for member in members:
            x, w, energy = fit_rows((nc.variables[sst], nc.variables["t300"]),
                                    lc.variables["pr"], member * stride, stop)
            frames.append(x)
            masks.append(w)
            energies.append(energy)
    return (torch.from_numpy(np.concatenate(frames)), torch.from_numpy(np.concatenate(masks)),
            np.sqrt(np.mean(energies, axis=0)).astype(np.float32), [dates(origin, i) for i in (2, stop - 1)])


def checked_receipt(folder, kind, code, archives):
    doc, _ = read_seal(folder, "pilot")
    need(doc["kind"] == kind and doc["cell"] == CELL and doc["version"] == 1 and
         doc["selection_eligible"] is False and doc["free_coordinates"] == 171783,
         "Wrong pilot identity")
    need(type(doc["threads"]) is int and 1 <= doc["threads"] <= 4, "Invalid thread count")
    need(doc["code"] == code and doc["archives"] == archives, "Training code or archive mismatch")
    need(set(doc["runtime"]) == {"python", "numpy", "torch"} and
         all(isinstance(v, str) and len(v) <= 32 for v in doc["runtime"].values()), "Invalid runtime record")
    need(set(doc["stages"]) == set(STAGES) and set(doc["checks"]) == {"initial", *STAGES},
         "Unexpected pilot stages")
    need(set(doc["files"]) == ARTIFACTS and
         {p.name for p in folder.iterdir()} == ARTIFACTS | {"pilot.json", "pilot.sha256"},
         "Incomplete or unexpected pilot artifacts")
    for name, sha in doc["files"].items():
        need(digest(folder / name) == sha, "Pilot artifact digest mismatch")
    need(doc["gap_months"] == dict.fromkeys(("source", "inner_fit", "outer_fit"), 34),
         "Incorrect fitting and validation month isolation")
    for key in ("seconds_total", "calibration_seconds", "calibration_cpu_seconds", "peak_mib"):
        need(nonnegative(doc[key]) and doc[key] > 0, "Missing resource measurement")
    return doc


def stage_receipt(updates, stage, phase):
    examples, steps = STAGES[phase]
    need(stage["examples"] == examples and stage["steps"] == updates["steps"] == steps and
         stage["batch_seed"] == seed_for(phase, 1), "Unexpected fitting size, steps, or paired seed")
    need(all(nonnegative(stage[key]) and stage[key] > 0 for key in ("seconds", "cpu_seconds")),
         "Invalid stage timing")
    diagnostics = updates["diagnostics"]
    need(len(diagnostics) == steps, "Missing optimizer step records")
    peaks = {block: {key: 0.0 for key in ("gradient_norm", "update_norm")} for block in BLOCKS}
    loss = []
    for i, record in enumerate(diagnostics, 1):
        need(record["step"] == i and set(record["blocks"]) == BLOCKS, "Wrong optimizer step or block")
        for key in ("loss", "gradient_norm", "clipped_gradient_norm", "basis_rotation_norm"):
            need(nonnegative(record[key]), "Invalid numeric update record")
        blocks = record["blocks"]
        for name, item in blocks.items():
            need(all(nonnegative(item[key]) for key in ("gradient_norm", "clipped_gradient_norm", "update_norm")),
                 "Invalid block diagnostic")
            for key in peaks[name]:
                peaks[name][key] = max(peaks[name][key], item[key])
        before = math.hypot(*(b["gradient_norm"] for b in blocks.values()))
        after = math.hypot(*(b["clipped_gradient_norm"] for b in blocks.values()))
        close(before, record["gradient_norm"], "Global gradient norm inconsistency")
        close(after, record["clipped_gradient_norm"], "Clipped gradient norm inconsistency")
        multiplier = min(1.0, 1.0 / (before + 1e-6))
        for block in blocks.values():
            close(block["clipped_gradient_norm"], multiplier * block["gradient_norm"],
                  "Block gradient clipping multiplier mismatch")
        need(after <= 1 + TOL, "Global clipping exceeded the limit")
        loss.append(record["loss"])
    close(math.fsum(loss) / steps, updates["loss"], "Inconsistent epoch objective")
    need(peaks == stage["block_peaks"], "Block peaks disagree with step records")
    return peaks


def checked_batches(phase):
    """Reconstruct the locked ordering using the receipt's independently checked seed."""
    source = phase == "source"
    seed = seed_for(phase, 1)
    generator = torch.Generator().manual_seed(seed)
    if source:
        offset = int(torch.randint(92, (), generator=generator))
        independent = [[] for _ in range(92)]
        members = torch.tensor(MEMBERS).repeat_interleave(109)
        for member_index in range(18):
            perm = torch.randperm(109, generator=generator) + 109 * member_index
            cursor = 0
            for batch in range(92):
                n = 1 + ((batch - offset) % 92 < 17)
                independent[batch].append(perm[cursor:cursor + n])
                cursor += n
            need(cursor == 109, "Independent member partition incomplete")
            offset = (offset + 17) % 92
        independent = list(map(torch.cat, independent))
    else:
        members = torch.zeros(50, dtype=torch.int64)
        independent = list(torch.randperm(50, generator=generator).split((17, 17, 16)))
    actual = training_batches(members, source, seed)
    need(len(actual) == len(independent) and all(torch.equal(a, b) for a, b in zip(actual, independent)) and
         torch.equal(torch.cat(actual).sort().values, torch.arange(len(members))), "Batch ordering mismatch")
    need(not source or all(torch.unique(members[b]).numel() == 18 for b in actual), "Missing member in batch")
    return {str(n): sum(len(b) == n for b in actual) for n in sorted({len(b) for b in actual})}


def state_signature(state):
    result = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        need(torch.is_tensor(tensor) and bool(torch.isfinite(tensor).all()), "Nonfinite checkpoint")
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def load_state(folder, phase, signature):
    state = torch.load(regular(folder / (phase + ".pt")), map_location="cpu", weights_only=True)
    need(state_signature(state) == signature, "Checkpoint tensor signature mismatch")
    return state


def same_layout(a, b):
    return set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype for k in a)


def paired_state(a, b):
    need(same_layout(a, b), "Initial parameter layouts differ")
    error = max(float((a[k].double() - b[k].double()).abs().max()) for k in a)
    need(error <= TOL, "Initial parameter values differ beyond tolerance")
    return {"exact_tensor_equality": error == 0, "max_abs_tensor_difference": error}


def calibration_factors(receipt):
    need(receipt["n_samples"] == 1962, "Calibration used the wrong number of inputs")
    for key in ("lift", "joint"):
        item = receipt[key]
        rms = item["rms"]
        need(nonnegative(rms) and item["zero"] is (rms == 0), "Invalid lift or joint RMS")
        close(item["factor"], min(2, max(.5, .5 / rms)) if rms else 1, "Invalid layer calibration multiplier")
    spec = receipt["spectrum"]
    local, rms, factors = (np.asarray(spec[key]) for key in ("local_rms", "rms", "factors"))
    need(local.shape == (64,) and rms.shape == factors.shape == (16,) and
         np.isfinite(local).all() and np.isfinite(rms).all() and np.all(local >= 0) and np.all(rms >= 0),
         "Invalid spectral calibration energies")
    close(local.mean(), spec["local_mean_rms"], "Local calibration reference mismatch")
    expected = np.ones(16)
    positive = rms > 0
    expected[positive] = np.clip(local.mean() / rms[positive], .5, 2)
    close(factors, expected, "Spectral channel calibration multipliers disagree")
    need(spec["zero_channels"] == np.flatnonzero(~positive).tolist(), "Incorrect zero-energy flags")
    return factors


@torch.no_grad()
def initialized_model(kind, receipt, state):
    factors = calibration_factors(receipt)
    net = build(kind, seed_for("init")).eval()
    net.lift.weight.mul_(receipt["lift"]["factor"])
    net.spectral.mul_(torch.as_tensor(factors, dtype=net.spectral.dtype)[:, None, None])
    net.joint.weight.mul_(receipt["joint"]["factor"])
    return paired_state(net.state_dict(), state)["max_abs_tensor_difference"]


@torch.no_grad()
def replay_calibration(state, receipt, x, wet):
    """One forward pass per source window, reversing the stored calibration factors."""
    net = build("U", 0).eval()
    net.load_state_dict(state)
    factors = torch.as_tensor(calibration_factors(receipt), dtype=x.dtype)[None, None, :, None, None]
    accum = [torch.zeros(size, dtype=torch.float64) for size in (14, 64, 16, 30)]
    counts = [0] * 4
    for field, mask in zip(x.split(16), wet.split(16)):
        field = torch.where(mask[:, None], field, 0)
        local, lift = net._local_lift(field)
        spectrum = net._spectrum(torch.cat((field, lift.tanh()), dim=2))
        tokens = net._tokens(local, spectrum)
        merged = net._from_heads(net._attention(tokens) @ net._values(tokens))
        merged = merged + net.ff2(torch.nn.functional.silu(net.ff1(merged)))
        joint = net.joint(torch.einsum("ij,bhwjc->bhwic", net.binv, merged).flatten(-2)).movedim(-1, 1)
        values = (lift / receipt["lift"]["factor"], local, spectrum / factors,
                  joint / receipt["joint"]["factor"])
        for i, val in enumerate(values):
            axis = val.ndim - 3
            accum[i] += val.double().square().sum(tuple(j for j in range(val.ndim) if j != axis))
            counts[i] += val.numel() // val.shape[axis]
    lift, local, spectrum, joint = [(total / n).sqrt().numpy() for total, n in zip(accum, counts)]
    actual = [np.sqrt(np.mean(lift ** 2)), local, spectrum, np.sqrt(np.mean(joint ** 2))]
    expected = [receipt["lift"]["rms"], receipt["spectrum"]["local_rms"],
                receipt["spectrum"]["rms"], receipt["joint"]["rms"]]
    for a, b in zip(actual, expected):
        close(a, b, "Calibration replay mismatch")
    return max(float(np.max(np.abs(a - b))) for a, b in zip(actual, expected))


def reference_input(x):
    """Reference and direction from the three original months, not model.k_reference."""
    a, b, c = x[:, :, 1].unbind(1)
    midpoint = (a + b) / 2
    displacement = (c - midpoint) / 3
    reference = x.clone()
    reference[:, 0, 1], reference[:, 1, 1] = midpoint - displacement, midpoint + displacement
    k = (2 * b - a - c) / 3
    tangent = torch.zeros_like(x)
    tangent[:, 0, 1], tangent[:, 1, 1] = -k, k
    return reference, tangent


def reverse_prediction(net, x, wet, **kwargs):
    """T input-direction derivative using reverse-mode AD, independent of its JVP."""
    if net.kind == "U":
        with torch.no_grad():
            return net._complete(x, wet, **kwargs)
    ref, direction = reference_input(x)
    with torch.enable_grad():
        ref.requires_grad_()
        base = net._complete(ref, wet, **kwargs)
        gradient, = torch.autograd.grad(base.sum(), ref)
        return (base + (gradient * direction).flatten(1).sum(1)).detach()


def maximum(a, b):
    value = float((a - b).abs().max().detach())
    need(math.isfinite(value), "Nonfinite replay difference")
    return value


@torch.no_grad()
def replay_state(kind, state, x, wet, indices, original):
    net = build(kind, 0).eval()
    net.load_state_dict(state)
    other = build("T" if kind == "U" else "U", 0).eval()
    other.load_state_dict(state)
    u, t = (net, other) if kind == "U" else (other, net)
    first, mask = x[:4], wet[:4]
    ref, dev = reference_input(first)
    straight = first.clone()
    straight[:, :, 1] = first[:, 2:3, 1]
    center = first.clone()
    center[:, :, 1].zero_()
    weights = u.attention_weights(first, mask)
    b = torch.eye(3) / 2 + torch.ones(3, 3) / 6
    checks = {"reconstruction": maximum(ref + dev, first),
              "zero_departure": maximum(u(straight, mask), t(straight, mask)),
              "affinity": maximum((t(center + dev, mask) + t(center - dev, mask)) / 2, t(center, mask)),
              "orthogonality": maximum(net.basis @ net.basis.mT, torch.eye(32)),
              "row_sum": maximum(weights.sum(-1), torch.ones_like(weights[..., 0])),
              "attention_shift": maximum(weights, b)}
    for name, value in checks.items():
        need(nonnegative(original[name]) and (name == "attention_shift" or original[name] <= TOL),
             "Invalid original identity check")
        close(value, original[name], "Checkpoint identity differs from original receipt")
        need(name == "attention_shift" or value <= TOL, "Independent checkpoint identity failed")
    static = b.expand(24, 72, 8, 3, 3)
    baseline_check, spectral, attention = 0.0, 0.0, 0.0
    for ids in torch.as_tensor(indices).split(4):
        fields, masks = x[ids], wet[ids]
        actual = net(fields, masks)
        baseline_check = max(baseline_check, maximum(actual, reverse_prediction(net, fields, masks)))
        for mode, kwargs in (("same_site", {}), ("mean_attention", {"static_attention": static})):
            changed = reverse_prediction(net, fields, masks, diagnostic=mode, **kwargs)
            need(bool(torch.isfinite(changed).all()), "Nonfinite pathway replay")
            delta = float((changed - actual).double().square().sum())
            if mode == "same_site":
                spectral += delta
            else:
                attention += delta
    need(baseline_check <= TOL, "Independent formal output replay failed")
    if "replay" in original:
        need(nonnegative(original["replay"]) and original["replay"] <= TOL, "Original checkpoint replay failed")
    return {**checks, "formal_replay_max_abs": baseline_check, "probe_examples": len(indices),
            "same_site_output_change_rms": math.sqrt(spectral / len(indices)),
            "initial_attention_output_change_rms": math.sqrt(attention / len(indices))}


def state_changes(previous, state):
    difference = {name: state[name] - previous[name] for name in TRACKED}
    result = {name: float(delta.norm()) for name, delta in difference.items()}
    result["imaginary_coordinates"] = float(difference["spectral"][..., 37:].norm())
    return result


def audit_kind(folder, doc, fit):
    kind = doc["kind"]
    snapshots = {"initial": load_state(folder, "initial", doc["initial"])}
    initialized_error = initialized_model(kind, doc["calibration"], snapshots["initial"])
    flags = []
    cal = doc["calibration"]
    if cal["spectrum"]["zero_channels"] or cal["joint"]["zero"] or cal["lift"]["zero"]:
        flags.append("zero_initial_energy")
    checks = {}
    for phase in ("initial", "source", "transfer"):
        domain = "source" if phase != "transfer" else phase
        x, wet, indices = fit[domain]
        if phase != "initial":
            row = doc["stages"][phase]
            need("replay" in doc["checks"][phase], "Missing original checkpoint replay check")
            snapshots[phase] = load_state(folder, phase, row["state"])
            previous = snapshots["initial" if phase == "source" else "source"]
            need(same_layout(previous, snapshots[phase]), "Checkpoint parameter layout changed")
            changes = state_changes(previous, snapshots[phase])
            need(set(changes) == set(row["changes"]), "Missing parameter-change record")
            for name, value in changes.items():
                need(nonnegative(row["changes"][name]), "Invalid parameter-change record")
                need((value == 0) == (row["changes"][name] == 0), "Incorrect zero-update flag")
                close(value, row["changes"][name], "Checkpoint difference disagrees with receipt")
            updates, _ = read_seal(folder, phase + "_updates")
            peaks = stage_receipt(updates, row, phase)
            if doc["checks"][phase]["attention_shift"] <= 1e-6:
                flags.append(phase + "_static_attention")
            flags.extend(phase + "_zero_block_" + name for name, v in peaks.items() if min(v.values()) == 0)
            flags.extend(phase + "_zero_change_" + name for name, v in row["changes"].items() if v == 0)
        checks[phase] = replay_state(kind, snapshots[phase], x, wet, indices, doc["checks"][phase])
    need(doc["checks"]["initial"]["attention_shift"] <= 1e-6, "Initial attention not neutral")
    need(sorted(flags) == sorted(doc["flags"]) and doc["status"] == ("review" if flags else "passed"),
         "Pilot warning or status mismatch")
    timings = {phase: {key: doc["stages"][phase][key] for key in ("examples", "steps", "seconds", "cpu_seconds")}
               for phase in STAGES}
    return snapshots["initial"], {"status": doc["status"], "flags": sorted(flags), "steps_and_cost": timings,
                                  "seconds_total": doc["seconds_total"], "peak_mib": doc["peak_mib"],
                                  "calibration_seconds": doc["calibration_seconds"],
                                  "calibration_cpu_seconds": doc["calibration_cpu_seconds"],
                                  "initial_regeneration_max_abs": initialized_error,
                                  "checkpoint_checks": checks, "runtime": doc["runtime"]}


def run(root, data, out):
    root, data, out = map(Path, (root, data, out))
    need(out.resolve() not in (root.resolve(), data.resolve()) and data.resolve() not in out.resolve().parents and
         all((root / kind).resolve() != out.resolve() and (root / kind).resolve() not in out.resolve().parents
             for kind in ("U", "T")), "Audit output must be separate from signed runs and input data")
    out.mkdir(parents=True, exist_ok=False)
    configure_cpu(4)
    summary = {"version": 1, "cell": CELL, "selection_eligible": False, "scope": "fitting-only technical replay",
               "audit_runtime": runtime(), "audit_code_sha256": digest(Path(__file__))}
    check = "input and receipt digests"
    try:
        code = {name: digest(REPO / name) for name in FILES}
        archives = verify_dev_checksums(data)
        docs = {kind: checked_receipt(root / kind, kind, code, archives) for kind in ("U", "T")}
        summary["pilot_receipts"] = {kind: digest(root / kind / "pilot.json") for kind in docs}
        summary["training_code_sha256"] = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
        summary["training_model_sha256"] = code["ocean_fusion/model.py"]
        summary["training_pilot_sha256"] = code["ocean_fusion/pilot.py"]
        summary["development_archives_verified"] = len(archives)
        check = "independent fitting rows and scales"
        source, wet, scale, source_calendar = read_fitting(data, "CMIP5")
        transfer, transfer_wet, _, transfer_calendar = read_fitting(data, "SODA")
        need(len(source) == 1962 and len(transfer) == 50 and np.isfinite(scale).all() and np.all(scale > 0),
             "Invalid fitting sample counts or scales")
        for doc in docs.values():
            close(scale, doc["scale"], "Independent source scale differs")
            need(doc["calendar"] == {"CMIP5": source_calendar, "SODA": transfer_calendar}, "Calendar receipt mismatch")
        source /= torch.from_numpy(scale)[None, None, :, None, None]
        transfer /= torch.from_numpy(scale)[None, None, :, None, None]
        source_indices = sorted(set(range(4)) | {i * 109 + j for i in range(18) for j in (0, 54, 108)})
        transfer_indices = [0, 1, 2, 3, 24, 49]
        fit = {"source": (source, wet, source_indices), "transfer": (transfer, transfer_wet, transfer_indices)}
        states, reports = {}, {}
        for kind in ("U", "T"):
            check = kind + " step and checkpoint audit"
            states[kind], reports[kind] = audit_kind(root / kind, docs[kind], fit)
            summary["models"] = reports
        check = "paired initialization and calibration"
        paired = paired_state(states["U"], states["T"])
        paired["initial_checkpoint_file_digest_equal"] = docs["U"]["files"]["initial.pt"] == docs["T"]["files"]["initial.pt"]
        paired["initial_tensor_signature_equal"] = docs["U"]["initial"] == docs["T"]["initial"]
        paired["calibration_receipt_exact"] = docs["U"]["calibration"] == docs["T"]["calibration"]
        paired["source_scale_exact"] = docs["U"]["scale"] == docs["T"]["scale"]
        paired["source_scale_max_abs_difference"] = float(np.max(np.abs(
            np.asarray(docs["U"]["scale"]) - np.asarray(docs["T"]["scale"]))))
        paired["runtime_equal"] = docs["U"]["runtime"] == docs["T"]["runtime"]
        paired["matching_batch_seeds"] = True  # independently derived and checked in stage_receipt
        paired["batch_size_counts_rederived_from_seeds"] = {phase: checked_batches(phase) for phase in STAGES}
        paired["archive_and_fitting_calendar_match"] = True
        reports["U"]["calibration_replay_max_abs"] = replay_calibration(
            states["U"], docs["U"]["calibration"], source, wet)
        reports["T"]["calibration_replay_max_abs"] = (
            reports["U"]["calibration_replay_max_abs"] if paired["exact_tensor_equality"] and
            paired["calibration_receipt_exact"] else replay_calibration(states["T"], docs["T"]["calibration"], source, wet))
        summary["paired"] = paired
        flags = [kind + ":" + flag for kind, report in reports.items() for flag in report["flags"]]
        for key in ("exact_tensor_equality", "calibration_receipt_exact", "source_scale_exact", "runtime_equal"):
            if not paired[key]:
                flags.append("paired_" + key + "_differs")
        summary.update(status="review" if flags else "passed", flags=flags)
    except Exception as exc:
        summary.update(status="failed", failed_check=check,
                       failure=str(exc) if isinstance(exc, AuditError) else type(exc).__name__)
        seal(out, "audit", summary)
        raise
    seal(out, "audit", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    report = run(args.root, args.data, args.out)
    print("Fusion fitting-only audit:", report["status"], flush=True)


if __name__ == "__main__":
    main()
