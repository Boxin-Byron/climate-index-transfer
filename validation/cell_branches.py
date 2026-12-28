"""Read-only SODA development branch interventions at pre01/pre04, transfer zero."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

from ocean_cell import contract as c
from validation import replay_cell as replay


PRE = (1, 4)
FT = 0
FIRST, STOP = 77, 100
YEARS = STOP - FIRST
SHIFT = 11
REPLAY_TOL = 1e-4
PATHS = {
    "patch_raw": ("patch_merge", 0, 16),
    "fusion_raw": ("fusion", 0, 16),
    "fusion_local": ("fusion", 16, 24),
    "fusion_special": ("fusion", 24, 32),
}
EXPERIMENTS = ((),) + tuple((name,) for name in PATHS)
BANDS = ((2, 6), (7, 12), (8, 19), (13, 18), (19, 23), (13, 23), (2, 23))
METRICS = (
    "forecast_change_rms",
    "delta_rmse",
    "delta_r",
    "delta_sd_ratio",
    "baseline_rmse",
    "baseline_r",
    "baseline_sd_ratio",
    "branch_init_rel_l2",
)
INIT_METRICS = ("delta_l2", "init_l2", "relative_l2", "changed_tensors", "total_tensors")


def shift_inputs(args, groups, changes):
    """Shift only named group/channel slices, keeping a target year's frames together."""
    import torch

    c.require(len(args) == 1, "Unexpected branch inputs")
    x = args[0]
    c.require(x.shape == (groups * YEARS * 3, 32, 12, 36), "Unexpected hook tensor shape")
    original = x.reshape(groups, YEARS, 3, 32, 12, 36)
    replaced = original.clone()
    for group, first, stop in changes:
        replaced[group, :, :, first:stop] = torch.roll(
            original[group, :, :, first:stop], shifts=SHIFT, dims=0
        )
    return (replaced.reshape_as(x),)


def predict_paths(net, x, wet, experiments=EXPERIMENTS):
    """Evaluate identical inputs with separate interventions batched along the sample axis."""
    import torch

    c.require(x.shape == (YEARS, 3, 2, 24, 72), "Unexpected validation field shape")
    c.require(wet.shape == (YEARS, 2, 24, 72) and wet.dtype == torch.bool, "Invalid wet mask")
    c.require(torch.equal(wet, wet[0:1].expand_as(wet)), "SODA wet mask varies by year")
    groups = len(experiments)
    c.require(groups > 0 and not net.training, "Expected an evaluation-mode network")
    changes = {layer: [] for layer in ("fusion", "patch_merge")}
    for group, names in enumerate(experiments):
        for name in names:
            layer, first, stop = PATHS[name]
            changes[layer].append((group, first, stop))

    calls = {name: 0 for name in changes}

    def make_hook(name):
        def hook(module, args):
            calls[name] += 1
            return shift_inputs(args, groups, changes[name])

        return hook

    handles = []
    try:
        for layer, slices in changes.items():
            if slices:
                handles.append(getattr(net, layer).register_forward_pre_hook(make_hook(layer)))
        with torch.inference_mode():
            result = net(x.repeat(groups, 1, 1, 1, 1), wet.repeat(groups, 1, 1, 1))
        c.require(
            calls == {name: int(bool(slices)) for name, slices in changes.items()}, "Unexpected hook calls"
        )
        c.require(result.shape == (groups * YEARS,) and torch.isfinite(result).all(), "Invalid prediction")
        return result.reshape(groups, YEARS).cpu().numpy().copy()
    finally:
        for handle in handles:
            handle.remove()


def init_branch_change(net, key):
    """Compare dedicated branch weights to the exact original deterministic initialization."""
    import math
    import torch
    from ocean_cell import models, training

    initial = training.fresh_model(key, models.build)
    start = dict(initial.branch.named_parameters())
    trained = dict(net.branch.named_parameters())
    c.require(set(start) == set(trained) and bool(start), "Dedicated branch parameters differ")
    delta_sq, init_sq, changed = 0.0, 0.0, 0
    for name, value in trained.items():
        reference = start[name].detach()
        value = value.detach()
        delta_sq += float((value - reference).abs().to(torch.float64).square().sum())
        init_sq += float(reference.abs().to(torch.float64).square().sum())
        changed += int(not torch.equal(value, reference))
    c.require(init_sq > 0, "Unexpected zero branch initialization")
    return math.sqrt(delta_sq), math.sqrt(init_sq), math.sqrt(delta_sq / init_sq), changed, len(start)


def check_replay(prediction, reference):
    import numpy as np

    c.require(prediction.shape == reference.shape == (YEARS,), "Invalid replay shape")
    c.require(np.isfinite(prediction).all() and np.isfinite(reference).all(), "Nonfinite replay")
    error = float(np.max(np.abs(prediction.astype(np.float64) - reference)))
    c.require(error <= REPLAY_TOL, "Unperturbed development prediction differs from signed archive")
    return error


def statistics(pred, truth):
    import numpy as np

    # Subtract the first year before centering, so exact constants remain constant.
    p = pred - pred[0]
    p = p - p.mean()
    y = truth - truth[0]
    y = y - y.mean()
    sd_p, sd_y = np.sqrt(np.mean(p**2)), np.sqrt(np.mean(y**2))
    r = float(np.clip(np.mean(p * y) / (sd_p * sd_y), -1, 1)) if sd_p > 0 and sd_y > 0 else None
    ratio = float(sd_p / sd_y) if sd_y > 0 else None
    return float(np.sqrt(np.mean((pred - truth) ** 2))), r, ratio


def difference(a, b):
    return a - b if a is not None and b is not None else None


def cell_metrics(members, truth):
    """Reduce the five member forecasts first, then compute all statistics across years."""
    import numpy as np

    c.require(members.shape == (len(c.SEEDS), len(EXPERIMENTS), YEARS), "Invalid member grid")
    c.require(truth.shape == (YEARS,), "Invalid cell truth shape")
    c.require(np.isfinite(members).all() and np.isfinite(truth).all(), "Nonfinite cell outcomes")
    pred = members.astype(np.float64).mean(axis=0)
    truth = truth.astype(np.float64)
    baseline = statistics(pred[0], truth)
    rows = {}
    for path, values in zip(PATHS, pred[1:]):
        rmse, r, ratio = statistics(values, truth)
        rows[path] = dict(
            forecast_change_rms=float(np.sqrt(np.mean((values - pred[0]) ** 2))),
            delta_rmse=rmse - baseline[0],
            delta_r=difference(r, baseline[1]),
            delta_sd_ratio=difference(ratio, baseline[2]),
            baseline_rmse=baseline[0],
            baseline_r=baseline[1],
            baseline_sd_ratio=baseline[2],
        )
    return rows


def compute_tables(predictions, truth, init_change):
    """Public cell and lead-band summaries, using equal weight for every constituent cell."""
    import math

    cells, bands = [], []
    for mi, model in enumerate(c.MODELS):
        for pi, pre in enumerate(PRE):
            current = {path: [] for path in PATHS}
            for li, lead in enumerate(c.LEADS):
                for si, season in enumerate(c.SEASONS):
                    rows = cell_metrics(predictions[mi, pi, li, si], truth[:, si])
                    for path, values in rows.items():
                        init_rel = (
                            float(init_change[mi, pi, li, si, :, INIT_METRICS.index("relative_l2")].mean())
                            if path == "fusion_special"
                            else None
                        )
                        row = dict(
                            model=model, pre_epoch=pre, ft_epoch=FT, lead=lead, season=season, path=path
                        )
                        row.update(values, branch_init_rel_l2=init_rel)
                        cells.append(row)
                        current[path].append(row)
            for path, rows in current.items():
                for lo, hi in BANDS:
                    group = [row for row in rows if lo <= row["lead"] <= hi]
                    n = (hi - lo + 1) * len(c.SEASONS)
                    c.require(len(group) == n, "Incomplete lead band")
                    out = dict(
                        model=model,
                        pre_epoch=pre,
                        ft_epoch=FT,
                        band=f"{lo}-{hi}",
                        path=path,
                        n_cells=n,
                        n_seeds=len(c.SEEDS),
                        n_years=YEARS,
                    )
                    for name in METRICS:
                        values = [row[name] for row in group if row[name] is not None]
                        out[name] = math.fsum(values) / n if len(values) == n else None
                        if name in (
                            "delta_r",
                            "delta_sd_ratio",
                            "baseline_r",
                            "baseline_sd_ratio",
                            "branch_init_rel_l2",
                        ):
                            out[name + "_cells"] = len(values)
                    bands.append(out)
    return cells, bands


def csv_payload(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8")
    c.require(len(payload) < 2 * 1024 * 1024, "Public summary exceeds 2 MiB")
    return payload


def verified_soda(data, protocol):
    """Authenticate only the SODA input/label files and their decoded archive."""
    from ocean.data import load_archive

    source = replay.verify_sources(data, c.REPO, ("SODA",))
    for name, values in source.items():
        expected = dict(values, size_ok=True, sha256_ok=True, md5_ok=True)
        c.require(protocol["data_files"][name] == expected, "SODA source receipt differs")
    archive = load_archive(data, "SODA")
    fingerprint = replay.archive_fingerprint(archive, "SODA")
    c.require(fingerprint == protocol["archives"]["SODA"], "Decoded SODA differs from protocol")
    return archive, source


def signed_inputs(root):
    protocol, protocol_sha = c.read_protocol(root)
    selection, selection_sha = c.read_selection(root, protocol_sha)
    c.require(selection["version"] == 1, "Unexpected selection version")
    c.require(
        selection["dev_pretrain_sha256"] == c.digest(root / "dev_pretrain.csv"), "Pretrain table differs"
    )
    c.require(
        selection["selector_sha256"] == c.digest(c.REPO / "ocean_cell" / "select.py"), "Selector differs"
    )
    c.require(protocol["params"] == replay.PARAMS, "Unexpected network sizes")
    c.require(protocol["splits"]["validation"] == [FIRST, STOP], "Unexpected validation period")
    c.require(
        FT in protocol["config"]["ft_epochs"] and all(e in protocol["config"]["pre_epochs"] for e in PRE),
        "Required checkpoints are absent from protocol",
    )
    return protocol, protocol_sha, selection, selection_sha


def read_cell(root, protocol, protocol_sha, selection, task, expected_truth):
    import numpy as np

    directory = c.cell_dir(root, "develop", *task)
    identity = c.key(*task)
    done_sha = selection["development"][identity]
    done = replay.receipt(
        directory, task, "develop", protocol_sha, replay.PRE_FILES | {"dev.npz"}, done_sha
    )
    arrays = c.dev_arrays(directory / "dev.npz", done["artifacts"]["dev.npz"], protocol["config"], YEARS)
    c.require(np.array_equal(arrays["truth"], expected_truth), "Cell development truth differs from SODA")
    return directory, done_sha, done["artifacts"], arrays["pred"]


def audit_sources():
    return {
        name: c.digest(c.REPO / name)
        for name in (
            "validation/cell_branches.py",
            "validation/replay_cell.py",
            "validation/replay_memory.py",
        )
    }


def run(root, data, out):
    import numpy as np
    import torch
    from ocean_cell import training

    root, data, out = map(Path, (root, data, out))
    a, b = root.resolve(), data.resolve()
    c.require(a != b and a not in b.parents and b not in a.parents, "Run and source directories overlap")
    c.require(
        out.resolve() == a / "branch_audit" and not out.is_symlink(),
        "Use branch_audit inside the signed run",
    )
    if out.exists():
        allowed = {"cells.csv", "bands.csv", "predictions.npz", "receipt.json", "receipt.sha256"}
        c.require(
            out.is_dir()
            and all(p.name in allowed and not p.is_symlink() and p.is_file() for p in out.iterdir()),
            "Unexpected existing audit output",
        )
    training.configure_cpu(1)
    c.require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "Invalid thread count")
    torch.use_deterministic_algorithms(True)
    code = audit_sources()
    protocol, protocol_sha, selection, selection_sha = signed_inputs(root)
    replay.check_tree(root, "dev")
    archive, source = verified_soda(data, protocol)
    truth = np.ascontiguousarray(archive.labels[0, FIRST:STOP, :], dtype="<f4")
    c.require(truth.shape == (YEARS, len(c.SEASONS)), "Unexpected validation labels")
    c.require(
        hashlib.sha256(truth.tobytes()).hexdigest() == selection["truth_sha256"],
        "Signed SODA truth differs",
    )

    # Model, pretraining epoch, lead, season, member, intervention, year.
    shape = (len(c.MODELS), len(PRE), len(c.LEADS), len(c.SEASONS), len(c.SEEDS))
    predictions = np.empty(shape + (len(EXPERIMENTS), YEARS), dtype=np.float32)
    references = np.empty(shape + (YEARS,), dtype=np.float64)
    errors = np.empty(shape, dtype=np.float64)
    init_change = np.empty(shape + (len(INIT_METRICS),), dtype=np.float64)
    records, seen = {}, set()
    config = protocol["config"]
    for mi, model in enumerate(c.MODELS):
        for li, lead in enumerate(c.LEADS):
            for si, season in enumerate(c.SEASONS):
                batch = training.extract_cell(
                    archive, (FIRST, STOP), training.CellKey(model, lead, season, c.SEEDS[0])
                )
                months = replay.cell_months(FIRST, STOP, season, lead, archive.fields.shape[1])
                c.require(
                    np.array_equal(batch.origin, months[:, -1])
                    and np.array_equal(batch.row, np.arange(FIRST, STOP))
                    and np.all(batch.member == 0)
                    and np.array_equal(batch.y.numpy(), truth[:, si])
                    and np.array_equal(batch.x.numpy(), archive.fields[0, months])
                    and np.array_equal(batch.wet.numpy(), np.broadcast_to(archive.wet[0], batch.wet.shape)),
                    "Validation window mapping differs",
                )
                for ki, seed in enumerate(c.SEEDS):
                    task = (model, lead, season, seed)
                    directory, done_sha, artifacts, pred = read_cell(
                        root, protocol, protocol_sha, selection, task, truth[:, si]
                    )
                    weight_hashes = {artifacts[f"pre{epoch:02d}.pt"] for epoch in PRE}
                    c.require(
                        len(weight_hashes) == len(PRE) and not seen.intersection(weight_hashes),
                        "Duplicate weights",
                    )
                    seen.update(weight_hashes)
                    records[c.key(*task)] = dict(
                        done_sha256=done_sha,
                        dev_sha256=artifacts["dev.npz"],
                        weights={str(e): artifacts[f"pre{e:02d}.pt"] for e in PRE},
                    )
                    for pi, pre in enumerate(PRE):
                        filename = f"pre{pre:02d}.pt"
                        net = replay.load_network(directory / filename, artifacts[filename], model)
                        values = predict_paths(net, batch.x, batch.wet)
                        ref = pred[config["pre_epochs"].index(pre), config["ft_epochs"].index(FT)]
                        pos = (mi, pi, li, si, ki)
                        errors[pos] = check_replay(values[0], ref)
                        predictions[pos] = values
                        references[pos] = ref
                        init_change[pos] = init_branch_change(net, training.CellKey(*task))
            print(
                f"model={model} lead={lead} replayed={len(records) * len(PRE)} max_abs={errors[mi, :, : li + 1].max():.9g}",
                flush=True,
            )

    c.require(
        len(records) == len(c.MODELS) * len(c.LEADS) * len(c.SEASONS) * len(c.SEEDS), "Incomplete audit"
    )
    c.require(len(seen) == errors.size, "Incomplete checkpoint coverage")
    cells, bands = compute_tables(predictions, truth, init_change)
    c.require(
        len(cells) == len(c.MODELS) * len(PRE) * len(c.LEADS) * len(c.SEASONS) * len(PATHS),
        "Incomplete cell table",
    )
    c.require(len(bands) == len(c.MODELS) * len(PRE) * len(BANDS) * len(PATHS), "Incomplete band table")
    c.require(signed_inputs(root)[1::2] == (protocol_sha, selection_sha), "Signed run changed during audit")
    c.require(replay.verify_sources(data, c.REPO, ("SODA",)) == source, "SODA source changed during audit")
    c.require(audit_sources() == code, "Audit source code changed during execution")

    raw = io.BytesIO()
    np.savez_compressed(
        raw,
        predictions=predictions,
        dev_predictions=references,
        truth=truth,
        replay_abs=errors,
        branch_init_change=init_change,
    )
    outputs = {
        "cells.csv": csv_payload(cells),
        "bands.csv": csv_payload(bands),
        "predictions.npz": raw.getvalue(),
    }
    out.mkdir(exist_ok=True)
    for name, payload in outputs.items():
        c.keep_or_publish(out / name, payload)
    receipt = dict(
        version=1,
        protocol_sha256=protocol_sha,
        selection_sha256=selection_sha,
        soda_files=source,
        soda_archive=protocol["archives"]["SODA"],
        truth_sha256=selection["truth_sha256"],
        audit_code_sha256=code,
        runtime=c.runtime(),
        threads=1,
        models=list(c.MODELS),
        pre_epochs=list(PRE),
        ft_epoch=FT,
        leads=list(c.LEADS),
        seasons=list(c.SEASONS),
        seeds=list(c.SEEDS),
        years=[FIRST, STOP],
        interventions=["baseline", *PATHS],
        shift_years=SHIFT,
        path_channels=PATHS,
        branch_init_metrics=list(INIT_METRICS),
        replay_tolerance=REPLAY_TOL,
        replay_max_abs=float(errors.max()),
        development=records,
        outputs={name: c.digest(out / name) for name in outputs},
    )
    receipt_sha = c.seal(out, "receipt", receipt)
    c.require(c.read_seal(out, "receipt")[1] == receipt_sha, "Audit receipt readback differs")
    for mi, model in enumerate(c.MODELS):
        for pi, epoch in enumerate(PRE):
            relative = init_change[mi, pi, ..., INIT_METRICS.index("relative_l2")]
            print(
                f"model={model} pre={epoch} branch_relative_l2_min={relative.min():.9g} mean={relative.mean():.9g} max={relative.max():.9g} changed={np.count_nonzero(relative)}/{relative.size}",
                flush=True,
            )
    print(
        f"branch audit PASS networks={errors.size} predictions={predictions.size} max_abs={errors.max():.9g} cells={len(cells)} bands={len(bands)} receipt={receipt_sha}",
        flush=True,
    )
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run(args.root, args.data, args.out)
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ImportError,
        IndexError,
        EOFError,
    ) as exc:
        parser.exit(1, f"branch audit FAIL {type(exc).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
