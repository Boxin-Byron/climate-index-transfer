"""Development-only SODA retention diagnostics at the fixed pretraining epoch 4."""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

from ocean import train as ot
from ocean_memory import training as mt


MODELS = ("B", "C", "D0", "D3")
SEEDS = (42, 43, 44, 45, 46)
STRATEGIES = ("full", "head", "slow", "anchor")
STEPS = (0, 24, 72, 144, 240)
GROUPS = ("backbone", "readout")
REPLAY_FIELDS = ("pred", "fit_rmse", "val_rmse")
BANDS = {"all": slice(None), "8_19": slice(6, 18), "13_23": slice(11, 22)}
SLOW_RATIO = 0.2
ANCHOR_FACTOR = 2 ** (-1 / 72)
REPLAY_TOL = 1e-4
CUBE = (23, 12, 22)
REPO = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def directory(path, *, missing_ok=False):
    require(not path.is_symlink() and (path.is_dir() or (missing_ok and not path.exists())),
            f"Missing or linked directory: {path.name}")


def absent(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {path.name}")


def paths(root, model, seed, *, new=False):
    require(model in MODELS and type(seed) is int and seed in SEEDS, "Invalid model or seed")
    for path in (root, root / "dev", root / "dev" / model, root / "dev" / model / str(seed)):
        directory(path)
    output = root / "retention" / model
    directory(output.parent, missing_ok=new)
    directory(output, missing_ok=new)
    npz, receipt = output / f"{seed}.npz", output / f"{seed}.json"
    if new:
        absent(npz)
        absent(receipt)
    return root / "dev" / model / str(seed), npz, receipt


def rmse_cells(pred, truth):
    np = ot._require_numpy()
    return np.sqrt(np.mean((np.asarray(pred, dtype=np.float64) - truth) ** 2, axis=-3))


def read_development(path, model, seed):
    """Verify only this job's fixed checkpoint, signed development array and manifest."""
    from ocean_memory import select as ms
    from ocean import select as osel

    np = ot._require_numpy()
    done_path = path / "done.json"
    done_sha = ms.digest(done_path)
    done = ms.strict_json(done_path)
    cfg = mt.default_config_for(model)
    epochs = cfg.pre_checkpoints
    require(done.get("stage") == "develop" and done.get("model") == model
            and type(done.get("seed")) is int and done["seed"] == seed
            and done.get("epochs") == list(epochs) and done.get("modes") == ["full", "head"]
            and done.get("steps") == list(STEPS)
            and all(type(x) is int for x in done["epochs"] + done["steps"]),
            "Unexpected development identity or schedule")
    osel.validate_config_dict(done["config"], "development", expected=cfg.to_dict())
    ms.check_telemetry(done)
    code, combined = mt.training_code_digests(model, REPO)
    require(done["code_sha256"] == code and done["code_digest"] == combined,
            "Training code fingerprint differs")
    data = osel.validate_data_digest(done["data_digest"], "development",
                                     expected_archives=osel.DEV_ARCHIVE_NAMES,
                                     expected_issue_keys=osel.DEV_ISSUE_COUNT_KEYS)
    require(done["data_sha256"] == {name: item["sha256"] for name, item in data["archives"].items()},
            "Inconsistent input fingerprints")
    pre = done["pre_sha256"]
    require(isinstance(pre, dict) and set(pre) == set(map(str, epochs))
            and all(ot._is_sha256_hex(sha) for sha in pre.values()), "Incomplete checkpoint map")
    source = {"done.json": done_sha,
              "pre04.pt": ms.signed_file(path / "pre04.pt", pre, "4"),
              "dev.npz": ms.signed_file(path / "dev.npz", done, "dev_sha256")}
    shape = (len(epochs), 2, len(STEPS))
    arrays = ms.load_arrays(path / "dev.npz", {"pred": shape + CUBE, "truth": CUBE,
                                                 "fit_rmse": shape, "val_rmse": shape})
    require(np.all(arrays["fit_rmse"] >= 0) and np.all(arrays["val_rmse"] >= 0)
            and np.allclose(rmse_cells(arrays["pred"], arrays["truth"]).mean(axis=(-2, -1)),
                            arrays["val_rmse"], atol=1e-7, rtol=0), "Inconsistent development RMSE")
    for key in REPLAY_FIELDS:
        require(np.array_equal(arrays[key][:, 0, 0], arrays[key][:, 1, 0]),
                f"Development cold starts differ: {key}")
    epoch = epochs.index(4)
    reference = {key: arrays[key][epoch] for key in REPLAY_FIELDS}
    reference["truth"] = arrays["truth"]
    return cfg, done, source, reference


def verify_soda_files(data, dmod):
    """Check only SODA source bytes against the local receipt and published file manifest."""
    from ocean_memory import select as ms

    spec = dmod.SOURCES["SODA"]
    filenames = (spec.input_file, spec.label_file)
    inventory = data / "verified.sha256"
    manifest = REPO / "docs" / "zenodo-4646653.json"
    ms.check_file(inventory)
    ms.check_file(manifest)
    sha = dmod._parse_sha256_file(inventory)
    official = dmod._parse_manifest_file(manifest, filenames)
    verified = {}
    for name in filenames:
        path = data / name
        ms.check_file(path)
        size, sha256, md5 = dmod._hash_file_once(path)
        require(sha256 == sha.get(name) and (size, md5) == official.get(name),
                f"SODA source fingerprint mismatch: {name}")
        verified[name] = {"sha256": sha256, "md5": md5, "size": size}
    return verified


def parameter_groups(model, set_transfer):
    """Partition every parameter by its actual head-transfer trainability."""
    mt._configure_transfer(model, "retention", "head", set_transfer)
    groups = {"backbone": [], "readout": []}
    for name, param in model.named_parameters():
        groups["readout" if param.requires_grad else "backbone"].append(name)
    return groups


def relative_norms(model, initial, groups, denominators):
    th = ot._require_torch()
    params = dict(model.named_parameters())
    with th.no_grad():
        return [math.sqrt(sum(float((params[name].detach().double() - initial[name].double())
                                   .square().sum().item()) for name in groups[group])) / denom
                for group, denom in zip(GROUPS, denominators)]


def anchor_step(model, initial, backbone):
    th = ot._require_torch()
    with th.no_grad():
        params = dict(model.named_parameters())
        for name in backbone:
            param = params[name]
            param.copy_(initial[name] + ANCHOR_FACTOR * (param - initial[name]))


def make_optimizer(model, strategy, cfg, groups):
    th = ot._require_torch()
    if strategy == "slow":
        params = dict(model.named_parameters())
        parameters = [{"params": [params[name] for name in groups[group]],
                       "lr": cfg.ft_lr * (SLOW_RATIO if group == "backbone" else 1.0)}
                      for group in GROUPS]
    else:
        parameters = [p for p in model.parameters() if p.requires_grad]
    return th.optim.AdamW(parameters, lr=cfg.ft_lr, weight_decay=cfg.weight_decay)


def evaluate(model, dmod, soda, fit, val, fit_truth, val_truth, cfg, flags):
    th = ot._require_torch()
    rng = th.get_rng_state()
    buffers = mt._snapshot_buffers(model)
    try:
        model.eval()
        fit_pred = ot.evaluate_cube(model, dmod, soda, fit, cfg.batch_size)
        val_pred = ot.evaluate_cube(model, dmod, soda, val, cfg.batch_size)
        mt._assert_buffers_unchanged(model, buffers, "retention eval")
    finally:
        th.set_rng_state(rng)
        model.train()
    require(mt._snapshot_training_flags(model) == flags, "Training flags changed at evaluation")
    return val_pred, rmse_cells(fit_pred, fit_truth), rmse_cells(val_pred, val_truth)


def trajectory(model_name, seed, strategy, cfg, build, set_transfer, state, groups,
               dmod, soda, fit, val, fit_truth, val_truth):
    """Repeat the production initialization, AdamW, shuffle and dropout sequence."""
    np, th = ot._require_numpy(), ot._require_torch()
    require(strategy in STRATEGIES, "Unknown retention strategy")
    th.manual_seed(seed)
    model = build(model_name, months=cfg.months).to("cpu")
    model.load_state_dict(state, strict=True)
    mt._assert_model_finite(model, "retention initial state")
    mode = "head" if strategy == "head" else "full"
    _, _, flags, frozen, buffers = mt._configure_transfer(model, model_name, mode, set_transfer)
    params = dict(model.named_parameters())
    require(set(params) == set(groups["backbone"]) | set(groups["readout"])
            and {name for name, p in params.items() if not p.requires_grad}
            == (set(groups["backbone"]) if mode == "head" else set()), "Transfer groups changed")
    initial = {name: p.detach().clone() for name, p in params.items()}
    denominators = [math.sqrt(sum(float(initial[name].double().square().sum().item())
                                  for name in groups[group])) for group in GROUPS]
    require(all(math.isfinite(d) and d > 0 for d in denominators), "Undefined relative parameter norm")
    optimizer = make_optimizer(model, strategy, cfg, groups)
    stops = cfg.ft_steps
    pred = np.empty((len(stops),) + val_truth.shape, dtype=np.float32)
    fit_cells = np.empty((len(stops), 12, 22), dtype=np.float64)
    val_cells = np.empty_like(fit_cells)
    drift = np.empty((stops[-1] + 1, len(GROUPS)), dtype=np.float64)

    def record(step):
        drift[step] = relative_norms(model, initial, groups, denominators)
        if step in stops:
            index = stops.index(step)
            pred[index], fit_cells[index], val_cells[index] = evaluate(
                model, dmod, soda, fit, val, fit_truth, val_truth, cfg, flags)

    record(0)
    th.manual_seed(ot.derive_torch_seed(seed, "soda_torch"))
    step = epoch = 0
    while step < stops[-1]:
        epoch += 1
        rng = np.random.default_rng(ot.derive_seed(seed, "soda_shuffle", epoch))
        for idx in ot.iter_epoch_batches(len(fit.origin), cfg.batch_size, rng):
            mt._checked_train_step(model, optimizer, *ot._batch_to_cpu_tensors(dmod, soda, fit, idx),
                                   cfg.grad_clip, frozen_snapshot=frozen, buffer_snapshot=buffers,
                                   expected_training_flags=flags, context=f"retention {strategy}")
            if strategy == "anchor":
                anchor_step(model, initial, groups["backbone"])
            step += 1
            record(step)
            if step == stops[-1]:
                break
    return {"pred": pred, "fit_rmse_cells": fit_cells, "val_rmse_cells": val_cells,
            "fit_rmse": fit_cells.mean(axis=(-2, -1)), "val_rmse": val_cells.mean(axis=(-2, -1)),
            "drift": drift}


def replay_errors(arrays, reference):
    np = ot._require_numpy()
    errors = np.stack([np.abs(arrays[key][:2] - reference[key]).reshape(2, len(STEPS), -1)
                       .max(axis=-1) for key in REPLAY_FIELDS], axis=-1)
    require(np.isfinite(errors).all() and errors.max() <= REPLAY_TOL,
            f"Full/head development replay differs (max abs {errors.max():.6g})")
    return errors


def validate_arrays(arrays, reference):
    np = ot._require_numpy()
    require(np.array_equal(arrays["truth"], reference["truth"]), "SODA development truth differs")
    require(np.allclose(rmse_cells(arrays["pred"], arrays["truth"]), arrays["val_rmse_cells"],
                        atol=1e-12, rtol=0), "Validation cell RMSE differs")
    for key in ("fit_rmse", "val_rmse"):
        require(np.all(arrays[key + "_cells"] >= 0)
                and np.allclose(arrays[key], arrays[key + "_cells"].mean(axis=(-2, -1)),
                                atol=1e-12, rtol=0), f"Inconsistent {key}")
    for key in REPLAY_FIELDS + ("fit_rmse_cells", "val_rmse_cells"):
        require(np.all(arrays[key][:, 0] == arrays[key][0, 0]), f"Cold starts differ: {key}")
    drift = arrays["drift"]
    require(np.isfinite(drift).all() and np.all(drift >= 0) and np.all(drift[:, 0] == 0)
            and np.all(drift[1, :, 0] == 0), "Invalid relative drift or head backbone moved")
    require(np.array_equal(replay_errors(arrays, reference), arrays["replay_max_abs"]),
            "Stored replay errors differ")


def recipe():
    return {"epoch": 4, "strategies": list(STRATEGIES), "steps": list(STEPS),
            "groups": list(GROUPS), "slow_backbone_lr_ratio": SLOW_RATIO,
            "anchor_displacement_factor": ANCHOR_FACTOR, "replay_fields": list(REPLAY_FIELDS),
            "replay_tol": REPLAY_TOL}


def run(root, data, model, seed, threads=4):
    from ocean_memory import select as ms

    np, th = ot._require_numpy(), ot._require_torch()
    root, data = Path(root), Path(data)
    devdir, npz_path, receipt_path = paths(root, model, seed, new=True)
    cfg, done, source, reference = read_development(devdir, model, seed)
    require(type(threads) is int and threads == done["threads"], "Thread count differs from development")
    ot.configure_cpu(threads)
    dmod = ot._load_data_module()
    file_sha = verify_soda_files(data, dmod)
    soda = dmod.load_archive(data, "SODA")
    require(ot.archive_digest(soda) == done["data_digest"]["archives"]["SODA"],
            "Loaded SODA fingerprint differs")
    fit = dmod.make_issues(soda, *cfg.soda_dev_train_range, months=cfg.months)
    val = dmod.make_issues(soda, *cfg.soda_dev_val_range, months=cfg.months)
    require(len(fit.origin) == done["data_digest"]["issue_counts"]["soda_dev_train"]
            and len(val.origin) == done["data_digest"]["issue_counts"]["soda_dev_val"],
            "Development issue counts differ")
    fit_truth = dmod.cube(fit, fit.y)
    val_truth = dmod.cube(val, val.y)
    require(fit_truth.shape == (70, 12, 22) and np.isfinite(fit_truth).all()
            and np.array_equal(val_truth, reference["truth"]), "Development truth mismatch")
    build, set_transfer = mt.load_model_adapter(model)
    th.manual_seed(seed)
    probe = build(model, months=cfg.months).to("cpu")
    state = mt._load_verified_state_dict(devdir / "pre04.pt", "retention pre04", model=probe)
    require(ot.count_parameters(probe)[0] == done["params"], "Parameter count differs")
    groups = parameter_groups(probe, set_transfer)
    counts = {group: sum(dict(probe.named_parameters())[name].numel() for name in groups[group])
              for group in GROUPS}
    require(done["mode_trainable"] == {"full": sum(counts.values()), "head": counts["readout"]},
            "Transfer parameter counts differ")
    del probe
    results = [trajectory(model, seed, strategy, cfg, build, set_transfer, state, groups,
                          dmod, soda, fit, val, fit_truth, val_truth) for strategy in STRATEGIES]
    arrays = {key: np.stack([row[key] for row in results]) for key in results[0]}
    arrays["truth"] = val_truth
    arrays["replay_max_abs"] = replay_errors(arrays, reference)
    validate_arrays(arrays, reference)
    for name, sha in source.items():
        ms.digest(devdir / name, sha)
    paths(root, model, seed, new=True)
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    ms.publish(npz_path, payload.getvalue())
    receipt = {"stage": "retention", "model": model, "seed": seed, "recipe": recipe(),
               "config": cfg.to_dict(), "threads": threads, "development": source,
               "data_sha256": done["data_sha256"], "data_digest_sha256": done["data_digest"]["sha256"],
               "soda_files": file_sha,
               "script_sha256": ms.digest(Path(__file__)), "npz_sha256": ms.digest(npz_path),
               "parameter_groups": groups, "parameter_counts": counts,
               "fit_rmse": arrays["fit_rmse"].tolist(), "val_rmse": arrays["val_rmse"].tolist(),
               "replay_max_abs": arrays["replay_max_abs"].tolist()}
    ms.publish(receipt_path, ms.json_bytes(receipt))
    return receipt


def read_retention(root, model, seed):
    from ocean_memory import select as ms
    from ocean import select as osel

    np = ot._require_numpy()
    devdir, npz, receipt_path = paths(root, model, seed)
    cfg, done, source, reference = read_development(devdir, model, seed)
    receipt = ms.strict_json(receipt_path)
    require(receipt.get("stage") == "retention" and receipt.get("model") == model
            and type(receipt.get("seed")) is int and receipt["seed"] == seed
            and receipt.get("recipe") == recipe() and receipt.get("development") == source
            and receipt.get("data_sha256") == done["data_sha256"]
            and receipt.get("data_digest_sha256") == done["data_digest"]["sha256"]
            and receipt.get("script_sha256") == ms.digest(Path(__file__)), "Retention receipt mismatch")
    osel.validate_config_dict(receipt["config"], "retention", expected=cfg.to_dict())
    require(type(receipt.get("threads")) is int and receipt["threads"] == done["threads"],
            "Invalid retention thread count")
    from ocean import data as dmod
    spec = dmod.SOURCES["SODA"]
    names = (spec.input_file, spec.label_file)
    published = dmod._parse_manifest_file(REPO / "docs" / "zenodo-4646653.json", names)
    soda_files = receipt["soda_files"]
    require(isinstance(soda_files, dict) and set(soda_files) == set(names)
            and all(isinstance(item, dict) and set(item) == {"sha256", "md5", "size"}
                    and ot._is_sha256_hex(item["sha256"])
                    and type(item["size"]) is int
                    and (item["size"], item["md5"]) == published.get(name)
                    for name, item in soda_files.items()), "Invalid SODA file fingerprint receipt")
    groups, counts = receipt["parameter_groups"], receipt["parameter_counts"]
    require(set(groups) == set(counts) == set(GROUPS)
            and all(isinstance(groups[g], list) and groups[g]
                    and all(isinstance(name, str) for name in groups[g]) for g in GROUPS)
            and len(set(groups["backbone"] + groups["readout"])) == sum(map(len, groups.values()))
            and all(type(counts[g]) is int and counts[g] > 0 for g in GROUPS)
            and done["mode_trainable"] == {"full": sum(counts.values()), "head": counts["readout"]},
            "Parameter group receipt mismatch")
    ms.signed_file(npz, receipt, "npz_sha256")
    shape = (len(STRATEGIES), len(STEPS))
    arrays = ms.load_arrays(npz, {"pred": shape + CUBE, "truth": CUBE,
                                  "fit_rmse": shape, "val_rmse": shape,
                                  "fit_rmse_cells": shape + CUBE[1:], "val_rmse_cells": shape + CUBE[1:],
                                  "drift": (len(STRATEGIES), STEPS[-1] + 1, len(GROUPS)),
                                  "replay_max_abs": (2, len(STEPS), len(REPLAY_FIELDS))})
    validate_arrays(arrays, reference)
    for key in ("fit_rmse", "val_rmse", "replay_max_abs"):
        require(np.array_equal(receipt[key], arrays[key]), f"Retention summary differs: {key}")
    return receipt, arrays


def aggregate(model, members, truth):
    from ocean import select as osel

    np = ot._require_numpy()
    require(len(members) == len(SEEDS), "Incomplete seed set")
    fits = np.stack([a["fit_rmse"] for a in members])
    predictions = np.stack([a["pred"] for a in members])
    seed_cells = rmse_cells(predictions, truth)
    vals = seed_cells.mean(axis=(-2, -1))
    drifts = np.stack([a["drift"] for a in members])
    errors = np.stack([a["replay_max_abs"] for a in members])
    ensemble = predictions.mean(axis=0, dtype=np.float64)
    ensemble_cells = rmse_cells(ensemble, truth)
    rows = []
    for i, strategy in enumerate(STRATEGIES):
        for j, step in enumerate(STEPS):
            fit, val = fits[:, i, j], vals[:, i, j]
            prev = max(j - 1, 0)
            row = {"model": model, "strategy": strategy, "epoch": 4, "step": step, "n_seeds": len(SEEDS),
                   "mean_fit_rmse": float(fit.mean()), "mean_val_rmse": float(val.mean()),
                   "mean_backbone_drift": float(drifts[:, i, step, 0].mean()),
                   "mean_readout_drift": float(drifts[:, i, step, 1].mean()),
                   "fit_down_val_up_prev": int(np.count_nonzero((fit < fits[:, i, prev]) &
                                                               (val > vals[:, i, prev]))),
                   "val_better_than_full": int(np.count_nonzero(val < vals[:, 0, j])),
                   "replay_max_abs": float(errors[:, i, j].max()) if i < 2 else ""}
            r = osel.pearson_r_cells(ensemble[i, j], truth, allow_undefined=True)
            for band, split in BANDS.items():
                row[f"mean_seed_val_rmse_{band}"] = float(seed_cells[:, i, j, :, split].mean())
                row[f"ensemble_val_rmse_{band}"] = float(ensemble_cells[i, j, :, split].mean())
                corr = r[:, split]
                row[f"ensemble_val_r_{band}"] = float(corr.mean()) if np.isfinite(corr).all() else ""
            rows.append(row)
    return rows


def summarize(root, out):
    from ocean_memory import select as ms

    np = ot._require_numpy()
    root, out = Path(root), Path(out)
    require(out.absolute() == (root / "retention_summary.csv").absolute(), "Unexpected summary path")
    absent(out)
    directory(root)
    ms.exact_dirs(root / "retention", MODELS)
    rows, truth, data, soda_files = [], None, None, None
    for model in MODELS:
        expected = {f"{seed}.{suffix}" for seed in SEEDS for suffix in ("npz", "json")}
        require({p.name for p in (root / "retention" / model).iterdir()} == expected,
                f"Incomplete or unexpected retention files: {model}")
        members, groups = [], None
        for seed in SEEDS:
            receipt, arrays = read_retention(root, model, seed)
            if truth is None:
                truth = arrays["truth"]
                data = receipt["data_sha256"], receipt["data_digest_sha256"]
                soda_files = receipt["soda_files"]
            require(np.array_equal(arrays["truth"], truth)
                    and (receipt["data_sha256"], receipt["data_digest_sha256"]) == data
                    and receipt["soda_files"] == soda_files, "Retention input fingerprints disagree")
            if groups is None:
                groups = receipt["parameter_groups"], receipt["parameter_counts"]
            require(groups == (receipt["parameter_groups"], receipt["parameter_counts"]),
                    "Retention parameter groups disagree")
            members.append(arrays)
        rows.extend(aggregate(model, members, truth))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    ms.publish(out, stream.getvalue().encode("utf-8"))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("run")
    worker.add_argument("--root", required=True, type=Path)
    worker.add_argument("--data", required=True, type=Path)
    worker.add_argument("--model", required=True, choices=MODELS)
    worker.add_argument("--seed", required=True, type=int, choices=SEEDS)
    worker.add_argument("--threads", type=int, default=4)
    summary = commands.add_parser("summarize")
    summary.add_argument("--root", required=True, type=Path)
    summary.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.root, args.data, args.model, args.seed, args.threads)
    else:
        summarize(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
