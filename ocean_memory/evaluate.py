"""Freeze all refits before opening the audited historical hindcast."""
import argparse
import importlib
import io
from pathlib import Path

import numpy as np

from ocean import data as ocean_data
from ocean import select as legacy
from ocean import train
from ocean_memory import select


CUBE = (34, 12, 22)


def model_adapter(name):
    family = "models" if name in select.D_MODELS else "controls"
    return importlib.import_module(f"ocean_memory.{family}")


def checked_model(path, name, mode):
    import torch

    adapter = model_adapter(name)
    model = adapter.build(name, months=3).cpu()
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    select.require(isinstance(state, dict) and set(state) == set(expected),
                   f"Invalid state dictionary: {name}")
    for key, actual in state.items():
        reference = expected[key]
        select.require(isinstance(actual, torch.Tensor) and actual.device.type == "cpu"
                       and actual.shape == reference.shape and actual.dtype == reference.dtype
                       and not actual.is_complex() and torch.isfinite(actual).all().item(),
                       f"Invalid state tensor: {name}/{key}")
    model.load_state_dict(state, strict=True)
    adapter.set_transfer(model, mode)
    return model


def freeze_state(root, previous, repo=select.REPO):
    """Recompute selection, verify exact refit identities and validate every weight."""
    selection = select.verify_selection(root, previous, repo)
    selection_sha = select.digest(root / "selection.json")
    select.exact_dirs(root / "refit", select.EVAL_LABELS)
    receipts = {}
    code_paths = set(legacy.CORE_CODE_RELPATHS) | {
        "ocean/select.py", "ocean_memory/__init__.py", "ocean_memory/select.py",
        "ocean_memory/evaluate.py", "ocean_memory/training.py",
        "ocean_memory/controls.py", "ocean_memory/models.py",
    }
    for label in select.EVAL_LABELS:
        entry = selection["runs"][label]
        model, epoch, mode = entry["model"], entry["epoch"], entry["mode"]
        epochs, _ = select.schedule(model)
        config = dict(legacy.EXPECTED_TRAIN_CONFIG)
        config.update(pre_epochs=max(epochs), pre_checkpoints=list(epochs))
        model_dir = root / "refit" / label
        select.exact_dirs(model_dir, map(str, select.SEEDS))
        receipts[label] = {}
        for seed in select.SEEDS:
            directory = model_dir / str(seed)
            done_path, weight_path = directory / "done.json", directory / "model.pt"
            done = select.strict_json(done_path)
            select.require(done.get("stage") == "refit" and done.get("label") == label
                           and type(done.get("seed")) is int and done["seed"] == seed
                           and type(done.get("epoch")) is int and type(done.get("step")) is int
                           and all(done.get(key) == value for key, value in entry.items()),
                           f"Refit schedule mismatch: {label}/{seed}")
            select.check_telemetry(done)
            legacy.validate_config_dict(done["config"], "refit", expected=config)
            dev = selection["dev_artifacts"][model][str(seed)]
            expected = {
                "selection_sha256": selection_sha,
                "dev_summary_sha256": selection["dev_summary_sha256"],
                "dev_done_sha256": dev["done_sha256"],
                "dev_npz_sha256": dev["dev_sha256"],
                "pre_sha256": dev["pre_sha256"][str(epoch)],
            }
            select.require(all(done.get(key) == value for key, value in expected.items()),
                           f"Refit receipt disagrees with selection: {label}/{seed}")
            data = legacy.validate_data_digest(
                done["data_digest"], "refit", expected_archives=legacy.REFIT_ARCHIVE_NAMES,
                expected_issue_keys=legacy.REFIT_ISSUE_COUNT_KEYS,
            )
            select.require(data["archives"]["SODA"] == selection["data_digest"]["archives"]["SODA"]
                           and data["issue_counts"] == {"soda_refit": 1197}
                           and done["data_sha256"] == {"SODA": selection["data_sha256"]["SODA"]},
                           f"Refit input fingerprints differ: {label}/{seed}")
            select.check_code(done["code_sha256"], model, repo)
            select.require(done["code_digest"] == legacy._compute_code_digest(done["code_sha256"]),
                           f"Refit combined source digest differs: {label}/{seed}")
            dev_dir = root / "dev" / model / str(seed)
            dev_done = select.strict_json(dev_dir / "done.json")
            select.require(done["code_sha256"] == dev_done["code_sha256"],
                           f"Development and refit source maps differ: {label}/{seed}")
            code_paths.update(done["code_sha256"])
            weight_sha = select.signed_file(weight_path, done, "model_sha256")
            network = checked_model(weight_path, model, mode)
            total, trainable = train.count_parameters(network)
            select.require(select.check_int(done.get("trainable"))
                           and total == done["params"] == selection["params"][model]
                           and trainable == done["trainable"]
                           and (trainable == total if mode == "full" else trainable < total)
                           and dev_done["mode_trainable"][mode] == trainable,
                           f"Parameter budget mismatch: {label}/{seed}")
            if mode == "head" or entry["step"] == 0:
                import torch

                pre = checked_model(dev_dir / f"pre{epoch:02d}.pt", model, mode)
                current = network.state_dict()
                initial = pre.state_dict()
                # Persistent grid geometry and calendar buffers are part of the
                # locked representation even when the forecast head is trained.
                trainable_keys = {name for name, param in network.named_parameters()
                                  if param.requires_grad}
                keys = current.keys() if entry["step"] == 0 else current.keys() - trainable_keys
                select.require(all(torch.equal(current[key], initial[key]) for key in keys),
                               f"Locked or zero-update parameters changed: {label}/{seed}")
            receipts[label][str(seed)] = {
                **expected, "done_sha256": select.digest(done_path),
                "model_sha256": weight_sha, "params": total, "trainable": trainable,
            }
    code = {path: select.digest(repo / path) for path in sorted(code_paths)}
    return {
        "schema_version": 1, "primary": selection["primary"], "seeds": list(select.SEEDS),
        "runs": selection["runs"], "selection_sha256": selection_sha,
        "dev_summary_sha256": selection["dev_summary_sha256"],
        "previous_audit_sha256": selection["previous_audit_sha256"],
        "previous_selection_sha256": selection["previous_selection_sha256"],
        "code_sha256": code, "refit": receipts,
    }


def ensure_absent(path):
    select.require(not (path.exists() or path.is_symlink()),
                   f"Result already exists or started: {path.name}")


def freeze_run(root, previous, repo=select.REPO):
    ensure_absent(root / "freeze.json")
    ensure_absent(root / "eval")
    frozen = freeze_state(root, previous, repo)
    select.publish(root / "freeze.json", select.json_bytes(frozen))
    return frozen


def verify_freeze(root, previous, repo=select.REPO):
    actual = select.strict_json(root / "freeze.json")
    expected = freeze_state(root, previous, repo)
    select.require(select.json_bytes(actual) == select.json_bytes(expected),
                   "Freeze differs from independently verified artifacts")
    return actual


def load_previous_predictions(previous, frozen):
    """Open the old hindcast only once all new refits have been frozen."""
    audit_path = previous / "metadata" / "audit.json"
    select.digest(audit_path, frozen["previous_audit_sha256"])
    audit = select.strict_json(audit_path)
    select.require(audit.get("seeds") == list(select.SEEDS)
                   and {"B", "C", "Hu"} <= set(audit["models"]),
                   "Previous hindcast model or seed list mismatch")
    path = previous / "eval" / "predictions.npz"
    sha = select.signed_file(path, audit["artifact_digests"], "predictions_sha256")
    shapes = {name: (len(select.SEEDS),) + CUBE for name in audit["models"]}
    shapes.update({"truth": CUBE, "Ham": CUBE})
    with np.load(path, allow_pickle=False) as archive:
        select.require(len(archive.files) == len(shapes) and set(archive.files) == set(shapes),
                       "Previous hindcast has unexpected keys")
        arrays = {}
        for name, shape in shapes.items():
            select.exact_array(archive, name, shape)
            if name in ("B", "C", "Hu", "truth", "Ham"):
                arrays[name] = archive[name]
    return arrays, sha


def verify_godas_sources(data_dir):
    spec = ocean_data.SOURCES["GODAS"]
    files = (spec.input_file, spec.label_file)
    hashes = ocean_data._parse_sha256_file(data_dir / "verified.sha256")
    official = ocean_data._parse_manifest_file(ocean_data._default_manifest_path(), files)
    verified = {}
    for name in files:
        path = data_dir / name
        select.check_file(path)
        size, sha, md5 = ocean_data._hash_file_once(path)
        select.require(sha == hashes.get(name) and (size, md5) == official.get(name),
                       f"GODAS source checksum mismatch: {name}")
        verified[name] = {"sha256": sha, "md5": md5, "size": size}
    return verified


def check_truth(archive, issues, old_truth):
    truth = ocean_data.cube(issues, issues.y)
    raw = np.broadcast_to(archive.labels[0, 2:36, :, None], CUBE)
    select.require(truth.shape == CUBE and np.isfinite(truth).all()
                   and len(issues.origin) == 429 and np.array_equal(truth, raw)
                   and np.array_equal(truth, old_truth),
                   "Raw GODAS labels, issue cube and audited truth differ")
    return truth


def replay_errors(arrays):
    errors = {}
    for label, old in (("BR", "B"), ("CR", "C")):
        error = np.abs(arrays[label].astype(np.float64) - arrays[old].astype(np.float64))
        select.require(error.shape == (len(select.SEEDS),) + CUBE and np.isfinite(error).all(),
                       f"Invalid historical replay: {label}")
        errors[label] = {"max_abs": float(error.max()), "n_points": int(error.size)}
        select.require(errors[label]["max_abs"] <= select.REPLAY_TOL,
                       f"Historical replay failed: {label}, max_abs={errors[label]['max_abs']}")
    return errors


def predict_run(root, previous, data_dir, threads=4, batch_size=32, repo=select.REPO):
    select.require(select.check_int(threads) and select.check_int(batch_size),
                   "Threads and batch size must be positive integers")
    ensure_absent(root / "eval")
    train.configure_cpu(threads)
    frozen = verify_freeze(root, previous, repo)
    old, old_predictions_sha = load_previous_predictions(previous, frozen)
    source_hashes = verify_godas_sources(data_dir)
    archive = ocean_data.load_archive(data_dir, "GODAS")
    issues = ocean_data.make_issues(archive, 2, 36, months=3)
    truth = check_truth(archive, issues, old["truth"])
    arrays = dict(old)
    arrays["truth"] = truth
    for label in select.EVAL_LABELS:
        entry = frozen["runs"][label]
        cubes = []
        for seed in select.SEEDS:
            path = root / "refit" / label / str(seed) / "model.pt"
            select.digest(path, frozen["refit"][label][str(seed)]["model_sha256"])
            model = checked_model(path, entry["model"], entry["mode"])
            cubes.append(train.evaluate_cube(model, ocean_data, archive, issues, batch_size))
        arrays[label] = np.stack(cubes)
    errors = replay_errors(arrays)
    select.require(all(np.isfinite(array).all() for array in arrays.values()),
                   "Non-finite hindcast forecast")
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    prediction_path = root / "eval" / "predictions.npz"
    select.publish(prediction_path, payload.getvalue())
    summary = {
        "primary": frozen["primary"], "seeds": list(select.SEEDS),
        "freeze_sha256": select.digest(root / "freeze.json"),
        "predictions_path": "eval/predictions.npz",
        "predictions_sha256": select.digest(prediction_path),
        "previous_predictions_sha256": old_predictions_sha,
        "godas_source_hashes": source_hashes,
        "godas_data_sha256": train.archive_digest(archive)["sha256"],
        "replay": errors, "replay_tolerance": select.REPLAY_TOL,
        "shapes": {key: list(array.shape) for key, array in arrays.items()},
        "threads": threads, "batch_size": batch_size,
    }
    select.publish(root / "eval" / "summary.json", select.json_bytes(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "predict"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--root", required=True, type=Path)
        sub.add_argument("--previous", required=True, type=Path)
        if command == "predict":
            sub.add_argument("--data", required=True, type=Path)
            sub.add_argument("--threads", default=4, type=int)
            sub.add_argument("--batch-size", default=32, type=int)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        train.configure_cpu(1)
        freeze_run(args.root, args.previous)
        print("All 60 refits frozen.")
    else:
        predict_run(args.root, args.previous, args.data, args.threads, args.batch_size)
        print("Historical hindcast archived.")


if __name__ == "__main__":
    main()
