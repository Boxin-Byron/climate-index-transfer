"""Sign the independent cell refits, then run the locked historical hindcast."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import re

from ocean_cell import contract as c


CUBE = (34, 12, 22)
BOUNDS = (2, 36)
BATCH_SIZE = 32
ANCHOR = "results/ocean/metadata/audit.json"
BASELINE_DIGESTS = {
    "selection_sha256",
    "freeze_sha256",
    "predictions_sha256",
    "dev_summary_csv_sha256",
    "truth_sha256",
    "data_digest_sha256",
}
EVAL_CODE = (
    "ocean/evaluate.py",
    "ocean_cell/select.py",
    "ocean_cell/evaluate.py",
    ANCHOR,
    "results/Ham_scores.json",
    "results/nino34/grid/cells.csv",
)


def distinct_roots(root, baseline):
    root, baseline = Path(root), Path(baseline)
    for directory in (root, baseline):
        c.require(directory.is_dir() and not directory.is_symlink(), "Invalid run directory")
    a, b = root.resolve(), baseline.resolve()
    c.require(
        a != b and a not in b.parents and b not in a.parents,
        "The new run and audited baseline must be independent",
    )


def code_digests(doc):
    return {**doc["code_sha256"], **{name: c.digest(c.REPO / name) for name in EVAL_CODE}}


def baseline_receipt(baseline):
    """Check the exact published legacy audit, without opening any predictions."""
    metadata = Path(baseline) / "metadata"
    c.require(metadata.is_dir() and not metadata.is_symlink(), "Invalid baseline metadata")
    audit, sha = c.read_record(metadata / "audit.json")
    anchor, _ = c.read_record(c.REPO / ANCHOR)
    # Text checkout conventions may differ across platforms. Compare the full
    # parsed audit and retain the digest of the original baseline bytes as well.
    c.require(c.encode(audit) == c.encode(anchor), "Baseline differs from the published audit")
    c.require(
        audit["schema_version"] == 1
        and audit["models"] == ["A", "B", "C", "Hu"]
        and audit["models_scored"] == ["A", "B", "C", "Hu", "Ham"]
        and audit["seeds"] == list(c.SEEDS)
        and all(
            audit["reviews"].get(k) is True
            for k in ("selection_passed", "final_passed", "scores_pass", "physics_pass")
        ),
        "Legacy baseline audit is incomplete",
    )
    c.require(
        audit["time_ranges"]["godas_eval_rows"] == list(BOUNDS)
        and audit["time_ranges"]["godas_eval_target_years"] == "1984-2017"
        and audit["fixed_method"]["input_months"] == 3
        and audit["fixed_method"]["lead_range"] == [2, 23],
        "Baseline historical target definition differs",
    )
    digests = audit["artifact_digests"]
    c.require(
        set(digests) == BASELINE_DIGESTS and all(c.valid_hash(v) for v in digests.values()),
        "Incomplete baseline artifact signatures",
    )
    return {"audit_sha256": sha, "artifact_digests": digests, "models": audit["models"]}


def _exact_dirs(directory, names, *, worker_sidecars=False):
    c.require(directory.is_dir() and not directory.is_symlink(), "Invalid refit tree")
    names = set(names)
    actual = set()
    for entry in directory.iterdir():
        c.require(not entry.is_symlink(), "Linked refit artifact")
        if entry.name in names:
            c.require(entry.is_dir(), "Expected refit directory")
            actual.add(entry.name)
        else:
            # Training retains lock files and quarantined failed attempts. Only
            # these known names may accompany the five completed seed folders.
            lock = re.fullmatch(r"\.(\d+)\.lock", entry.name)
            failed = re.fullmatch(r"\.(\d+)(?:\.work)?\.failed\.\d+", entry.name)
            c.require(
                worker_sidecars
                and (
                    (lock and lock[1] in names and entry.is_file())
                    or (failed and failed[1] in names and entry.is_dir())
                ),
                f"Unexpected refit artifact: {entry.name}",
            )
    c.require(actual == names, "Incomplete refit tree")


def check_refit_tree(root):
    """Require one and only one completed model for every registered identity."""
    directory = Path(root) / "refit"
    _exact_dirs(directory, c.MODELS)
    for model in c.MODELS:
        _exact_dirs(directory / model, (f"L{x:02d}" for x in c.LEADS))
        for lead in c.LEADS:
            lead_dir = directory / model / f"L{lead:02d}"
            _exact_dirs(lead_dir, (f"S{x:02d}" for x in c.SEASONS))
            for season in c.SEASONS:
                season_dir = lead_dir / f"S{season:02d}"
                _exact_dirs(season_dir, map(str, c.SEEDS), worker_sidecars=True)
                for seed in c.SEEDS:
                    cell = season_dir / str(seed)
                    c.require(
                        {p.name for p in cell.iterdir()} == {"done.json", "model.pt"},
                        "Unexpected files in completed refit cell",
                    )


def checked_model(payload, name, params):
    """Load signed bytes with an exact architecture, including tensor dtypes."""
    import torch
    from ocean_cell import models

    network = models.build(name).cpu()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    expected = network.state_dict()
    c.require(
        c.param_count(network) == params and isinstance(state, dict) and set(state) == set(expected),
        "Model state or parameter count differs",
    )
    for key, reference in expected.items():
        actual = state[key]
        c.require(
            isinstance(actual, torch.Tensor)
            and actual.device.type == "cpu"
            and actual.shape == reference.shape
            and actual.dtype == reference.dtype
            and actual.layout == reference.layout
            and torch.isfinite(actual).all().item(),
            f"Invalid model tensor: {name}/{key}",
        )
    for key, buffer in network.named_buffers():
        if key in state:
            c.require(torch.equal(state[key], buffer), f"Fixed model buffer changed: {name}/{key}")
    network.load_state_dict(state, strict=True)
    return network.eval()


def _freeze_metadata(doc, protocol_sha, selection, sel_sha, baseline):
    return {
        "version": 1,
        "protocol_sha256": protocol_sha,
        "selection_sha256": sel_sha,
        "dev_summary_sha256": selection["dev_summary_sha256"],
        "primary": selection["primary"],
        "chosen": selection["chosen"],
        "models": list(c.MODELS),
        "leads": list(c.LEADS),
        "seasons": list(c.SEASONS),
        "seeds": list(c.SEEDS),
        "threads": doc["threads"],
        "counts": {"refit_models": len(c.MODELS) * len(c.LEADS) * len(c.SEASONS) * len(c.SEEDS)},
        "baseline": baseline_receipt(baseline),
        "code_sha256": code_digests(doc),
    }


def freeze_run(root, baseline):
    """Recompute development selection and sign every independent completed refit."""
    import torch
    from ocean.train import configure_cpu
    from ocean_cell.select import verify_selection

    root, baseline = Path(root), Path(baseline)
    distinct_roots(root, baseline)
    c.require(
        not (root / "eval").exists() and not (root / "eval").is_symlink(),
        "Historical evaluation already started",
    )
    if (root / "freeze.json").exists() and (root / "freeze.sha256").exists():
        raise FileExistsError("Freeze already completed")
    doc, protocol_sha = c.read_protocol(root)
    configure_cpu(doc["threads"])
    torch.use_deterministic_algorithms(True)
    selection, sel_sha = c.read_selection(root, protocol_sha)
    recomputed, recomputed_sha = verify_selection(root, doc, protocol_sha)
    c.require(
        recomputed_sha == sel_sha and c.encode(recomputed) == c.encode(selection),
        "Development selection differs from independent recomputation",
    )
    frozen = _freeze_metadata(doc, protocol_sha, selection, sel_sha, baseline)
    check_refit_tree(root)
    receipts = {}
    used_weights = set()
    for task in c.tasks():
        model, _, _, _ = task
        identity = c.key(*task)
        directory = c.cell_dir(root, "refit", *task)
        done = c.check_refit(root, doc, protocol_sha, selection, sel_sha, *task)
        signed_done, done_sha = c.read_record(directory / "done.json")
        c.require(c.encode(signed_done) == c.encode(done), "Refit receipt changed during freeze")
        model_sha = done["artifacts"]["model.pt"]
        c.require(model_sha not in used_weights, "Duplicate refit model across different cells")
        used_weights.add(model_sha)
        payload = c.checked_bytes(directory / "model.pt", model_sha)
        network = checked_model(payload, model, doc["params"][model])
        # Zero transfer epochs must preserve this cell's own selected pretraining
        # state exactly. Serialization metadata may differ between checkpoints.
        if selection["chosen"][model]["ft_epoch"] == 0:
            pre_name = f"pre{done['pre_epoch']:02d}.pt"
            pre_path = c.cell_dir(root, "develop", *task) / pre_name
            pre_payload = c.checked_bytes(pre_path, done["pre_sha256"])
            pre = checked_model(pre_payload, model, doc["params"][model]).state_dict()
            c.require(
                all(torch.equal(value, pre[name]) for name, value in network.state_dict().items()),
                "Zero-update refit differs from its signed pretraining state",
            )
        receipts[identity] = {"done_sha256": done_sha, "model_sha256": model_sha}
    c.require(len(receipts) == frozen["counts"]["refit_models"], "Incomplete refit receipts")
    c.require(
        c.read_protocol(root)[1] == protocol_sha
        and c.read_selection(root, protocol_sha)[1] == sel_sha
        and baseline_receipt(baseline) == frozen["baseline"]
        and code_digests(doc) == frozen["code_sha256"],
        "Freeze inputs changed during signing",
    )
    frozen["refit"] = receipts
    freeze_sha = c.seal(root, "freeze", frozen)
    return frozen, freeze_sha


def verify_freeze(root, baseline):
    """Check the signed manifest and identity universe, without reopening development archives."""
    root, baseline = Path(root), Path(baseline)
    distinct_roots(root, baseline)
    frozen, sha = c.read_seal(root, "freeze")
    doc, protocol_sha = c.read_protocol(root)
    selection, sel_sha = c.read_selection(root, protocol_sha)
    expected = _freeze_metadata(doc, protocol_sha, selection, sel_sha, baseline)
    c.require(
        c.encode({k: v for k, v in frozen.items() if k != "refit"}) == c.encode(expected),
        "Frozen model selection, source, or baseline changed",
    )
    check_refit_tree(root)
    receipts = frozen["refit"]
    c.require(set(receipts) == {c.key(*task) for task in c.tasks()}, "Incomplete frozen cell index")
    used_weights = set()
    for entry in receipts.values():
        c.require(
            set(entry) == {"done_sha256", "model_sha256"}
            and all(c.valid_hash(value) for value in entry.values())
            and entry["model_sha256"] not in used_weights,
            "Invalid frozen cell signature",
        )
        used_weights.add(entry["model_sha256"])
    return frozen, sha


def _read_frozen_refits(root, frozen, doc, selection):
    """Read and authenticate all checkpoints once before exposing historical data."""
    payloads = {}
    for task in c.tasks():
        model, lead, season, seed = task
        identity = c.key(*task)
        directory = c.cell_dir(root, "refit", *task)
        entry = frozen["refit"][identity]
        done, _ = c.read_record(directory / "done.json", entry["done_sha256"])
        expected = dict(
            stage="refit",
            model=model,
            lead=lead,
            season=season,
            seed=seed,
            params=doc["params"][model],
            threads=frozen["threads"],
            protocol_sha256=frozen["protocol_sha256"],
            selection_sha256=frozen["selection_sha256"],
            dev_done_sha256=selection["development"][identity],
            **frozen["chosen"][model],
        )
        c.require(
            all(c.encode(done.get(k)) == c.encode(v) for k, v in expected.items())
            and c.valid_hash(done.get("pre_sha256"))
            and done["artifacts"] == {"model.pt": entry["model_sha256"]},
            "Frozen refit identity mismatch",
        )
        payloads[identity] = c.checked_bytes(directory / "model.pt", entry["model_sha256"])
    return payloads


def _baseline_predictions(baseline, receipt):
    import numpy as np

    directory = Path(baseline) / "eval"
    c.require(directory.is_dir() and not directory.is_symlink(), "Invalid baseline evaluation directory")
    payload = c.checked_bytes(
        directory / "predictions.npz", receipt["artifact_digests"]["predictions_sha256"]
    )
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        expected = set(receipt["models"]) | {"Ham", "truth"}
        c.require(
            set(archive.files) == expected and len(archive.files) == len(expected),
            "Baseline prediction fields differ from the audit",
        )
        arrays = {name: archive[name] for name in ("Hu", "Ham", "truth")}
    for name, array in arrays.items():
        shape = (len(c.SEEDS),) + CUBE if name == "Hu" else CUBE
        c.require(
            array.dtype == np.float32 and array.shape == shape and np.isfinite(array).all(),
            f"Invalid audited baseline array: {name}",
        )
    return arrays


def verify_godas_sources(data_dir):
    from ocean import data

    spec = data.SOURCES["GODAS"]
    files = (spec.input_file, spec.label_file)
    c.regular(data_dir / "verified.sha256")
    hashes = data._parse_sha256_file(data_dir / "verified.sha256")
    official = data._parse_manifest_file(data._default_manifest_path(), files)
    verified = {}
    for name in files:
        size, sha, md5 = data._hash_file_once(c.regular(data_dir / name))
        c.require(
            sha == hashes.get(name) and (size, md5) == official.get(name),
            f"GODAS source checksum mismatch: {name}",
        )
        verified[name] = {"sha256": sha, "md5": md5, "size": size}
    return verified


def check_truth(archive, issues, previous_truth):
    import numpy as np
    from ocean import data

    truth = data.cube(issues, issues.y)
    raw = np.broadcast_to(archive.labels[0, BOUNDS[0] : BOUNDS[1], :, None], CUBE)
    c.require(
        truth.shape == CUBE
        and np.isfinite(truth).all()
        and len(issues.origin) == 429
        and np.array_equal(truth, raw)
        and np.array_equal(truth, previous_truth),
        "GODAS raw labels, issue mapping and audited truth differ",
    )
    return truth


def predict_cells(archive, issues, frozen, payloads, params, truth):
    """Predict the 34 years of each independently fitted cell with its own windows."""
    import numpy as np
    from ocean import data
    from ocean_cell import training

    arrays = {model: np.full((len(c.SEEDS),) + CUBE, np.nan, dtype=np.float32) for model in c.MODELS}
    # Build each observed window only once for its target coordinates, then use
    # the same verified values to drive the fifteen independent model fits.
    for lead in c.LEADS:
        l = lead - 2
        for season in c.SEASONS:
            s = season - 1
            cell = training.extract_cell(
                archive, BOUNDS, training.CellKey(c.MODELS[0], lead, season, c.SEEDS[0])
            )
            selected = np.flatnonzero(issues.valid[:, l] & (issues.season[:, l] == s))
            x, _, wet, y, valid = data.batch(archive, issues, selected)
            c.require(
                len(cell) == CUBE[0]
                and np.array_equal(cell.member, issues.member[selected])
                and np.array_equal(cell.row, issues.row[selected, l])
                and np.array_equal(cell.row, np.arange(*BOUNDS))
                and np.array_equal(cell.origin, issues.origin[selected])
                and np.array_equal(cell.x.numpy(), x)
                and np.array_equal(cell.wet.numpy(), wet)
                and valid[:, l].all()
                and np.array_equal(cell.y.numpy(), y[:, l])
                and np.array_equal(cell.y.numpy(), truth[:, s, l]),
                "Forecast cell windows or targets differ",
            )
            for model in c.MODELS:
                for index, seed in enumerate(c.SEEDS):
                    identity = c.key(model, lead, season, seed)
                    c.require(identity in frozen["refit"], "Prediction model not frozen")
                    network = checked_model(payloads.pop(identity), model, params[model])
                    prediction, _ = training.predict(network, cell, BATCH_SIZE)
                    c.require(
                        prediction.shape == (CUBE[0],) and np.isfinite(prediction).all(),
                        "Invalid independent cell predictions",
                    )
                    arrays[model][index, :, s, l] = prediction
    c.require(
        not payloads and all(np.isfinite(a).all() for a in arrays.values()),
        "Missing or unused independent cell models",
    )
    return arrays


def _publish_predictions(root, arrays, summary):
    """Recover a matching interrupted publication, never replace existing artifacts."""
    import numpy as np

    directory = root / "eval"
    c.require(not directory.is_symlink(), "Linked evaluation directory")
    directory.mkdir(exist_ok=True)
    c.require(
        not (directory / "summary.json").exists() and not (directory / "summary.json").is_symlink(),
        "Evaluation already complete",
    )
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    content = payload.getvalue()
    summary = {**summary, "predictions_sha256": hashlib.sha256(content).hexdigest()}
    c.keep_or_publish(directory / "predictions.npz", content)
    c.publish(directory / "summary.json", c.encode(summary))
    return summary


def predict_run(root, baseline, data_dir, ham, threads=1):
    import numpy as np
    import torch
    from ocean import data, evaluate as legacy, train

    root, baseline, data_dir, ham = map(Path, (root, baseline, data_dir, ham))
    c.require(type(threads) is int and threads == 1, "Historical prediction requires one thread")
    evaluation = root / "eval"
    c.require(
        not evaluation.is_symlink()
        and not (evaluation / "summary.json").exists()
        and not (evaluation / "summary.json").is_symlink(),
        "Evaluation already complete",
    )
    train.configure_cpu(threads)
    torch.use_deterministic_algorithms(True)
    frozen, freeze_sha = verify_freeze(root, baseline)
    doc, protocol_sha = c.read_protocol(root)
    selection, sel_sha = c.read_selection(root, protocol_sha)
    c.require(
        protocol_sha == frozen["protocol_sha256"] and sel_sha == frozen["selection_sha256"],
        "Frozen protocol or selection changed",
    )
    payloads = _read_frozen_refits(root, frozen, doc, selection)
    old = _baseline_predictions(baseline, frozen["baseline"])
    godas_sources = verify_godas_sources(data_dir)
    archive = data.load_archive(data_dir, "GODAS")
    issues = data.make_issues(archive, *BOUNDS, months=3)
    truth = check_truth(archive, issues, old["truth"])
    original_ham = legacy.load_ham_forecasts(ham)
    c.require(np.array_equal(original_ham, old["Ham"]), "Ham source and audited prediction differ")
    ham_check = legacy.verify_ham_scores(original_ham, truth, legacy.DEFAULT_HAM_REF)
    godas_sha = train.archive_digest(archive)["sha256"]
    ham_sha = train._hash_ndarray_zero_copy(original_ham)
    arrays = predict_cells(archive, issues, frozen, payloads, doc["params"], truth)
    arrays.update(Hu=old["Hu"], Ham=old["Ham"], truth=old["truth"])
    c.require(
        c.read_seal(root, "freeze")[1] == freeze_sha
        and c.read_protocol(root)[1] == protocol_sha
        and c.read_selection(root, protocol_sha)[1] == frozen["selection_sha256"]
        and code_digests(doc) == frozen["code_sha256"]
        and baseline_receipt(baseline) == frozen["baseline"],
        "Signed inputs changed during evaluation",
    )
    summary = {
        "version": 1,
        "primary": frozen["primary"],
        "freeze_sha256": freeze_sha,
        "protocol_sha256": protocol_sha,
        "selection_sha256": frozen["selection_sha256"],
        "baseline_audit_sha256": frozen["baseline"]["audit_sha256"],
        "baseline_predictions_sha256": frozen["baseline"]["artifact_digests"]["predictions_sha256"],
        "godas_source_hashes": godas_sources,
        "godas_data_sha256": godas_sha,
        "ham_check": ham_check,
        "ham_data_sha256": ham_sha,
        "code_sha256": frozen["code_sha256"],
        "shapes": {name: list(array.shape) for name, array in arrays.items()},
        "threads": threads,
        "batch_size": BATCH_SIZE,
        "counts": {
            "refit_models": frozen["counts"]["refit_models"],
            "unique_windows": len(issues.origin),
            "years": CUBE[0],
            "forecast_points": sum(arrays[m].size for m in c.MODELS),
        },
    }
    return _publish_predictions(root, arrays, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "predict"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--root", required=True, type=Path)
        sub.add_argument("--baseline", required=True, type=Path)
        if command == "predict":
            sub.add_argument("--data", required=True, type=Path)
            sub.add_argument("--ham", required=True, type=Path)
            sub.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        frozen, sha = freeze_run(args.root, args.baseline)
        print(f"Frozen {frozen['counts']['refit_models']} independent models: {sha}")
    else:
        summary = predict_run(args.root, args.baseline, args.data, args.ham, args.threads)
        print(f"Historical predictions archived: {summary['predictions_sha256']}")


if __name__ == "__main__":
    main()
