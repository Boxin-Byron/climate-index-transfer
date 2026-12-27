"""Independently verify SODA development records and lock the deployment schedules."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from ocean import select as legacy
from ocean import train


REPO = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45, 46)
STEPS = (0, 24, 72, 144, 240)
D_MODELS = ("D0", "D1", "D2", "D3")
MODELS = D_MODELS + ("B0", "BU", "C2", "B", "C")
EVAL_LABELS = D_MODELS + ("Dalt", "B0", "BU", "C2", "BR", "CR", "BH", "CH")
CUBE = (23, 12, 22)
BANDS = {"all": slice(None), "8_19": slice(6, 18), "13_23": slice(11, 22)}
REPLAY_TOL = 1e-4
RMSE_TOL = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"Duplicate JSON key: {path.name}/{key}")
            obj[key] = value
        return obj

    def invalid(token):
        raise ValueError(f"Non-finite JSON number: {token}")

    def finite(value):
        if isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)
        elif isinstance(value, float):
            require(math.isfinite(value), "Non-finite JSON number")

    check_file(path)
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                     parse_constant=invalid)
    require(isinstance(obj, dict), f"Expected JSON object: {path.name}")
    finite(obj)
    return obj


def check_file(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0,
            f"Missing, linked or empty file: {path.name}")


def digest(path, expected=None):
    check_file(path)
    actual = train.sha256_file(path)
    if expected is not None:
        require(actual == expected, f"SHA-256 mismatch: {path.name}")
    return actual


def signed_file(path, mapping, key):
    expected = mapping.get(key)
    require(isinstance(expected, str) and bool(re.fullmatch(r"[0-9a-f]{64}", expected)),
            f"Invalid or missing SHA-256: {key}")
    return digest(path, expected)


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def publish(path, payload):
    """Atomically publish a complete new file without replacing an existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "nt":
            os.rename(temporary, path)  # Windows rename is exclusive.
        else:
            os.link(temporary, path)    # POSIX rename would replace a result.
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def exact_dirs(root, names):
    require(root.is_dir() and not root.is_symlink(), f"Expected directory: {root.name}")
    entries = list(root.iterdir())
    require({p.name for p in entries} == set(names) and
            all(p.is_dir() and not p.is_symlink() for p in entries),
            f"Unexpected directories: {root.name}")


def exact_array(archive, key, shape):
    array = archive[key]
    require(array.shape == shape and np.issubdtype(array.dtype, np.floating)
            and np.isfinite(array).all(), f"Invalid numeric array: {key}")
    return array.astype(np.float64, copy=False)


def load_arrays(path, shapes):
    check_file(path)
    with np.load(path, allow_pickle=False) as data:
        require(len(data.files) == len(shapes) and set(data.files) == set(shapes),
                f"Unexpected NPZ keys: {path.name}")
        return {key: exact_array(data, key, shape) for key, shape in shapes.items()}


def schedule(model):
    if model in D_MODELS:
        return (2, 4, 8, 12), ("full", "head")
    return (4,), ("full", "head") if model in ("B", "C") else ("full",)


def check_int(value, minimum=1):
    return type(value) is int and value >= minimum


def check_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def check_code(mapping, model, repo=REPO):
    family = "models" if model in D_MODELS else "controls"
    required = set(legacy.CORE_CODE_RELPATHS) | {
        "ocean_memory/__init__.py", "ocean_memory/training.py",
        f"ocean_memory/{family}.py",
    }
    require(isinstance(mapping, dict) and required <= set(mapping),
            f"Incomplete training code map: {model}")
    for key in mapping:
        require(isinstance(key, str) and
                re.fullmatch(r"(?:ocean|ocean_memory)/[A-Za-z0-9_]+\.py", key),
                "Unexpected training source path")
        signed_file(repo / key, mapping, key)


def check_telemetry(done):
    require(check_int(done.get("params")) and check_int(done.get("threads")) and
            check_number(done.get("elapsed_sec")) and done["elapsed_sec"] >= 0,
            "Invalid job telemetry")


def rmse_cells(pred, truth):
    return np.sqrt(np.mean((pred - truth) ** 2, axis=-3, dtype=np.float64))


def mean_band(cells, lead_slice):
    return np.mean(cells[..., lead_slice], axis=(-2, -1))


def previous_context(previous, repo):
    """Verify the old signed development selection, without reading its hindcast."""
    audit_path = previous / "metadata" / "audit.json"
    audit = strict_json(audit_path)
    require(all(audit.get("reviews", {}).get(key) is True for key in
                ("selection_passed", "final_passed", "scores_pass", "physics_pass")),
            "Previous audit not passed")
    require(audit.get("seeds") == list(SEEDS), "Previous audit has unexpected seeds")
    signed = audit["artifact_digests"]
    selection_path = previous / "selection.json"
    selection_sha = signed_file(selection_path, signed, "selection_sha256")
    old = strict_json(selection_path)
    require(old.get("seeds") == list(SEEDS), "Previous selection has unexpected seeds")
    for model in ("B", "C"):
        entry = old["chosen"][model]
        require(entry["epoch"] == 4 and entry["step"] == 72,
                f"Previous {model} deployment is not 4/72")
    old_digests = old["digests"]
    data = legacy.validate_data_digest(
        old_digests["data"], "previous selection",
        expected_archives=legacy.DEV_ARCHIVE_NAMES,
        expected_issue_keys=legacy.DEV_ISSUE_COUNT_KEYS,
    )
    require(data["sha256"] == signed["data_digest_sha256"],
            "Previous signed input fingerprints disagree")
    code, combined = train.code_source_digests(repo)
    require(old_digests["code_digest"] == combined
            and audit["code_fingerprints"]["core_code_digest"] == combined
            and set(code) == set(legacy.CORE_CODE_RELPATHS)
            and all(old_digests["code"].get(key) == sha for key, sha in code.items()),
            "Previous training code differs from current legacy code")
    return {
        "audit_sha256": digest(audit_path), "selection_sha256": selection_sha,
        "data": data, "code": code, "code_digest": combined,
        "files": old_digests["dev"],
    }


def verify_previous_seed(previous, context, model, seed, predictions, truth, new_pre):
    prefix = f"dev/{model}/{seed}"
    directory = previous / prefix
    files = context["files"]
    signed = {name: signed_file(directory / name, files, f"{prefix}/{name}")
              for name in ("done.json", "dev.npz", "pre04.pt")}
    done = strict_json(directory / "done.json")
    require(done.get("model") == model and done.get("seed") == seed
            and done.get("stage") == "develop", "Previous development identity mismatch")
    legacy.validate_config_dict(done["config"], "previous development")
    require(done["data_digest"] == context["data"] and done["code_sha256"] == context["code"]
            and done["code_digest"] == context["code_digest"],
            "Previous development source fingerprints disagree")
    require(done["pre_sha256"]["4"] == signed["pre04.pt"] == new_pre
            and done["sha256"] == signed["dev.npz"],
            "Previous B/C checkpoint or archive differs")
    old = load_arrays(directory / "dev.npz", {"pred": legacy.PRED_SHAPE, "truth": CUBE})
    require(np.array_equal(old["truth"], truth), "Previous development truth differs")
    legacy._validate_dev_rmse_map(done["dev_rmse"], old["pred"], truth, "previous development")
    errors = np.max(np.abs(old["pred"][0] - predictions[0, 0]), axis=(-3, -2, -1))
    require(np.all(errors <= REPLAY_TOL), f"Development replay failed: {model}/{seed}")
    return signed, errors


def read_development(root, previous, repo=REPO):
    """Recompute archive scores for all 45 development jobs."""
    exact_dirs(root / "dev", MODELS)
    previous_ctx = previous_context(previous, repo)
    reference_data = previous_ctx["data"]["archives"]
    truth = None
    artifacts, old_artifacts, model_data, parameters, replay = {}, {}, {}, {}, {}
    for model in MODELS:
        epochs, modes = schedule(model)
        exact_dirs(root / "dev" / model, map(str, SEEDS))
        artifacts[model] = {}
        if model in ("B", "C"):
            old_artifacts[model] = {}
            replay[model] = []
        preds, fits = [], []
        for seed in SEEDS:
            directory = root / "dev" / model / str(seed)
            done_path = directory / "done.json"
            done = strict_json(done_path)
            require(done.get("stage") == "develop" and done.get("model") == model and type(done.get("seed")) is int
                    and done["seed"] == seed
                    and done.get("epochs") == list(epochs) and done.get("modes") == list(modes)
                    and done.get("steps") == list(STEPS),
                    f"Development schedule mismatch: {model}/{seed}")
            for key in ("epochs", "steps"):
                require(all(type(x) is int for x in done[key]), f"Invalid {key} type")
            check_telemetry(done)
            config = dict(legacy.EXPECTED_TRAIN_CONFIG)
            config.update(pre_epochs=max(epochs), pre_checkpoints=list(epochs))
            legacy.validate_config_dict(done["config"], "development", expected=config)
            if model in parameters:
                require(parameters[model] == done["params"], f"Parameter count changed: {model}")
            parameters[model] = done["params"]
            check_code(done["code_sha256"], model, repo)
            code_combined = legacy._compute_code_digest(done["code_sha256"])
            require(done["code_digest"] == code_combined, "Training code fingerprint differs")
            data = legacy.validate_data_digest(done["data_digest"], "development",
                                              expected_archives=legacy.DEV_ARCHIVE_NAMES,
                                              expected_issue_keys=legacy.DEV_ISSUE_COUNT_KEYS)
            require(data == previous_ctx["data"] and done["data_sha256"] ==
                    {name: info["sha256"] for name, info in reference_data.items()},
                    f"Input fingerprints disagree: {model}/{seed}")
            pre = done["pre_sha256"]
            require(isinstance(pre, dict) and set(pre) == set(map(str, epochs)),
                    f"Checkpoint set mismatch: {model}/{seed}")
            for epoch in epochs:
                signed_file(directory / f"pre{epoch:02d}.pt", pre, str(epoch))
            archive_path = directory / "dev.npz"
            archive_sha = signed_file(archive_path, done, "dev_sha256")
            trajectory = (len(epochs), len(modes), len(STEPS))
            arrays = load_arrays(archive_path, {"pred": trajectory + CUBE, "truth": CUBE,
                                               "fit_rmse": trajectory, "val_rmse": trajectory})
            if truth is None:
                truth = arrays["truth"]
            require(np.array_equal(arrays["truth"], truth), f"Development truths disagree: {model}/{seed}")
            pred, fit = arrays["pred"], arrays["fit_rmse"]
            val = mean_band(rmse_cells(pred, truth), BANDS["all"])
            require(np.all(fit >= 0) and np.all(arrays["val_rmse"] >= 0)
                    and np.allclose(val, arrays["val_rmse"], rtol=0, atol=RMSE_TOL),
                    f"Development scores disagree: {model}/{seed}")
            require(len(modes) == 1 or (np.array_equal(pred[:, 0, 0], pred[:, 1, 0])
                                        and np.array_equal(fit[:, 0, 0], fit[:, 1, 0])),
                    f"Step-zero transfer paths disagree: {model}/{seed}")
            if model in old_artifacts:
                signed, errors = verify_previous_seed(previous, previous_ctx, model, seed,
                                                       pred, truth, pre["4"])
                require(done.get("previous_done_sha256") == signed["done.json"],
                        "Previous manifest digest differs from development receipt")
                old_artifacts[model][str(seed)] = signed
                replay[model].append(errors)
            artifacts[model][str(seed)] = {"done_sha256": digest(done_path),
                                           "dev_sha256": archive_sha, "pre_sha256": pre}
            preds.append(pred)
            fits.append(fit)
        model_data[model] = (np.stack(preds), np.stack(fits))
    truth_sha = hashlib.sha256(np.ascontiguousarray(truth, dtype="<f4").tobytes()).hexdigest()
    previous_selection = strict_json(previous / "selection.json")
    require(previous_selection["truth_sha256"] == truth_sha,
            "Previous signed development truth digest differs")
    rows = summarize(model_data, truth, replay)
    files = {}
    for model, seeds in artifacts.items():
        for seed, receipt in seeds.items():
            prefix = f"dev/{model}/{seed}"
            files[f"{prefix}/done.json"] = receipt["done_sha256"]
            files[f"{prefix}/dev.npz"] = receipt["dev_sha256"]
            for epoch, sha in receipt["pre_sha256"].items():
                files[f"{prefix}/pre{int(epoch):02d}.pt"] = sha
    return rows, {
        "data_sha256": {name: info["sha256"] for name, info in reference_data.items()},
        "data_digest": previous_ctx["data"], "dev_artifacts": artifacts, "params": parameters,
        "files": files,
        "previous_dev_artifacts": old_artifacts,
        "previous_audit_sha256": previous_ctx["audit_sha256"],
        "previous_selection_sha256": previous_ctx["selection_sha256"],
        "truth_sha256": truth_sha,
    }


def summarize(model_data, truth, replay):
    rows = []
    for model in MODELS:
        pred, fit = model_data[model]
        epochs, modes = schedule(model)
        seed_cells = rmse_cells(pred, truth)
        ensemble = pred.mean(axis=0, dtype=np.float64)
        ensemble_cells = rmse_cells(ensemble, truth)
        val = mean_band(seed_cells, BANDS["all"])
        for ei, epoch in enumerate(epochs):
            for mi, mode in enumerate(modes):
                for si, step in enumerate(STEPS):
                    f, v = fit[:, ei, mi, si], val[:, ei, mi, si]
                    before = max(0, si - 1)
                    fprev, vprev = fit[:, ei, mi, before], val[:, ei, mi, before]
                    fzero, vzero = fit[:, ei, mi, 0], val[:, ei, mi, 0]
                    row = {
                        "model": model, "epoch": epoch, "mode": mode, "step": step,
                        "mean_fit_rmse": float(f.mean()), "mean_fit_change_prev": float((f - fprev).mean()),
                        "mean_val_change_prev": float((v - vprev).mean()),
                        "fit_down_val_up_prev": int(np.count_nonzero((f < fprev) & (v > vprev))),
                        "fit_down_val_up_from_zero": int(np.count_nonzero((f < fzero) & (v > vzero))),
                        "n_seeds": len(SEEDS),
                        "replay_max_abs": float(np.max(np.asarray(replay[model])[:, si]))
                        if model in replay and mode == "full" else "",
                    }
                    ensemble_r = legacy.pearson_r_cells(ensemble[ei, mi, si], truth,
                                                        allow_undefined=True)
                    for band, split in BANDS.items():
                        row[f"mean_seed_val_rmse_{band}"] = float(
                            mean_band(seed_cells[:, ei, mi, si], split).mean())
                        row[f"ensemble_val_rmse_{band}"] = float(
                            mean_band(ensemble_cells[ei, mi, si], split))
                        correlations = ensemble_r[:, split]
                        row[f"ensemble_val_r_{band}"] = (float(correlations.mean())
                                                         if np.isfinite(correlations).all() else "")
                    rows.append(row)
    return rows


def choose(rows):
    """Official selection uses mean single-initialization RMSE, with exact tie rules."""
    primary = min((row for row in rows if row["model"] in D_MODELS),
                  key=lambda row: (row["mean_seed_val_rmse_all"], row["epoch"], row["step"],
                                   row["mode"] != "head", int(row["model"][1:])))
    mode, epoch, step = primary["mode"], primary["epoch"], primary["step"]
    runs = {model: {"model": model, "epoch": epoch, "mode": mode, "step": step}
            for model in D_MODELS}
    runs["Dalt"] = {**runs[primary["model"]], "mode": "head" if mode == "full" else "full"}
    for label in ("B0", "BU", "C2", "BR", "CR", "BH", "CH"):
        model = label if label in ("B0", "BU", "C2") else label[0]
        runs[label] = {"model": model, "epoch": 4,
                       "mode": "head" if label in ("BH", "CH") else "full", "step": 72}
    return primary, runs


def compute_selection(root, previous, repo=REPO):
    require(root.resolve() != previous.resolve(), "New and previous run directories must differ")
    rows, metadata = read_development(root, previous, repo)
    selected, runs = choose(rows)
    for row in rows:
        row["primary"] = row is selected
        row["deployments"] = "|".join(label for label, entry in runs.items()
                                      if all(row[k] == entry[k] for k in entry))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    summary = stream.getvalue().encode("utf-8")
    selection = {"schema_version": 1, "primary": selected["model"], "seeds": list(SEEDS),
                 "runs": runs, "dev_summary_sha256": hashlib.sha256(summary).hexdigest(),
                 **metadata}
    return selection, summary


def verify_selection(root, previous, repo=REPO):
    """Return selection only after exact independent recomputation of its documents."""
    selection, summary = compute_selection(root, previous, repo)
    actual = strict_json(root / "selection.json")
    require(json_bytes(actual) == json_bytes(selection), "Selection does not match development evidence")
    require((root / "dev_summary.csv").read_bytes() == summary,
            "Development summary does not match development evidence")
    return actual


def select_run(root, previous, repo=REPO):
    for name in ("selection.json", "dev_summary.csv", "refit", "eval", "freeze.json"):
        path = root / name
        require(not (path.exists() or path.is_symlink()), f"Selection is already locked or started: {name}")
    selection, summary = compute_selection(root, previous, repo)
    publish(root / "dev_summary.csv", summary)
    publish(root / "selection.json", json_bytes(selection))
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args(argv)
    selection = select_run(args.root, args.previous)
    print(f"Locked primary: {selection['primary']}")


if __name__ == "__main__":
    main()
