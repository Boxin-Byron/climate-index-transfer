"""Fixed four-epoch CMIP5 / SODA-development training for physical readout routing."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import errno
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import time
from uuid import uuid4

from ocean import train as ot
from ocean_memory import training as mt
from scripts import memory_members as mm

MODELS = ("E0", "E1", "E2")
EXTRA_PARAMS = {"E0": 72, "E1": 432, "E2": 720}
MODES = ("full", "head")
SEEDS = ot.VALID_SEEDS
EPOCH = 4
STEPS = ot.DEFAULT_FT_STEPS
CONFIG = ot.TrainConfig(pre_epochs=EPOCH, pre_checkpoints=(EPOCH,))
ARTIFACTS = ("pre04.pt", "full072.pt", "full240.pt", "head072.pt", "head240.pt", "dev.npz")
CUBE = (23, 12, 22)
ISSUE_COUNTS = {"cmip5_train": 35469, "soda_dev_train": 861, "soda_dev_val": 297}
REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ot._CORE_CODE_RELPATHS + (
    "ocean/select.py",
    "ocean_memory/__init__.py",
    "ocean_memory/models.py",
    "ocean_memory/controls.py",
    "ocean_memory/training.py",
    "ocean_memory/select.py",
    "scripts/memory_members.py",
    "ocean_routing/__init__.py",
    "ocean_routing/models.py",
    "ocean_routing/training.py",
    "ocean_routing/PLAN.md",
)


def _code_digests():
    return {name: mm._sha(REPO / name) for name in CODE_FILES}


def _check_code(identity):
    mm._matches(_code_digests(), identity["code_sha256"], "Training source changed")


def _atomic_temporary(path, targets):
    return (
        path.is_file()
        and not path.is_symlink()
        and any(path.name.startswith(f".{name}.tmp.") for name in targets)
    )


def _archive_interrupted(directory, partials):
    if partials:
        evidence = directory / f"interrupted-{uuid4().hex}"
        evidence.mkdir()
        for path in partials:
            path.rename(evidence / path.name)


def _reference_json(path):
    """Read and hash one JSON payload, rejecting duplicate and nonfinite entries."""
    mm._require(path.is_file() and not path.is_symlink(), f"Missing regular file: {path.name}")
    raw = path.read_bytes()

    def unique(pairs):
        result = {}
        for key, value in pairs:
            mm._require(key not in result, f"Duplicate JSON field {key}")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=ot._reject_json_constant)
    mm._require(isinstance(value, dict), f"Expected JSON object: {path.name}")
    json.dumps(value, allow_nan=False)
    return value, hashlib.sha256(raw).hexdigest()


def _reference(reference, seed, threads):
    # Import the existing, independently verified receipt validators lazily so
    # dependency-free test discovery remains possible.
    from ocean_memory import select as ms
    from ocean import select as legacy

    selection_path = reference / "selection.json"
    selection, selection_sha = _reference_json(selection_path)
    freeze, freeze_sha = _reference_json(reference / "freeze.json")
    mm._matches(selection["schema_version"], 1, "Reference selection schema")
    mm._matches(selection["seeds"], list(SEEDS), "Reference seed set")
    for key, expected in (
        ("schema_version", 1),
        ("selection_sha256", selection_sha),
        ("seeds", selection["seeds"]),
        ("runs", selection["runs"]),
        ("dev_summary_sha256", selection["dev_summary_sha256"]),
    ):
        mm._matches(freeze[key], expected, f"Reference freeze {key}")
    for label, mode in (("CR", "full"), ("CH", "head")):
        mm._matches(
            selection["runs"][label],
            {"model": "C", "mode": mode, "epoch": EPOCH, "step": 72},
            f"Reference {label} schedule",
        )
    data = legacy.validate_data_digest(
        selection["data_digest"],
        "R2 development",
        expected_archives=legacy.DEV_ARCHIVE_NAMES,
        expected_issue_keys=legacy.DEV_ISSUE_COUNT_KEYS,
    )
    mm._matches(data["issue_counts"], ISSUE_COUNTS, "Reference development issue counts")
    archive_shas = {key: value["sha256"] for key, value in data["archives"].items()}
    mm._matches(selection["data_sha256"], archive_shas, "Reference archive SHA-256")

    directory = mm._directory(reference, "dev", "C", str(seed))
    prefix = f"dev/C/{seed}"
    done, done_sha = _reference_json(directory / "done.json")
    dev_path = directory / "dev.npz"
    ms.check_file(dev_path)
    raw_dev = dev_path.read_bytes()
    signed = {
        "done.json": done_sha,
        "dev.npz": hashlib.sha256(raw_dev).hexdigest(),
        "pre04.pt": ms.signed_file(directory / "pre04.pt", selection["files"], f"{prefix}/pre04.pt"),
    }
    for name, sha in signed.items():
        mm._matches(sha, selection["files"][f"{prefix}/{name}"], f"Reference signed {name}")
    mm._matches(
        selection["dev_artifacts"]["C"][str(seed)],
        {
            "done_sha256": signed["done.json"],
            "dev_sha256": signed["dev.npz"],
            "pre_sha256": {"4": signed["pre04.pt"]},
        },
        "Reference seed artifact receipts",
    )
    for key, expected in (
        ("stage", "develop"),
        ("model", "C"),
        ("seed", seed),
        ("epochs", [EPOCH]),
        ("steps", list(STEPS)),
        ("modes", list(MODES)),
        ("threads", threads),
        ("data_digest", data),
        ("data_sha256", archive_shas),
        ("dev_sha256", signed["dev.npz"]),
        ("pre_sha256", {"4": signed["pre04.pt"]}),
    ):
        mm._matches(done[key], expected, f"Reference C/{seed} {key}")
    legacy.validate_config_dict(done["config"], "R2 C development", expected=CONFIG.to_dict())
    ms.check_telemetry(done)
    ms.check_code(done["code_sha256"], "C", REPO)
    mm._matches(
        done["code_digest"],
        legacy._compute_code_digest(done["code_sha256"]),
        "Reference C training source digest",
    )
    mm._matches(selection["params"]["C"], done["params"], "Reference C parameter count")

    np = ot._require_numpy()
    shape = (1, len(MODES), len(STEPS))
    shapes = {
        "pred": shape + CUBE,
        "truth": CUBE,
        "fit_rmse": shape,
        "val_rmse": shape,
    }
    with np.load(io.BytesIO(raw_dev), allow_pickle=False) as archive:
        mm._require(
            len(archive.files) == len(shapes) and set(archive.files) == set(shapes), "Unexpected C NPZ keys"
        )
        arrays = {name: ms.exact_array(archive, name, expected) for name, expected in shapes.items()}
    pred, truth = arrays["pred"], arrays["truth"]
    mm._require(
        np.array_equal(pred[0, 0, 0], pred[0, 1, 0])
        and arrays["fit_rmse"][0, 0, 0] == arrays["fit_rmse"][0, 1, 0],
        "Reference step-zero modes differ",
    )
    val = np.array([[ot.equal_weight_cell_rmse(p, truth) for p in mode] for mode in pred[0]])
    mm._require(
        (arrays["fit_rmse"] >= 0).all()
        and (arrays["val_rmse"] >= 0).all()
        and np.allclose(val, arrays["val_rmse"][0], rtol=0, atol=ms.RMSE_TOL),
        "Reference C development scores disagree with its predictions",
    )
    truth_sha = hashlib.sha256(np.ascontiguousarray(truth, dtype="<f4").tobytes()).hexdigest()
    mm._matches(truth_sha, selection["truth_sha256"], "Reference validation truth signature")
    mm._matches(ms.digest(selection_path), selection_sha, "Reference selection changed")
    mm._matches(ms.digest(reference / "freeze.json"), freeze_sha, "Reference freeze changed")
    return data, selection_sha, freeze_sha, truth, done["params"]


def _claim_run(root, identity):
    """Join the shared run only with identical fixed provenance."""
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 30
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(mm._lock(root, ".run.lock"))
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        path = root / "run.json"
        if path.exists() or path.is_symlink():
            mm._matches(mm._read_json(path), identity, "Run provenance")
        else:
            partials = [p for p in root.iterdir() if _atomic_temporary(p, ("run.json",))]
            mm._require(
                all(
                    p.name == ".run.lock"
                    or p in partials
                    or p.is_dir()
                    and not p.is_symlink()
                    and p.name.startswith("interrupted-")
                    for p in root.iterdir()
                ),
                "A new run directory must be empty",
            )
            _archive_interrupted(root, partials)
            ot._atomic_write_json(path, identity)


def _load_data(dm, data, expected_digest, reference_truth):
    np = ot._require_numpy()
    cfg = CONFIG
    cmip5, soda = dm.load_archive(data, "CMIP5"), dm.load_archive(data, "SODA")
    ci = dm.make_issues(cmip5, *cfg.cmip5_train_range, months=cfg.months)
    fi = dm.make_issues(soda, *cfg.soda_dev_train_range, months=cfg.months)
    vi = dm.make_issues(soda, *cfg.soda_dev_val_range, months=cfg.months)
    mm._matches(
        {key: len(issues.origin) for key, issues in zip(ISSUE_COUNTS, (ci, fi, vi))},
        ISSUE_COUNTS,
        "Current issue counts",
    )
    mm._require(
        np.array_equal(np.unique(ci.member), np.arange(21))
        and np.array_equal(np.unique(fi.member), [0])
        and np.array_equal(np.unique(vi.member), [0]),
        "Invalid development member scope",
    )
    current = ot.build_data_digest((cmip5, soda), ISSUE_COUNTS)
    mm._matches(current, expected_digest, "Current CMIP5/SODA fingerprints")
    fit_truth = np.ascontiguousarray(dm.cube(fi, fi.y), dtype=np.float32)
    val_truth = np.ascontiguousarray(dm.cube(vi, vi.y), dtype=np.float32)
    mm._require(
        fit_truth.shape == (70, 12, 22)
        and val_truth.shape == CUBE
        and np.isfinite(fit_truth).all()
        and np.isfinite(val_truth).all(),
        "Invalid development truth cubes",
    )
    mm._require(np.array_equal(val_truth, reference_truth), "SODA validation truth differs from C")
    return cmip5, ci, soda, fi, vi, fit_truth, val_truth


def _build_initial(adapter, name, seed, c_params):
    """Verify the common C initialization and the complete post-build RNG state."""
    th = ot._require_torch()
    th.manual_seed(seed)
    control = adapter.build("C", months=CONFIG.months).cpu()
    control_rng = th.get_rng_state()
    mm._matches(ot.count_parameters(control)[0], c_params, "Initialized C parameter count")
    th.manual_seed(seed)
    net = adapter.build(name, months=CONFIG.months).cpu()
    mm._require(th.equal(th.get_rng_state(), control_rng), "Routing changed initial RNG stream")
    common, actual = control.state_dict(), net.state_dict()
    for key, value in common.items():
        mm._require(
            key in actual
            and value.shape == actual[key].shape
            and value.dtype == actual[key].dtype
            and th.equal(value, actual[key]),
            f"Routing changed initial C tensor {key}",
        )
    mm._require(
        set(dict(net.named_parameters())) - set(dict(control.named_parameters())) == {"cross_attn.W"},
        "Unexpected additional routing parameters",
    )
    mm._matches(net.cross_attn.W.numel(), EXTRA_PARAMS[name], "Routing bias parameter count")
    mm._matches(ot.count_parameters(net)[0], c_params + EXTRA_PARAMS[name], "Routing total parameter count")
    mm._require(not bool(th.count_nonzero(net.cross_attn.W).item()), "Nonzero initial routing weights")
    mt._assert_default_fully_trainable(net, name)
    return net


def _save_state(path, net):
    state = mt._assert_state_dict_valid(ot._cpu_state_dict(net), path.name)
    ot._atomic_save_torch(path, state)


def _load_resume(directory, identity, net, optimizer):
    th = ot._require_torch()
    complete = [i for i in range(1, EPOCH + 1) if mm._resume_paths(directory, i)[1].exists()]
    mm._require(
        complete == list(range(1, max(complete, default=0) + 1)) and bool(complete),
        "Missing or non-contiguous completed pretraining epochs",
    )
    for epoch in complete:
        state_path, meta_path = mm._resume_paths(directory, epoch)
        meta = mm._read_json(meta_path)
        mm._matches(meta["identity"], identity, "Resume provenance")
        mm._matches(meta["epoch"], epoch, "Resume epoch")
        mm._sha(state_path, meta["sha256"])
        mm._require(
            type(meta["cmip5_sec"]) in (float, int)
            and math.isfinite(meta["cmip5_sec"])
            and meta["cmip5_sec"] >= 0,
            "Invalid resume timing",
        )
    state = th.load(state_path, map_location="cpu", weights_only=True)
    mm._require(set(state) == {"model", "optimizer"}, "Invalid resume state")
    mt._assert_state_dict_valid(state["model"], "resume model")
    mt._assert_tree_finite(state["optimizer"], "resume optimizer")
    net.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])

    # Any results outside the last signed epoch are retained as interrupted
    # evidence. Nothing in the completed epoch chain is replaced.
    candidates = [directory / name for name in ARTIFACTS]
    candidates += [mm._resume_paths(directory, i)[0] for i in range(epoch + 1, EPOCH + 1)]
    partials = [p for p in candidates if p.exists()]
    partials += [p for p in directory.iterdir() if _atomic_temporary(p, _member_targets())]
    _archive_interrupted(directory, partials)
    return epoch, float(meta["cmip5_sec"])


def _log(identity, phase, updates, total, start, elapsed, **metrics):
    extras = " ".join(f"{key}={value}" for key, value in metrics.items())
    ot._log_progress(
        f"model={identity['model']} seed={identity['seed']} phase={phase} "
        f"updates={updates}/{total} wall_s={time.perf_counter() - start:.2f} "
        f"eta_s={ot._format_eta(elapsed, updates, total):.2f} {extras}"
    )


def _pretrain(directory, identity, net, dm, cmip5, ci, resume, start, stop_after_epoch):
    np, th = ot._require_numpy(), ot._require_torch()
    cfg, seed = CONFIG, identity["seed"]
    optimizer = th.optim.AdamW(net.parameters(), lr=cfg.pre_lr, weight_decay=cfg.weight_decay)
    completed, prior = _load_resume(directory, identity, net, optimizer) if resume else (0, 0.0)
    began = time.perf_counter()
    per_epoch = (len(ci.origin) + cfg.batch_size - 1) // cfg.batch_size
    remaining = (EPOCH - completed) * per_epoch
    updates = completed * per_epoch
    for epoch in range(completed + 1, EPOCH + 1):
        net.train()
        rng = np.random.default_rng(ot.derive_seed(seed, "cmip5_shuffle", epoch))
        th.manual_seed(ot.derive_torch_seed(seed, "cmip5_torch", epoch))
        loss_sum = 0.0
        for batch, idx in enumerate(ot.iter_epoch_batches(len(ci.origin), cfg.batch_size, rng), 1):
            loss_sum += ot._train_step(
                net, optimizer, *ot._batch_to_cpu_tensors(dm, cmip5, ci, idx), cfg.grad_clip
            )
            updates += 1
            if updates % cfg.log_interval == 0 or batch == per_epoch:
                elapsed = time.perf_counter() - began
                eta = ot._format_eta(elapsed, updates - completed * per_epoch, remaining)
                ot._log_progress(
                    f"model={identity['model']} seed={seed} phase=cmip5 epoch={epoch} "
                    f"updates={updates}/{EPOCH * per_epoch} loss={loss_sum / batch:.6f} "
                    f"wall_s={time.perf_counter() - start:.2f} eta_s={eta:.2f}"
                )
        _check_code(identity)
        state = mt._assert_state_dict_valid(ot._cpu_state_dict(net), "pretraining model")
        opt = ot._cpu_optimizer_state_dict(optimizer)
        mt._assert_tree_finite(opt, "pretraining optimizer")
        checkpoint, receipt = mm._resume_paths(directory, epoch)
        ot._atomic_save_torch(checkpoint, {"model": state, "optimizer": opt})
        ot._atomic_write_json(
            receipt,
            {
                "identity": identity,
                "epoch": epoch,
                "sha256": mm._sha(checkpoint),
                "cmip5_sec": prior + time.perf_counter() - began,
            },
        )
        if stop_after_epoch == epoch:
            raise ot.ResumeStop(f"Stopped after complete CMIP5 epoch {epoch}")
    _save_state(directory / "pre04.pt", net)
    return prior + time.perf_counter() - began


def _neutral_eval(net, dm, soda, val_issues, flags):
    """Run the 72-step intervention under the native evaluator's RNG/mode guard."""
    th = ot._require_torch()

    class Neutral:
        @property
        def training(self):
            return net.training

        def eval(self):
            net.eval()

        def train(self, mode=True):
            net.train(mode)

        def __call__(self, x, month, wet):
            return net(x, month, wet, neutral=True)

    before = {key: value.detach().clone() for key, value in net.state_dict().items()}
    buffers = mt._snapshot_buffers(net)
    rng = th.get_rng_state()
    cube = ot.evaluate_cube(Neutral(), dm, soda, val_issues, CONFIG.batch_size)
    actual = net.state_dict()
    mm._require(
        set(actual) == set(before) and all(th.equal(actual[k], v) for k, v in before.items()),
        "Neutral evaluation changed model state",
    )
    mt._assert_buffers_unchanged(net, buffers, "neutral evaluation")
    mm._require(
        th.equal(rng, th.get_rng_state()) and mt._snapshot_training_flags(net) == flags,
        "Neutral evaluation changed training RNG or mode",
    )
    return cube


def _transfer(directory, identity, adapter, dm, soda, fi, vi, fit_truth, val_truth, params, start):
    np, th = ot._require_numpy(), ot._require_torch()
    cfg, seed, name = CONFIG, identity["seed"], identity["model"]
    pred = np.empty((len(MODES), len(STEPS)) + CUBE, dtype=np.float32)
    neutral = np.empty((len(MODES),) + CUBE, dtype=np.float32)
    fit_rmse = np.empty((len(MODES), len(STEPS)), dtype=np.float64)
    val_rmse = np.empty_like(fit_rmse)
    mode_trainable = {}
    for mi, mode in enumerate(MODES):
        th.manual_seed(seed)
        net = adapter.build(name, months=cfg.months).cpu()
        mt._load_verified_state_dict(directory / "pre04.pt", "common pre04", model=net)
        total, trainable, flags, frozen, buffers = mt._configure_transfer(
            net, name, mode, adapter.set_transfer
        )
        mm._matches(total, params, "Transfer parameter count")
        if mode == "head":
            allowed = ("lead_embed", "target_month_embed", "cross_attn", "out_norm", "head")
            for key, param in net.named_parameters():
                mm._require(
                    param.requires_grad == (key.split(".")[0] in allowed),
                    f"Invalid head trainability for {key}",
                )
        mode_trainable[mode] = trainable
        optimizer = th.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=cfg.ft_lr, weight_decay=cfg.weight_decay
        )

        def record(step):
            index = STEPS.index(step)
            pred[mi, index], fit_rmse[mi, index], val_rmse[mi, index] = mt._evaluate_fit_and_val(
                net,
                dm,
                soda,
                fi,
                vi,
                fit_truth,
                val_truth,
                cfg.batch_size,
                flags,
            )
            if step == 72:
                neutral[mi] = _neutral_eval(net, dm, soda, vi, flags)
            if step in (72, 240):
                _save_state(directory / f"{mode}{step:03d}.pt", net)

        began = time.perf_counter()
        record(0)
        _log(identity, f"soda-{mode}", 0, STEPS[-1], start, 0)
        th.manual_seed(ot.derive_torch_seed(seed, "soda_torch"))
        updates = soda_epoch = 0
        loss_sum = 0.0
        while updates < STEPS[-1]:
            soda_epoch += 1
            rng = np.random.default_rng(ot.derive_seed(seed, "soda_shuffle", soda_epoch))
            for idx in ot.iter_epoch_batches(len(fi.origin), cfg.batch_size, rng):
                loss_sum += mt._checked_train_step(
                    net,
                    optimizer,
                    *ot._batch_to_cpu_tensors(dm, soda, fi, idx),
                    cfg.grad_clip,
                    frozen_snapshot=frozen,
                    buffer_snapshot=buffers,
                    expected_training_flags=flags,
                )
                updates += 1
                if updates in STEPS:
                    record(updates)
                if updates in STEPS or updates % cfg.log_interval == 0:
                    _log(
                        identity,
                        f"soda-{mode}",
                        updates,
                        STEPS[-1],
                        start,
                        time.perf_counter() - began,
                        loss=f"{loss_sum / updates:.6f}",
                    )
                if updates == STEPS[-1]:
                    break
    mm._require(
        np.array_equal(pred[0, 0], pred[1, 0])
        and fit_rmse[0, 0] == fit_rmse[1, 0]
        and val_rmse[0, 0] == val_rmse[1, 0],
        "Routing modes do not start from the same checkpoint",
    )
    return {
        "pred": pred,
        "neutral": neutral,
        "truth": val_truth,
        "fit_rmse": fit_rmse,
        "val_rmse": val_rmse,
    }, mode_trainable


def _member_targets():
    allowed = set(ARTIFACTS) | {"failed.json", "done.json"}
    for epoch in range(1, EPOCH + 1):
        allowed.update(p.name for p in mm._resume_paths(Path("."), epoch))
    return allowed


def _check_directory(directory):
    """Refuse links, unknown partial state, and previously completed attempts."""
    allowed = _member_targets() - {"done.json"} | {".lock"}
    for path in directory.iterdir():
        mm._require(not path.is_symlink(), "Linked output entry")
        mm._require(
            (path.is_file() and path.name in allowed)
            or _atomic_temporary(path, _member_targets())
            or (path.is_dir() and path.name.startswith("interrupted-")),
            f"Unexpected or completed output entry: {path.name}",
        )


def run(
    root,
    reference,
    data,
    model,
    seed,
    threads=4,
    resume=False,
    *,
    data_module=None,
    adapter=None,
    stop_after_epoch=None,
):
    """Run one fixed development member. Test hooks only affect injected synthetic runs."""
    mm._require(model in MODELS and type(seed) is int and seed in SEEDS, "Invalid model or seed")
    mm._require(
        stop_after_epoch is None or type(stop_after_epoch) is int and 1 <= stop_after_epoch <= EPOCH,
        "Invalid test stopping epoch",
    )
    mm._require(not Path(root).is_symlink(), "Linked run root")
    root, reference = mm._roots(root, reference)
    _, data = mm._roots(root, data)
    mm._require(root != REPO and root not in REPO.parents, "Run may not contain the source tree")
    np, th = ot._require_numpy(), ot._require_torch()
    ot.configure_cpu(threads)
    mm._matches(th.get_num_threads(), threads, "Actual CPU thread count")
    code = _code_digests()
    if adapter is None:
        from ocean_routing import models as adapter
    dm = ot._load_data_module(data_module)
    digest, selection_sha, freeze_sha, reference_truth, c_params = _reference(reference, seed, threads)
    shared = {
        "config": CONFIG.to_dict(),
        "epoch": EPOCH,
        "modes": list(MODES),
        "steps": list(STEPS),
        "data_digest": digest,
        "reference_selection_sha256": selection_sha,
        "reference_freeze_sha256": freeze_sha,
        "code_sha256": code,
        "threads": threads,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(th.__version__),
            "machine": platform.machine(),
        },
    }
    _claim_run(root, shared)
    identity = dict(shared, model=model, seed=seed)
    directory = mm._directory(root, "dev", model, str(seed))
    if resume:
        mm._require(directory.is_dir(), "Missing run member to resume")
    else:
        directory.mkdir(parents=True, exist_ok=False)
    with mm._lock(directory, ".lock"):
        _check_directory(directory)
        start = time.perf_counter()
        try:
            _check_code(identity)
            cmip5, ci, soda, fi, vi, fit_truth, val_truth = _load_data(dm, data, digest, reference_truth)
            net = _build_initial(adapter, model, seed, c_params)
            params = ot.count_parameters(net)[0]
            pre_sec = _pretrain(directory, identity, net, dm, cmip5, ci, resume, start, stop_after_epoch)
            del cmip5, ci, net
            arrays, mode_trainable = _transfer(
                directory,
                identity,
                adapter,
                dm,
                soda,
                fi,
                vi,
                fit_truth,
                val_truth,
                params,
                start,
            )
            mm._require(
                all(np.isfinite(value).all() for value in arrays.values()), "Nonfinite development array"
            )
            ot._atomic_save_npz(directory / "dev.npz", arrays)
            _check_code(identity)
            mm._matches(mm._sha(reference / "selection.json"), selection_sha, "Reference selection changed")
            mm._matches(mm._sha(reference / "freeze.json"), freeze_sha, "Reference freeze changed")
            done = dict(
                identity,
                params=params,
                mode_trainable=mode_trainable,
                artifacts={name: mm._sha(directory / name) for name in ARTIFACTS},
                cmip5_sec=pre_sec,
                elapsed_sec=time.perf_counter() - start,
                resumed=resume,
            )
            ot._atomic_write_json(directory / "done.json", done)
            return done
        except BaseException as exc:
            ot._record_failure(
                directory,
                "routing",
                model,
                seed,
                exc,
                time.perf_counter() - start,
                resumed=resume,
                sensitive_paths=(root, reference, data),
            )
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "data"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    run(args.root, args.reference, args.data, args.model, args.seed, args.threads, args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
