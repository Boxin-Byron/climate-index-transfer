"""Train and freeze the fixed B/C ensemble-size diagnostic.

Only the original selected epoch and refit budget are used. Historical forecasts
are deliberately outside this module's file and data inputs.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, Optional, Sequence
from uuid import uuid4

from ocean import train as ot

MODELS = ("B", "C")
ORIGINAL_SEEDS = tuple(range(42, 47))
SEEDS = tuple(range(42, 82))
FIT_SEEDS = (42,) + tuple(range(47, 82))
EPOCH = 4
STEP = 72
CONFIG = ot.TrainConfig(pre_epochs=EPOCH, pre_checkpoints=(EPOCH,), ft_steps=(STEP,))
VERSION = 1
_UNSPECIFIED = object()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), f"Missing regular file: {path}")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"Duplicate JSON field {key} in {path}")
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"),
                       parse_constant=ot._reject_json_constant, object_pairs_hook=unique_pairs)
    _require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _sha(path: Path, expected: Any = _UNSPECIFIED) -> str:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0,
             f"Missing or empty regular file: {path}")
    actual = ot.sha256_file(path)
    if expected is not _UNSPECIFIED:
        _require(ot._is_sha256_hex(expected) and actual == expected, f"SHA-256 mismatch: {path}")
    return actual


def _matches(value: Any, expected: Any, label: str) -> None:
    # Compare JSON encodings to avoid accepting booleans in place of integers.
    _require(json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True),
             f"{label} mismatch")


def _source_digests():
    legacy, combined = ot.code_source_digests()
    _require(set(legacy) == set(ot._CORE_CODE_RELPATHS), "Missing original trainer source files")
    repo = Path(__file__).resolve().parents[1]
    code = dict(legacy)
    for name in ("scripts/memory_members.py", "ocean/select.py"):
        code[name] = _sha(repo / name)
    return legacy, combined, code


def _roots(root: Path, previous: Path):
    root, previous = Path(root).resolve(), Path(previous).resolve()
    _require(root != previous and previous not in root.parents and root not in previous.parents,
             "RUN and OLD must be distinct, non-nested directories")
    return root, previous


def _directory(base: Path, *parts: str) -> Path:
    result = base
    for part in parts:
        result = result / part
        _require(not result.is_symlink(), f"Directory may not be a symlink: {result}")
    return result


@contextmanager
def _lock(directory: Path, name: str):
    """A process-owned lock; the OS releases it even if the job is killed."""
    lock_path = directory / name
    _require(not lock_path.is_symlink(), f"Invalid lock: {lock_path}")
    with lock_path.open("a+b") as fh:
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if sys.platform == "win32":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _data_digest(value, kind):
    # The original selector exposes metadata validators that do not read forecasts.
    from ocean import select
    if kind == "develop":
        archives, keys = select.DEV_ARCHIVE_NAMES, select.DEV_ISSUE_COUNT_KEYS
    else:
        archives, keys = select.REFIT_ARCHIVE_NAMES, select.REFIT_ISSUE_COUNT_KEYS
    return select.validate_data_digest(value, kind, expected_archives=archives,
                                       expected_issue_keys=keys)


def _previous(previous: Path, legacy, combined, models=MODELS, seeds=ORIGINAL_SEEDS):
    """Verify only selected old weights and their frozen metadata, never open dev.npz."""
    from ocean import select

    freeze_path, selection_path = previous / "freeze.json", previous / "selection.json"
    freeze = _read_json(freeze_path)
    selection_sha = _sha(selection_path, freeze["selection"]["sha256"])
    selection = _read_json(selection_path)
    _matches(freeze["version"], 1, "OLD freeze version")
    _matches(freeze["selection"]["path"], "selection.json", "OLD selection path")
    for field in ("seeds", "models", "primary", "static_required"):
        _matches(selection[field], freeze[field], f"OLD selection/freeze {field}")
    _matches(selection["seeds"], list(ORIGINAL_SEEDS), "OLD seed list")
    _matches(selection["primary"], "B", "OLD primary")
    _matches(selection["static_required"], False, "OLD static gate")
    _matches(selection["models"], ["A", "B", "C", "Hu"], "OLD model list")
    selected = selection["digests"]
    for name, digest in legacy.items():
        _matches(freeze["code"][name], digest, f"OLD freeze {name}")
        _matches(selected["code"][name], digest, f"OLD selection {name}")
    _matches(selected["code_digest"], combined, "OLD combined trainer digest")
    dev_data = _data_digest(selected["data"], "develop")
    refit_data = None
    records = {}
    for model in MODELS:
        for receipt in (selection["chosen"][model], freeze["chosen"][model]):
            _matches(receipt["epoch"], EPOCH, f"OLD {model} selected epoch")
            _matches(receipt["step"], STEP, f"OLD {model} selected step")
        _matches(selection["chosen"][model]["rmse"], freeze["chosen"][model]["rmse"],
                 f"OLD {model} selected score receipt")
    for model in models:
        _matches(sorted(freeze["refit"][model]), [str(s) for s in ORIGINAL_SEEDS],
                 f"OLD {model} refit seed list")
        records[model] = {}
        for seed in seeds:
            label = f"OLD {model}/{seed}"
            dev_dir = _directory(previous, "dev", model, str(seed))
            refit_dir = _directory(previous, "refit", model, str(seed))
            dev, refit = (_read_json(dev_dir / "done.json"), _read_json(refit_dir / "done.json"))
            rec = freeze["refit"][model][str(seed)]
            _matches(rec["epoch"], EPOCH, f"{label} freeze epoch")
            _matches(rec["step"], STEP, f"{label} freeze step")
            _matches(rec["model_path"], f"refit/{model}/{seed}/model.pt", f"{label} weight path")
            _matches(rec["done_path"], f"refit/{model}/{seed}/done.json", f"{label} refit path")
            for done, stage in ((dev, "develop"), (refit, "refit")):
                for key, expected in (
                    ("stage", stage), ("model", model), ("seed", seed),
                    ("code_sha256", legacy), ("code_digest", combined),
                ):
                    _matches(done[key], expected, f"{label} {stage} {key}")
                select.validate_config_dict(done["config"], f"{label} {stage}",
                                            expected=ot.TrainConfig().to_dict())
                _require(type(done["threads"]) is int and done["threads"] > 0,
                         f"{label} invalid thread count")
                _require(type(done["params_total"]) is int and done["params_total"] > 0
                         and done["params_trainable"] == done["params_total"],
                         f"{label} incomplete trainable parameter count")
            _matches(refit["threads"], dev["threads"], f"{label} original threads")
            _matches(refit["params_total"], dev["params_total"], f"{label} parameter count")
            _matches(refit["epoch"], EPOCH, f"{label} refit epoch")
            _matches(refit["step"], STEP, f"{label} refit step")
            _matches(dev["data_digest"], dev_data, f"{label} development data")
            this_refit_data = _data_digest(refit["data_digest"], "refit")
            _matches(this_refit_data["archives"]["SODA"], dev_data["archives"]["SODA"],
                     f"{label} refit SODA")
            if refit_data is None:
                refit_data = this_refit_data
            _matches(this_refit_data, refit_data, f"{label} refit data")
            pre_sha = _sha(dev_dir / "pre04.pt", dev["pre_sha256"]["4"])
            model_sha = _sha(refit_dir / "model.pt", refit["sha256"])
            dev_sha = _sha(dev_dir / "done.json", rec["dev_done_sha256"])
            refit_sha = _sha(refit_dir / "done.json", rec["done_sha256"])
            # The forecast digest is checked as a receipt field only; the file is never accessed.
            _require(ot._is_sha256_hex(dev["sha256"]), f"{label} invalid development archive receipt")
            for key, digest in (("pre_sha256", pre_sha), ("dev_done_sha256", dev_sha),
                                ("selection_sha256", selection_sha), ("dev_npz_sha256", dev["sha256"])):
                _matches(refit[key], digest, f"{label} refit {key}")
                _matches(rec[key], digest, f"{label} freeze {key}")
            _matches(rec["model_sha256"], model_sha, f"{label} freeze model SHA")
            for filename, digest in (("pre04.pt", pre_sha), ("done.json", dev_sha),
                                     ("dev.npz", dev["sha256"])):
                _matches(selected["dev"][f"dev/{model}/{seed}/{filename}"], digest,
                         f"{label} selection receipt {filename}")
            records[model][str(seed)] = {
                "pre_sha256": pre_sha, "model_sha256": model_sha, "dev_done_sha256": dev_sha,
                "done_sha256": refit_sha, "threads": dev["threads"], "params": dev["params_total"],
            }
    return {
        "previous": {"freeze_sha256": _sha(freeze_path), "selection_sha256": selection_sha},
        "data_digest": {"develop": dev_data, "refit": refit_data}, "records": records,
    }


def _state(path: Path):
    th = ot._require_torch()
    state = th.load(path, map_location="cpu", weights_only=True)
    _check_state(state, str(path))
    return state


def _check_state(state, label):
    th = ot._require_torch()
    _require(isinstance(state, dict) and bool(state), f"Invalid plain state_dict: {label}")
    for name, tensor in state.items():
        _require(isinstance(name, str) and isinstance(tensor, th.Tensor),
                 f"Invalid state_dict entry: {label}")
        _require(bool(th.isfinite(tensor).all()), f"Nonfinite state tensor {label}/{name}")


def _assert_bitwise_equal(new: Path, old: Path):
    th = ot._require_torch()
    a, b = _state(new), _state(old)
    _require(a.keys() == b.keys(), f"Seed 42 state_dict keys mismatch: {new}")
    for name in a:
        x, y = a[name], b[name]
        _require(x.dtype == y.dtype and x.shape == y.shape,
                 f"Seed 42 tensor metadata mismatch: {new}/{name}")
        # torch.equal on floating values would silently equate positive and negative zero.
        _require(th.equal(x.contiguous().reshape(-1).view(th.uint8),
                          y.contiguous().reshape(-1).view(th.uint8)),
                 f"Seed 42 BITWISE MISMATCH: {new}/{name}")


def _check_replay(out_dir, previous, model, stage):
    if stage == "pre":
        _assert_bitwise_equal(out_dir / "pre04.pt", previous / "dev" / model / "42" / "pre04.pt")
    else:
        _assert_bitwise_equal(out_dir / "model.pt", previous / "refit" / model / "42" / "model.pt")


def _save_state(path, model):
    state = ot._cpu_state_dict(model)
    _check_state(state, str(path))
    ot._atomic_save_torch(path, state)


def _resume_paths(out_dir, epoch):
    return out_dir / f"resume-{epoch:02d}.pt", out_dir / f"resume-{epoch:02d}.json"


def _load_resume(out_dir, identity, model, optimizer):
    th = ot._require_torch()
    complete = [epoch for epoch in range(1, EPOCH + 1) if _resume_paths(out_dir, epoch)[1].exists()]
    _require(bool(complete), "No complete pretraining epoch available for --resume")
    epoch = max(complete)
    _matches(complete, list(range(1, epoch + 1)), "Resume checkpoint sequence")
    # Verify earlier commits as well, and load only the latest model/optimizer.
    for index in complete:
        state_path, meta_path = _resume_paths(out_dir, index)
        meta = _read_json(meta_path)
        _matches(meta["identity"], identity, "Resume provenance")
        _matches(meta["epoch"], index, "Resume epoch")
        _sha(state_path, meta["sha256"])
        for name in ("elapsed_sec", "cmip5_sec"):
            _require(type(meta[name]) in (float, int) and math.isfinite(meta[name])
                     and meta[name] >= 0, f"Invalid resume timing: {name}")
    state = th.load(state_path, map_location="cpu", weights_only=True)
    _check_state(state["model"], "resume model")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])

    # Preserve any partial outputs from the failed session before replaying from
    # the last complete round. Completed checkpoints are never overwritten.
    partials = [out_dir / "pre04.pt", out_dir / "model.pt"]
    partials += [_resume_paths(out_dir, index)[0] for index in range(epoch + 1, EPOCH + 1)]
    partials = [path for path in partials if path.exists()]
    if partials:
        evidence = out_dir / f"interrupted-{uuid4().hex}"
        evidence.mkdir()
        for path in partials:
            path.rename(evidence / path.name)
    return epoch, float(meta["elapsed_sec"]), float(meta["cmip5_sec"])


def _log(model, seed, phase, updates, total, examples, loss, elapsed, epoch=None):
    elapsed = max(elapsed, 1e-9)
    ot._log_progress(
        f"model={model} seed={seed} phase={phase} epoch={epoch} updates={updates}/{total} "
        f"examples={examples} loss={loss:.6f} examples_s={examples / elapsed:.2f} "
        f"wall_s={elapsed:.2f} eta_s={ot._format_eta(elapsed, updates, total):.2f}"
    )


def fit(root: Path, previous: Path, data: Path, model: str, seed: int, threads: int = 4,
        resume: bool = False, *, data_module=None, model_builder=None, stop_after_epoch=None):
    """Fit one independent member with the old RNG streams, then record its immutable receipt."""
    _require(model in MODELS and type(seed) is int and seed in FIT_SEEDS, "Invalid model or fit seed")
    root, previous = _roots(root, previous)
    out_dir = _directory(root, "members", "fit", model, str(seed))
    if resume:
        _require(out_dir.is_dir(), "Missing member directory for --resume")
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
    with _lock(out_dir, ".lock"):
        done_target = out_dir / "done.json"
        freeze_target = root / "members" / "freeze.json"
        _require(not done_target.exists() and not done_target.is_symlink(),
                 "Completed fit cannot be overwritten")
        _require(not freeze_target.exists() and not freeze_target.is_symlink(),
                 "Member ensemble already frozen")
        start = time.perf_counter()
        started_utc = _utc_now()
        try:
            return _fit_locked(root, previous, Path(data), out_dir, model, seed, threads, resume,
                               data_module, model_builder, stop_after_epoch, start, started_utc)
        except BaseException as exc:
            ot._record_failure(out_dir, "members", model, seed, exc, time.perf_counter() - start,
                               resumed=resume, sensitive_paths=(root, previous, Path(data)))
            raise


def _fit_locked(root, previous, data, out_dir, model, seed, threads, resume,
                data_module, model_builder, stop_after_epoch, start, started_utc):
    np, th = ot._require_numpy(), ot._require_torch()
    ot.configure_cpu(threads)
    cfg = CONFIG
    legacy, combined, code = _source_digests()
    old = _previous(previous, legacy, combined, models=(model,), seeds=(42,))
    old42 = old["records"][model]["42"]
    _matches(threads, old42["threads"], "Thread count must match old original training")
    _matches(th.get_num_threads(), threads, "Actual torch thread count")
    dm, builder = ot._load_data_module(data_module), ot._load_model_builder(model_builder)
    cmip5, soda = dm.load_archive(data, "CMIP5"), dm.load_archive(data, "SODA")
    ci = dm.make_issues(cmip5, *cfg.cmip5_train_range, months=cfg.months)
    si = dm.make_issues(soda, *cfg.soda_refit_range, months=cfg.months)
    n_cmip5, n_soda = len(ci.origin), len(si.origin)
    _require(n_cmip5 > 0 and n_soda > 0, "Empty training issues")
    dev_data = ot.build_data_digest((cmip5, soda), {
        "cmip5_train": n_cmip5,
        "soda_dev_train": len(dm.make_issues(soda, *cfg.soda_dev_train_range, months=cfg.months).origin),
        "soda_dev_val": len(dm.make_issues(soda, *cfg.soda_dev_val_range, months=cfg.months).origin),
    })
    refit_data = ot.build_data_digest((soda,), {"soda_refit": n_soda})
    data_digest = {"develop": dev_data, "refit": refit_data}
    _matches(data_digest, old["data_digest"], "Current CMIP5/SODA data fingerprints")
    runtime = {"python": platform.python_version(), "numpy": np.__version__,
               "torch": str(th.__version__), "machine": platform.machine()}
    identity = {
        "version": VERSION, "model": model, "seed": seed, "threads": threads,
        "config": cfg.to_dict(), "code_sha256": code, "legacy_code_digest": combined,
        "data_digest": data_digest, "previous": old["previous"], "runtime": runtime,
    }

    th.manual_seed(seed)
    net = builder(model, months=cfg.months).to(th.device("cpu"))
    params = ot.count_parameters(net)
    _matches(list(params), [old42["params"]] * 2, "Fully trainable pretraining architecture")
    optimizer = th.optim.AdamW(net.parameters(), lr=cfg.pre_lr, weight_decay=cfg.weight_decay)
    epoch, prior_elapsed, prior_pre = _load_resume(out_dir, identity, net, optimizer) if resume else (0, 0., 0.)
    pre_start = time.perf_counter()
    per_epoch = (n_cmip5 + cfg.batch_size - 1) // cfg.batch_size
    session_total = (EPOCH - epoch) * per_epoch
    updates = examples = 0
    for epoch in range(epoch + 1, EPOCH + 1):
        net.train()
        rng = np.random.default_rng(ot.derive_seed(seed, "cmip5_shuffle", epoch))
        th.manual_seed(ot.derive_torch_seed(seed, "cmip5_torch", epoch))
        loss_sum = 0.
        for batch_idx, idx in enumerate(ot.iter_epoch_batches(n_cmip5, cfg.batch_size, rng), 1):
            batch = ot._batch_to_cpu_tensors(dm, cmip5, ci, idx)
            loss_sum += ot._train_step(net, optimizer, *batch, cfg.grad_clip)
            updates += 1
            examples += len(idx)
            if batch_idx % cfg.log_interval == 0 or batch_idx == per_epoch:
                _log(model, seed, "cmip5", updates, session_total, examples, loss_sum / batch_idx,
                     time.perf_counter() - pre_start, epoch)
        state_path, meta_path = _resume_paths(out_dir, epoch)
        _check_state(ot._cpu_state_dict(net), "pretraining checkpoint")
        ot._atomic_save_torch(state_path, {
            "model": ot._cpu_state_dict(net), "optimizer": ot._cpu_optimizer_state_dict(optimizer),
        })
        ot._atomic_write_json(meta_path, {
            "identity": identity, "epoch": epoch, "sha256": _sha(state_path),
            "elapsed_sec": prior_elapsed + time.perf_counter() - start,
            "cmip5_sec": prior_pre + time.perf_counter() - pre_start,
        })
        if stop_after_epoch == epoch:
            raise ot.ResumeStop(f"Stopped after complete CMIP5 epoch {epoch}")

    cmip5_sec = prior_pre + time.perf_counter() - pre_start
    _save_state(out_dir / "pre04.pt", net)
    if seed == 42:
        _check_replay(out_dir, previous, model, "pre")
    pre_sha = _sha(out_dir / "pre04.pt")
    del cmip5, ci, net, optimizer

    # Fresh initialization and AdamW, then strict loading of the selected endpoint.
    refit_start = time.perf_counter()
    th.manual_seed(seed)
    net = builder(model, months=cfg.months).to(th.device("cpu"))
    _matches(list(ot.count_parameters(net)), [old42["params"]] * 2, "Fully trainable refit architecture")
    net.load_state_dict(_state(out_dir / "pre04.pt"), strict=True)
    optimizer = th.optim.AdamW(net.parameters(), lr=cfg.ft_lr, weight_decay=cfg.weight_decay)
    net.train()
    th.manual_seed(ot.derive_torch_seed(seed, "soda_torch"))
    updates = soda_epoch = examples = 0
    loss_sum = 0.
    while updates < STEP:
        soda_epoch += 1
        rng = np.random.default_rng(ot.derive_seed(seed, "soda_shuffle", soda_epoch))
        for idx in ot.iter_epoch_batches(n_soda, cfg.batch_size, rng):
            batch = ot._batch_to_cpu_tensors(dm, soda, si, idx)
            loss_sum += ot._train_step(net, optimizer, *batch, cfg.grad_clip)
            updates += 1
            examples += len(idx)
            if updates % cfg.log_interval == 0 or updates == STEP:
                _log(model, seed, "soda", updates, STEP, examples, loss_sum / updates,
                     time.perf_counter() - refit_start, soda_epoch)
            if updates == STEP:
                break
    _save_state(out_dir / "model.pt", net)
    if seed == 42:
        _check_replay(out_dir, previous, model, "refit")
    done = dict(identity, epoch=EPOCH, step=STEP, params=old42["params"], pre_sha256=pre_sha,
                model_sha256=_sha(out_dir / "model.pt"), started_utc=started_utc, completed_utc=_utc_now(),
                elapsed_sec=prior_elapsed + time.perf_counter() - start, cmip5_sec=cmip5_sec,
                soda_sec=time.perf_counter() - refit_start, resumed=resume)
    ot._atomic_write_json(out_dir / "done.json", done)
    for index in range(1, EPOCH + 1):
        for path in _resume_paths(out_dir, index):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # The fit was committed. A leftover checkpoint is harmless and
                # must not convert an immutable successful receipt into a failure.
                pass
    return done


def _freeze_payload(root: Path, previous: Path):
    legacy, combined, code = _source_digests()
    old = _previous(previous, legacy, combined)
    new_dir = _directory(root, "members", "fit")
    _require(new_dir.is_dir(), "Missing fits")
    _matches(sorted(p.name for p in new_dir.iterdir()), list(MODELS), "Fit model list")
    weights, receipts, replay42 = {}, {}, {}
    runtime = None
    for model in MODELS:
        model_dir = _directory(new_dir, model)
        _matches(sorted(p.name for p in model_dir.iterdir()), [str(s) for s in FIT_SEEDS],
                 f"{model} fit seed list")
        weights[model] = {seed: rec["model_sha256"] for seed, rec in old["records"][model].items()}
        receipts[model] = {}
        old42 = old["records"][model]["42"]
        for seed in FIT_SEEDS:
            out_dir = _directory(model_dir, str(seed))
            done_path = out_dir / "done.json"
            done = _read_json(done_path)
            label = f"Fit {model}/{seed}"
            for key, expected in (
                ("version", VERSION), ("model", model), ("seed", seed), ("epoch", EPOCH),
                ("step", STEP), ("params", old42["params"]), ("threads", old42["threads"]),
                ("config", CONFIG.to_dict()), ("code_sha256", code), ("legacy_code_digest", combined),
                ("data_digest", old["data_digest"]), ("previous", old["previous"]),
            ):
                _matches(done[key], expected, f"{label} {key}")
            if runtime is None:
                runtime = done["runtime"]
            _matches(done["runtime"], runtime, f"{label} runtime")
            _require(isinstance(runtime, dict) and set(runtime) == {"python", "numpy", "torch", "machine"}
                     and all(isinstance(v, str) and v for v in runtime.values()), f"{label} invalid runtime")
            for key in ("elapsed_sec", "cmip5_sec", "soda_sec"):
                _require(type(done[key]) in (int, float) and math.isfinite(done[key]) and done[key] >= 0,
                         f"{label} invalid timing: {key}")
            for key in ("started_utc", "completed_utc"):
                _require(datetime.fromisoformat(done[key]).utcoffset() == timezone.utc.utcoffset(None),
                         f"{label} invalid UTC timestamp")
            _require(datetime.fromisoformat(done["completed_utc"]) >=
                     datetime.fromisoformat(done["started_utc"]), f"{label} inconsistent timestamps")
            record = {"pre_sha256": _sha(out_dir / "pre04.pt", done["pre_sha256"]),
                      "model_sha256": _sha(out_dir / "model.pt", done["model_sha256"]),
                      "done_sha256": _sha(done_path)}
            receipts[model][str(seed)] = record
            if seed == 42:
                _check_replay(out_dir, previous, model, "pre")
                _check_replay(out_dir, previous, model, "refit")
                replay42[model] = record
            else:
                weights[model][str(seed)] = record["model_sha256"]
        _matches(list(weights[model]), [str(s) for s in SEEDS], f"{model} final ensemble seed list")
    return {
        "version": VERSION, "models": list(MODELS), "seeds": list(SEEDS), "weights": weights,
        "receipts": receipts, "replay42": replay42, "original": old["records"],
        "previous": old["previous"], "data_digest": old["data_digest"], "config": CONFIG.to_dict(),
        "code_sha256": code, "legacy_code_digest": combined, "runtime": runtime,
    }


def freeze(root: Path, previous: Path) -> dict:
    root, previous = _roots(root, previous)
    directory = _directory(root, "members")
    _require(directory.is_dir(), "Missing member directory")
    target = directory / "freeze.json"
    with _lock(directory, ".freeze.lock"):
        _require(not target.exists() and not target.is_symlink(), "Freeze already exists")
        manifest = dict(_freeze_payload(root, previous), frozen_utc=_utc_now())
        ot._atomic_write_json(target, manifest)
    return manifest


def verify_freeze(root: Path, previous: Path) -> dict:
    """Read-only recomputation of selected old and new files, including both seed-42 controls."""
    root, previous = _roots(root, previous)
    record = _read_json(_directory(root, "members") / "freeze.json")
    frozen_utc = record.get("frozen_utc")
    _require(isinstance(frozen_utc, str) and
             datetime.fromisoformat(frozen_utc).utcoffset() == timezone.utc.utcoffset(None),
             "Invalid freeze UTC timestamp")
    _matches(record, dict(_freeze_payload(root, previous), frozen_utc=frozen_utc),
             "Member freeze")
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit")
    freeze_parser = commands.add_parser("freeze")
    for command in (fit_parser, freeze_parser):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--previous", type=Path, required=True)
    fit_parser.add_argument("--data", type=Path, required=True)
    fit_parser.add_argument("--model", choices=MODELS, required=True)
    fit_parser.add_argument("--seed", type=int, choices=FIT_SEEDS, required=True)
    fit_parser.add_argument("--threads", type=int, default=4)
    fit_parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(args.root, args.previous, args.data, args.model, args.seed, args.threads, args.resume)
    else:
        freeze(args.root, args.previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
