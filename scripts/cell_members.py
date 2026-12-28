"""Extend the locked primary cell architecture to 40 independent initializations."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import time

from ocean.train import archive_digest, configure_cpu, derive_torch_seed, _hash_ndarray_zero_copy
from ocean_cell import contract as c, evaluate as e, training as t


SEEDS = tuple(range(42, 82))
EXTRA = tuple(range(47, 82))
REPLAY_LEADS = (2, 13, 23)
SUPPLEMENT_CODE = ("scripts/cell_members.py", "scripts/cell_batch.py")
JOBS = tuple((lead, seed) for lead in c.LEADS for seed in EXTRA) + tuple(
    (lead, 42) for lead in REPLAY_LEADS
)


@dataclass(frozen=True)
class MemberKey:
    model: str
    lead: int
    season: int
    seed: int

    def __post_init__(self):
        c.require(
            self.model in c.MODELS and self.season in c.SEASONS and (self.lead, self.seed) in JOBS,
            "Invalid supplemental cell",
        )
        c.require(
            all(type(v) is int for v in (self.lead, self.season, self.seed)),
            "Cell coordinates must be integers",
        )

    def random_seed(self, *tags):
        return derive_torch_seed(self.seed, "ocean_cell", self.lead, self.season, *tags)

    @property
    def identity(self):
        return f"{self.model}/L{self.lead:02d}/S{self.season:02d}/{self.seed}"


def keys(model, replay=False):
    for lead, seed in JOBS:
        if (seed == 42) == replay:
            for season in c.SEASONS:
                yield MemberKey(model, lead, season, seed)


def roots(root, out):
    root, out = Path(root), Path(out)
    c.require(
        root.is_dir() and not root.is_symlink() and not out.is_symlink(), "Invalid or linked run directory"
    )
    root, out = root.resolve(), out.resolve()
    c.require(root.parent == out.parent and root != out, "Use an independent sibling output directory")
    c.require(not out.exists() or out.is_dir(), "Invalid supplemental directory")
    return root, out


def directory(out, key):
    path = Path(out)
    c.require(not path.is_symlink(), "Linked output directory")
    for part in ["replay" if key.seed == 42 else "cells", *key.identity.split("/")]:
        path = path / part
        c.require(not path.is_symlink(), "Linked supplemental cell path")
    return path


@contextmanager
def file_lock(path, *, shared=False, offset=0, length=1):
    c.require(not path.is_symlink(), "Linked worker lock")
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(offset)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, length)
            else:
                import fcntl

                mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another worker holds {path.name}") from error
        yield


@contextmanager
def gate(out, job=None):
    """Exclude freeze/prediction from training and serialize identical array jobs."""
    if job is None:
        with file_lock(out / ".gate.lock", length=len(JOBS)):
            yield
    else:
        lead, seed = job
        job_dir = out / "jobs"
        c.require(not job_dir.is_symlink(), "Linked job directory")
        job_dir.mkdir(exist_ok=True)
        with file_lock(out / ".gate.lock", shared=True, offset=JOBS.index(job)):
            with file_lock(job_dir / f"L{lead:02d}-{seed}.lock"):
                yield


def frozen_absent(out):
    c.require(
        not any(
            (out / name).exists() or (out / name).is_symlink()
            for name in ("freeze.json", "freeze.sha256", "predictions.npz", "predictions.json")
        ),
        "Supplemental training is closed",
    )


def cpu(threads):
    c.require(type(threads) is int and threads == 1, "Exactly one CPU thread is required")
    c.require(t.np is not None and t.torch is not None, "NumPy and PyTorch are required")
    configure_cpu(threads)
    t.torch.use_deterministic_algorithms(True)
    c.require(
        t.torch.get_num_threads() == 1 and t.torch.get_num_interop_threads() == 1,
        "PyTorch did not enter single-thread execution",
    )


def metadata(root):
    doc, psha = c.read_protocol(root)
    sel, ssha = c.read_selection(root, psha)
    code = {
        **doc["code_sha256"],
        **{
            name: c.digest(c.REPO / name)
            for name in ("ocean_cell/select.py", "ocean_cell/evaluate.py", "ocean/evaluate.py")
        },
    }
    c.require(
        sel["selector_sha256"] == code["ocean_cell/select.py"]
        and sel["dev_pretrain_sha256"] == c.digest(root / "dev_pretrain.csv"),
        "Selection source or pretraining table changed",
    )
    code.update({name: c.digest(c.REPO / name) for name in SUPPLEMENT_CODE})
    model = sel["primary"]
    info = dict(
        version=1,
        root=str(root),
        protocol_sha256=psha,
        selection_sha256=ssha,
        primary=model,
        chosen=sel["chosen"][model],
        params=doc["params"][model],
        threads=doc["threads"],
        runtime=doc["runtime"],
        archives=doc["archives"],
        data_files=doc["data_files"],
        code_sha256=code,
        seeds=list(SEEDS),
        supplement_seeds=list(EXTRA),
        leads=list(c.LEADS),
        seasons=list(c.SEASONS),
        replay_seed=42,
        replay_leads=list(REPLAY_LEADS),
    )
    return info, doc, sel


def original_record(root, doc, sel, info, task):
    psha, ssha = info["protocol_sha256"], info["selection_sha256"]
    folder = c.cell_dir(root, "refit", *task)
    refit = c.check_refit(root, doc, psha, sel, ssha, *task)
    signed, sha = c.read_record(folder / "done.json")
    c.require(c.encode(signed) == c.encode(refit), "Original receipt changed while reading")
    return {
        "done_sha256": sha,
        "model_sha256": refit["artifacts"]["model.pt"],
        "pre_sha256": refit["pre_sha256"],
        "dev_done_sha256": refit["dev_done_sha256"],
    }


def original_records(root, doc, sel, info):
    e.check_refit_tree(root)
    records = {c.key(*task): original_record(root, doc, sel, info, task) for task in c.tasks()}
    c.require(
        len({rec["model_sha256"] for rec in records.values()}) == len(records),
        "Duplicate original refit weights",
    )
    return records


def validate_original_index(records, sel):
    c.require(set(records) == {c.key(*task) for task in c.tasks()}, "Incomplete original refit index")
    for identity, entry in records.items():
        c.require(
            set(entry) == {"done_sha256", "model_sha256", "pre_sha256", "dev_done_sha256"}
            and all(c.valid_hash(v) for v in entry.values())
            and entry["dev_done_sha256"] == sel["development"][identity],
            "Invalid original receipt",
        )


def init(root, out):
    root, out = roots(root, out)
    cpu(1)
    out.mkdir(exist_ok=True)
    with gate(out):
        c.require(
            {p.name for p in out.iterdir()} <= {".gate.lock", "lock.json", "lock.sha256"},
            "Use a new supplemental directory",
        )
        info, doc, sel = metadata(root)
        info["original_refits"] = original_records(root, doc, sel, info)
        current, _, _ = metadata(root)
        c.require(
            current == {k: v for k, v in info.items() if k != "original_refits"},
            "Original protocol or selection changed during initialization",
        )
        return c.seal(out, "lock", info)


def read_lock(root, out):
    info, lock_sha = c.read_seal(out, "lock")
    expected, doc, sel = metadata(root)
    c.require(
        {k: v for k, v in info.items() if k != "original_refits"} == expected,
        "Supplemental lock no longer agrees with original protocol, selection or code",
    )
    validate_original_index(info["original_refits"], sel)
    return info, lock_sha, doc, sel


def state_bytes(state):
    return {
        name: (str(value.dtype), tuple(value.shape), value.detach().cpu().contiguous().numpy().tobytes())
        for name, value in state.items()
    }


def state_signature(state):
    tensors = {
        name: hashlib.sha256(c.encode([dtype, shape]) + raw).hexdigest()
        for name, (dtype, shape, raw) in state_bytes(state).items()
    }
    return hashlib.sha256(c.encode(tensors)).hexdigest(), tensors


def checked_state(path, sha, key, params):
    return e.checked_model(c.checked_bytes(path, sha), key.model, params).state_dict()


def replay_evidence(root, doc, sel, info, key, states):
    task = (key.model, key.lead, key.season, key.seed)
    old = original_record(root, doc, sel, info, task)
    c.require(old == info["original_refits"][key.identity], "Original replay source changed")
    pre = f"pre{info['chosen']['pre_epoch']:02d}.pt"
    paths = {
        pre: (c.cell_dir(root, "develop", *task) / pre, old["pre_sha256"]),
        "model.pt": (c.cell_dir(root, "refit", *task) / "model.pt", old["model_sha256"]),
    }
    evidence = {}
    for name, (path, sha) in paths.items():
        original = checked_state(path, sha, key, info["params"])
        actual = state_bytes(states[name])
        expected = state_bytes(original)
        c.require(actual.keys() == expected.keys(), f"Replay tensor keys differ for {key.identity}/{name}")
        for tensor in expected:
            c.require(
                actual[tensor] == expected[tensor], f"Replay mismatch: {key.identity}/{name}/{tensor}"
            )
        digest, tensors = state_signature(original)
        evidence[name] = dict(original_sha256=sha, state_sha256=digest, tensors=tensors)
    return evidence


def cell_identity(info, lock_sha, key):
    return dict(
        version=1,
        stage="replay" if key.seed == 42 else "supplement",
        model=key.model,
        lead=key.lead,
        season=key.season,
        seed=key.seed,
        lock_sha256=lock_sha,
        protocol_sha256=info["protocol_sha256"],
        selection_sha256=info["selection_sha256"],
        params=info["params"],
        threads=info["threads"],
        **info["chosen"],
    )


def check_cell(root, out, info, lock_sha, doc, sel, key, *, validate_states=True):
    target = directory(out, key)
    pre = f"pre{info['chosen']['pre_epoch']:02d}.pt"
    names = {pre, "model.pt"}
    c.require(
        target.is_dir() and {p.name for p in target.iterdir()} == names | {"done.json"},
        f"Incomplete or unexpected supplemental cell: {key.identity}",
    )
    record, done_sha = c.read_record(target / "done.json")
    identity = cell_identity(info, lock_sha, key)
    c.require(
        all(c.encode(record.get(k)) == c.encode(v) for k, v in identity.items()),
        "Supplemental cell identity differs",
    )
    c.require(
        set(record) == set(identity) | {"elapsed_sec", "artifacts", "state_sha256", "replay"},
        "Supplemental receipt fields differ",
    )
    elapsed = record["elapsed_sec"]
    c.require(
        type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0,
        "Invalid supplemental timing",
    )
    artifacts, signatures = record["artifacts"], record["state_sha256"]
    c.require(
        set(artifacts) == set(signatures) == names and all(c.valid_hash(v) for v in signatures.values()),
        "Invalid supplemental artifact index",
    )
    for name, sha in artifacts.items():
        c.require(c.valid_hash(sha) and c.digest(target / name) == sha, "Supplemental checkpoint changed")
    if validate_states:
        states = {
            name: checked_state(target / name, artifacts[name], key, info["params"]) for name in names
        }
        c.require(
            signatures == {name: state_signature(state)[0] for name, state in states.items()},
            "Supplemental tensor signature differs",
        )
        if key.seed == 42:
            c.require(
                record["replay"] == replay_evidence(root, doc, sel, info, key, states),
                "Replay evidence differs",
            )
        if info["chosen"]["ft_epoch"] == 0:
            c.require(
                state_bytes(states[pre]) == state_bytes(states["model.pt"]),
                "Zero-update refit changed the selected pretraining state",
            )
    if key.seed != 42:
        c.require(record["replay"] is None, "Unexpected replay evidence")
    else:
        c.require(
            isinstance(record["replay"], dict) and set(record["replay"]) == names, "Missing replay evidence"
        )
    return dict(
        done_sha256=done_sha,
        pre_sha256=artifacts[pre],
        model_sha256=artifacts["model.pt"],
        pre_state_sha256=signatures[pre],
        model_state_sha256=signatures["model.pt"],
    )


def train_cell(root, out, info, lock_sha, doc, sel, key, cmip, soda, *, resume=False):
    target = directory(out, key)

    def verify():
        return check_cell(root, out, info, lock_sha, doc, sel, key)

    with t._prepare_cell(target, resume, verify, out, "refit") as (work, completed):
        if completed is not None:
            return completed
        start = time.perf_counter()
        cfg = doc["config"]
        pre_epoch, ft_epoch = info["chosen"]["pre_epoch"], info["chosen"]["ft_epoch"]
        pre = f"pre{pre_epoch:02d}.pt"
        builder, readout = t._model_functions(None, None)
        net = t.fresh_model(key, builder)
        t._verify_model(net, doc, key)
        samples = t.extract_cell(cmip, t.CMIP5_RANGE, key)
        # The optimizer, ordering and dropout seeds are the production ones. Only
        # the last required CMIP5 checkpoint is emitted; there is no SODA selection.
        t._pretrain(net, samples, key, {**cfg, "pre_epochs": [pre_epoch]}, work)
        del net, samples
        net = t.fresh_model(key, builder, t.load_state(work / pre))
        t._verify_model(net, doc, key)
        optimizer = t.transfer_optimizer(net, readout, cfg)
        fit = t.extract_cell(soda, t.SODA_REFIT_RANGE, key)
        for epoch in range(1, ft_epoch + 1):
            t.train_epoch(net, optimizer, fit, key, "transfer", epoch, cfg["batch_ft"], cfg["clip"])
        t.save_state(work / "model.pt", net)
        artifacts = {name: c.digest(work / name) for name in (pre, "model.pt")}
        states = {
            name: checked_state(work / name, sha, key, info["params"]) for name, sha in artifacts.items()
        }
        if ft_epoch == 0:
            c.require(
                state_bytes(states[pre]) == state_bytes(states["model.pt"]),
                "Zero-update refit changed state",
            )
        replay = replay_evidence(root, doc, sel, info, key, states) if key.seed == 42 else None
        record = dict(
            cell_identity(info, lock_sha, key),
            elapsed_sec=time.perf_counter() - start,
            artifacts=artifacts,
            state_sha256={name: state_signature(state)[0] for name, state in states.items()},
            replay=replay,
        )
        c.require(c.read_seal(out, "lock")[1] == lock_sha, "Supplemental lock changed during training")
        current, _, _ = metadata(root)
        c.require(
            current == {k: v for k, v in info.items() if k != "original_refits"},
            "Original source changed during training",
        )
        frozen_absent(out)
        c.publish(work / "done.json", c.encode(record))
        c.require(not target.exists(), "Supplemental target already exists")
        work.rename(target)
        return verify()


def train_many(root, out, data, jobs, threads=1, resume=False):
    root, out = roots(root, out)
    jobs = tuple(tuple(job) for job in jobs)
    c.require(
        jobs
        and all(job in JOBS and all(type(v) is int for v in job) for job in jobs)
        and len(set(jobs)) == len(jobs),
        "Only distinct registered supplemental and replay jobs are permitted",
    )
    cpu(threads)
    first_lock = None
    for lead, seed in jobs:
        with gate(out, (lead, seed)):
            frozen_absent(out)
            info, lock_sha, doc, sel = read_lock(root, out)
            if first_lock is None:
                soda = t.load_verified_archive(Path(data), doc, "SODA")
                cmip = t.load_verified_archive(Path(data), doc, "CMIP5")
                for archive in (cmip, soda):
                    for name in ("fields", "labels", "wet", "lat", "lon"):
                        getattr(archive, name).setflags(write=False)
                first_lock = lock_sha
            c.require(lock_sha == first_lock, "Supplemental lock changed between array jobs")
            for season in c.SEASONS:
                key = MemberKey(info["primary"], lead, season, seed)
                train_cell(root, out, info, lock_sha, doc, sel, key, cmip, soda, resume=resume)
                print(f"Verified {key.identity}", flush=True)


def train(root, out, data, lead, seed, threads=1, resume=False):
    train_many(root, out, data, [(lead, seed)], threads, resume)


def check_tree(out, model):
    for family, leads, seeds in (("cells", c.LEADS, EXTRA), ("replay", REPLAY_LEADS, (42,))):
        folder = out / family
        e._exact_dirs(folder, (model,))
        e._exact_dirs(folder / model, (f"L{lead:02d}" for lead in leads))
        for lead in leads:
            lead_dir = folder / model / f"L{lead:02d}"
            e._exact_dirs(lead_dir, (f"S{season:02d}" for season in c.SEASONS))
            for season in c.SEASONS:
                e._exact_dirs(lead_dir / f"S{season:02d}", map(str, seeds), worker_sidecars=True)


def check_main_freeze(root, info, doc, sel, *, required=False):
    present = [
        (root / name).exists() or (root / name).is_symlink() for name in ("freeze.json", "freeze.sha256")
    ]
    if not required and not all(present):
        # The original refits are complete and independently locked, whether or
        # not the main-run freeze has been published yet.
        return None
    main, sha = c.read_seal(root, "freeze")
    expected = dict(
        version=1,
        protocol_sha256=info["protocol_sha256"],
        selection_sha256=info["selection_sha256"],
        dev_summary_sha256=sel["dev_summary_sha256"],
        primary=info["primary"],
        chosen=sel["chosen"],
        models=list(c.MODELS),
        leads=list(c.LEADS),
        seasons=list(c.SEASONS),
        seeds=list(c.SEEDS),
        threads=info["threads"],
        counts={"refit_models": len(info["original_refits"])},
    )
    c.require(
        all(c.encode(main.get(k)) == c.encode(v) for k, v in expected.items()),
        "Original freeze metadata differs",
    )
    expected_refits = {
        identity: {k: rec[k] for k in ("done_sha256", "model_sha256")}
        for identity, rec in info["original_refits"].items()
    }
    c.require(main["refit"] == expected_refits, "Original freeze differs from locked refit receipts")
    for name, sha256 in info["code_sha256"].items():
        if name not in SUPPLEMENT_CODE:
            c.require(main["code_sha256"].get(name) == sha256, "Original freeze source differs")
    if required:
        c.require(main["code_sha256"] == e.code_digests(doc), "Original evaluation source changed")
    return main, sha


def freeze_metadata(info, lock_sha):
    return dict(
        version=1,
        lock_sha256=lock_sha,
        primary=info["primary"],
        chosen=info["chosen"],
        seeds=list(SEEDS),
        counts={
            "extra_cells": len(EXTRA) * len(c.LEADS) * len(c.SEASONS),
            "replay_cells": len(REPLAY_LEADS) * len(c.SEASONS),
        },
    )


def original_state_sets(root, info):
    """Bind distinct tensor states of the primary model's original five members."""
    seen_pre, seen_models = set(), set()
    model = info["primary"]
    pre = f"pre{info['chosen']['pre_epoch']:02d}.pt"
    for lead in c.LEADS:
        for season in c.SEASONS:
            for seed in c.SEEDS:
                task = (model, lead, season, seed)
                key = t.CellKey(*task)
                identity = c.key(*task)
                receipt = info["original_refits"][identity]
                original_pre = checked_state(
                    c.cell_dir(root, "develop", *task) / pre, receipt["pre_sha256"], key, info["params"]
                )
                original_model = checked_state(
                    c.cell_dir(root, "refit", *task) / "model.pt",
                    receipt["model_sha256"],
                    key,
                    info["params"],
                )
                if info["chosen"]["ft_epoch"] == 0:
                    c.require(
                        state_bytes(original_pre) == state_bytes(original_model),
                        f"Original zero-transfer refit changed state: {identity}",
                    )
                pre_sha, _ = state_signature(original_pre)
                model_sha, _ = state_signature(original_model)
                c.require(
                    pre_sha not in seen_pre and model_sha not in seen_models,
                    f"Duplicated original independent tensor state: {identity}",
                )
                seen_pre.add(pre_sha)
                seen_models.add(model_sha)
    return seen_pre, seen_models


def freeze(root, out):
    root, out = roots(root, out)
    cpu(1)
    with gate(out):
        c.require(
            not any(
                (out / name).exists() or (out / name).is_symlink()
                for name in ("predictions.npz", "predictions.json")
            ),
            "Historical prediction already started",
        )
        info, lock_sha, doc, sel = read_lock(root, out)
        c.require(
            original_records(root, doc, sel, info) == info["original_refits"],
            "Original refit index changed",
        )
        check_main_freeze(root, info, doc, sel)
        check_tree(out, info["primary"])
        manifest = freeze_metadata(info, lock_sha)
        seen_models = {entry["model_sha256"] for entry in info["original_refits"].values()}
        seen_pre = {entry["pre_sha256"] for entry in info["original_refits"].values()}
        seen_pre_states, seen_model_states = original_state_sets(root, info)
        for family, replay in (("cells", False), ("replay", True)):
            records = {}
            for key in keys(info["primary"], replay):
                receipt = check_cell(root, out, info, lock_sha, doc, sel, key)
                if not replay:
                    for name, seen in (
                        ("pre_sha256", seen_pre),
                        ("model_sha256", seen_models),
                        ("pre_state_sha256", seen_pre_states),
                        ("model_state_sha256", seen_model_states),
                    ):
                        c.require(
                            receipt[name] not in seen,
                            f"Duplicated independent state: {key.identity}/{name}",
                        )
                        seen.add(receipt[name])
                records[key.identity] = receipt
            manifest[family] = records
        c.require(
            len(manifest["cells"]) == manifest["counts"]["extra_cells"]
            and len(manifest["replay"]) == manifest["counts"]["replay_cells"],
            "Incomplete supplemental freeze",
        )
        c.require(read_lock(root, out)[1] == lock_sha, "Supplemental lock changed during freeze")
        return c.seal(out, "freeze", manifest)


def verify_freeze(root, out, info, lock_sha, doc, sel):
    frozen, sha = c.read_seal(out, "freeze")
    c.require(
        {k: v for k, v in frozen.items() if k not in ("cells", "replay")}
        == freeze_metadata(info, lock_sha),
        "Supplemental freeze metadata differs",
    )
    check_tree(out, info["primary"])
    for family, replay in (("cells", False), ("replay", True)):
        expected = list(keys(info["primary"], replay))
        c.require(set(frozen[family]) == {key.identity for key in expected}, f"Incomplete {family} index")
        for key in expected:
            receipt = check_cell(root, out, info, lock_sha, doc, sel, key, validate_states=False)
            c.require(receipt == frozen[family][key.identity], f"Frozen receipt changed: {key.identity}")
    return frozen, sha


def original_predictions(root, info, main, main_sha):
    np = t.np
    folder = root / "eval"
    c.require(
        folder.is_dir() and not folder.is_symlink(), "Missing or linked original evaluation directory"
    )
    summary, sha = c.read_record(folder / "summary.json")
    expected = dict(
        version=1,
        primary=info["primary"],
        freeze_sha256=main_sha,
        protocol_sha256=info["protocol_sha256"],
        selection_sha256=info["selection_sha256"],
        code_sha256=main["code_sha256"],
        threads=1,
        batch_size=e.BATCH_SIZE,
        baseline_audit_sha256=main["baseline"]["audit_sha256"],
        baseline_predictions_sha256=main["baseline"]["artifact_digests"]["predictions_sha256"],
    )
    c.require(
        all(c.encode(summary.get(k)) == c.encode(v) for k, v in expected.items()),
        "Original evaluation is not linked to the signed main run",
    )
    anchor, _ = c.read_record(c.REPO / e.ANCHOR)
    c.require(
        main["baseline"]["artifact_digests"] == anchor["artifact_digests"]
        and main["baseline"]["models"] == anchor["models"],
        "Original reference audit differs",
    )
    fields = set(c.MODELS) | {"truth", "Ham", "Hu"}
    payload = c.checked_bytes(folder / "predictions.npz", summary["predictions_sha256"])
    arrays = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        c.require(
            set(archive.files) == fields and len(archive.files) == len(fields),
            "Invalid original prediction fields",
        )
        for name in fields:
            value = archive[name]
            shape = e.CUBE if name in ("truth", "Ham") else (len(c.SEEDS),) + e.CUBE
            c.require(
                value.shape == shape
                and value.dtype == np.float32
                and np.isfinite(value).all()
                and summary["shapes"][name] == list(shape),
                f"Invalid original prediction array: {name}",
            )
            if name in (info["primary"], "truth", "Ham", "Hu"):
                arrays[name] = value
    c.require(
        _hash_ndarray_zero_copy(arrays["Ham"]) == summary["ham_data_sha256"], "Original Ham archive changed"
    )
    return arrays, summary, sha


def predict(root, out, data, threads=1):
    from ocean import data as ocean_data

    root, out = roots(root, out)
    cpu(threads)
    np = t.np
    with gate(out):
        c.require(
            not (out / "predictions.json").exists() and not (out / "predictions.json").is_symlink(),
            "Supplemental predictions already complete",
        )
        info, lock_sha, doc, sel = read_lock(root, out)
        frozen, freeze_sha = verify_freeze(root, out, info, lock_sha, doc, sel)
        c.require(
            original_records(root, doc, sel, info) == info["original_refits"],
            "Original refit index changed",
        )
        main, main_sha = check_main_freeze(root, info, doc, sel, required=True)
        old, original_summary, original_summary_sha = original_predictions(root, info, main, main_sha)
        # Historical data is first accessed after every prerequisite weight is frozen.
        data = Path(data)
        sources = e.verify_godas_sources(data)
        archive = ocean_data.load_archive(data, "GODAS")
        godas_sha = archive_digest(archive)["sha256"]
        c.require(
            sources == original_summary["godas_source_hashes"]
            and godas_sha == original_summary["godas_data_sha256"],
            "GODAS archive differs from original evaluation",
        )
        issues = ocean_data.make_issues(archive, *e.BOUNDS, months=3)
        truth = e.check_truth(archive, issues, old["truth"])
        pred = np.full((len(SEEDS),) + e.CUBE, np.nan, dtype=np.float32)
        pred[: len(c.SEEDS)] = old[info["primary"]]
        for lead in c.LEADS:
            l = lead - 2
            for season in c.SEASONS:
                s = season - 1
                key = MemberKey(info["primary"], lead, season, EXTRA[0])
                cell = t.extract_cell(archive, e.BOUNDS, key)
                selected = np.flatnonzero(issues.valid[:, l] & (issues.season[:, l] == s))
                x, _, wet, y, valid = ocean_data.batch(archive, issues, selected)
                c.require(
                    len(cell) == e.CUBE[0]
                    and np.array_equal(cell.member, issues.member[selected])
                    and np.array_equal(cell.row, issues.row[selected, l])
                    and np.array_equal(cell.row, np.arange(*e.BOUNDS))
                    and np.array_equal(cell.origin, issues.origin[selected])
                    and np.array_equal(cell.x.numpy(), x)
                    and np.array_equal(cell.wet.numpy(), wet)
                    and valid[:, l].all()
                    and np.array_equal(cell.y.numpy(), y[:, l])
                    and np.array_equal(cell.y.numpy(), truth[:, s, l]),
                    "Supplemental cell windows or targets differ",
                )
                for seed in EXTRA:
                    key = MemberKey(info["primary"], lead, season, seed)
                    entry = frozen["cells"][key.identity]
                    model = e.checked_model(
                        c.checked_bytes(directory(out, key) / "model.pt", entry["model_sha256"]),
                        key.model,
                        info["params"],
                    )
                    prediction, _ = t.predict(model, cell, e.BATCH_SIZE)
                    c.require(
                        prediction.shape == (e.CUBE[0],) and np.isfinite(prediction).all(),
                        "Invalid cell predictions",
                    )
                    pred[SEEDS.index(seed), :, s, l] = prediction
        c.require(
            np.isfinite(pred).all() and np.array_equal(pred[: len(c.SEEDS)], old[info["primary"]]),
            "Missing or changed original predictions",
        )
        arrays = dict(pred=pred, truth=old["truth"], Ham=old["Ham"], Hu=old["Hu"])
        c.require(
            read_lock(root, out)[1] == lock_sha
            and c.read_seal(out, "freeze")[1] == freeze_sha
            and c.read_seal(root, "freeze")[1] == main_sha
            and c.digest(root / "eval" / "summary.json") == original_summary_sha
            and c.digest(root / "eval" / "predictions.npz") == original_summary["predictions_sha256"],
            "Signed inputs changed during prediction",
        )
        payload = io.BytesIO()
        np.savez_compressed(payload, **arrays)
        content = payload.getvalue()
        summary = dict(
            version=1,
            lock_sha256=lock_sha,
            freeze_sha256=freeze_sha,
            primary=info["primary"],
            seeds=list(SEEDS),
            threads=threads,
            batch_size=e.BATCH_SIZE,
            protocol_sha256=info["protocol_sha256"],
            selection_sha256=info["selection_sha256"],
            original_freeze_sha256=main_sha,
            original_summary_sha256=original_summary_sha,
            original_predictions_sha256=original_summary["predictions_sha256"],
            godas_data_sha256=godas_sha,
            godas_source_hashes=sources,
            shapes={name: list(value.shape) for name, value in arrays.items()},
            predictions_sha256=hashlib.sha256(content).hexdigest(),
        )
        c.keep_or_publish(out / "predictions.npz", content)
        c.publish(out / "predictions.json", c.encode(summary))
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "train", "freeze", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name in ("train", "predict"):
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--threads", type=int, default=1)
        if name == "train":
            command.add_argument("--lead", type=int, choices=c.LEADS, required=True)
            command.add_argument("--seed", type=int, choices=(42, *EXTRA), required=True)
            command.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "init":
        print(f"Supplemental lock: {init(args.root, args.out)}")
    elif args.command == "train":
        train(args.root, args.out, args.data, args.lead, args.seed, args.threads, args.resume)
    elif args.command == "freeze":
        print(f"Supplemental freeze: {freeze(args.root, args.out)}")
    else:
        print(
            f"Supplemental predictions: {predict(args.root, args.out, args.data, args.threads)['predictions_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
