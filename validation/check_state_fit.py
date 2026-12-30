"""Authenticate the seventh-round fits and independently replay their data and state receipts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
from itertools import combinations, product
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

from ocean_cell import contract
from validation import check_state_probe as probe
from validation import replay_cell as raw
from validation import replay_geo_inner as inner
from validation import replay_geo_outer as outer
from validation import replay_memory as audit
from validation import replay_rank_inner as rank_inner
from validation import state_reference as reference


REPO = inner.REPO
PILOT = "a8b59d7a1f22f633d54be0c2531ee210adba5e396b59148cee0d98f54aaac1b7"
CORE = (
    *probe.CODE,
    "ocean_state/PLAN.md",
    "ocean_state/samples.py",
    "ocean_state/model.py",
    "ocean_state/training.py",
    "ocean_rank/model.py",
    "ocean_shift/experiment.py",
    "ocean_geo/train.py",
    "ocean_geo/models.py",
    "ocean_geo/grid.py",
    "ocean_cell/contract.py",
    "ocean/train.py",
    "scripts/cell_batch.py",
)
DEPENDENCIES = (
    "validation/check_state_probe.py",
    "validation/state_reference.py",
    "validation/replay_rank_inner.py",
    "validation/replay_geo_outer.py",
    "validation/replay_geo_inner.py",
    "validation/replay_memory.py",
    "validation/replay_cell.py",
    "ocean_geo/models.py",
    "ocean_geo/grid.py",
    "ocean_cell/contract.py",
    "docs/zenodo-4646653.json",
)
MODELS, LEADS, SEASONS, SEEDS, PRE = inner.MODELS, inner.LEADS, inner.SEASONS, inner.SEEDS, inner.PRE
PROBE_LEADS = (2, 7, 10, 13, 18, 23)
MEMBERS = probe.MEMBERS
CAL = MEMBERS[::3]
RUNS = {
    "main": (tuple(range(21)), (11, 141)),
    "inner": (tuple(m for m in MEMBERS if m not in CAL), (11, 99)),
    "members": (MEMBERS, (11, 99)),
}
ARMS = {group: ("VG",) if group == "inner" else reference.ARMS for group in RUNS}
CELLS, STATES, TOL = 9000, 58320, 1e-6
JOBS = tuple(product(LEADS, SEASONS))
need, same = audit.need, audit.same
_CTX = None


def group_leads(group):
    need(group in RUNS, "unknown fit group")
    return PROBE_LEADS if group == "members" else LEADS


def tasks(group):
    return product(MODELS, group_leads(group), SEASONS, SEEDS)


def index_keys():
    return {group + "/" + raw.identity(task) for group in RUNS for task in tasks(group)}


def hashes(names):
    return {name: audit.hash_file(REPO / name) for name in names}


def check_tree(root, group):
    need((root / group).is_dir() and not (root / group).is_symlink(), "invalid fit group")
    trunk = root / group / "dev"
    raw.exact_children(trunk, MODELS)
    for model in MODELS:
        mdir = trunk / model
        raw.exact_children(mdir, (f"L{lead:02d}" for lead in group_leads(group)))
        for lead in group_leads(group):
            ldir = mdir / f"L{lead:02d}"
            raw.exact_children(ldir, (f"S{season:02d}" for season in SEASONS))
            for season in SEASONS:
                raw.exact_children(ldir / f"S{season:02d}", map(str, SEEDS), workers=True)


def attest(root, previous):
    """Bind the signed probe, fixed geographic source, fit definition and complete selection."""
    import torch

    root, previous = Path(root), Path(previous)
    _, probe_sha, _, _ = probe.read_probe(root)
    review, review_sha = inner.seal(root, "probe_review")
    need(review_sha == PILOT, "unexpected physical-state probe review")
    same(
        review,
        dict(
            version=1,
            probe=probe_sha,
            checker=audit.hash_file(REPO / "validation/check_state_probe.py"),
            rows=96,
            max_abs=review["max_abs"],
            dependencies=hashes(probe.DEPENDENCIES),
        ),
        "probe review binding differs",
    )
    need(type(review["max_abs"]) in (float, int) and 0 <= review["max_abs"] <= 1e-8, "failed probe review")
    protocol, ph = inner.seal(previous, "protocol")
    need(ph == probe.PROTOCOL, "unexpected geographic protocol")
    runtime = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__))
    same(protocol["runtime"], runtime, "geographic runtime differs")
    raw.checked_code(protocol["code"], inner.CORE, REPO)
    design, dh = inner.seal(root, "design")
    same(
        design,
        dict(
            version=1,
            protocol=ph,
            probe_review=review_sha,
            code=hashes(CORE),
            runtime=runtime,
            groups={g: [list(ids), list(span)] for g, (ids, span) in RUNS.items()},
            arms=list(reference.ARMS),
            leads=list(PROBE_LEADS),
            epochs=list(PRE),
            seeds=list(SEEDS),
            config=inner.CONFIG,
        ),
        "state training definition differs",
    )
    selection, sh = inner.seal(root, "selection")
    index = selection["index"]
    same(selection, dict(version=1, design=dh, index=index, states=STATES), "fit selection differs")
    rank_inner.index_check(index, index_keys())
    need(len(index) == CELLS, "incorrect selection size")
    for group in RUNS:
        check_tree(root, group)
    return SimpleNamespace(dh=dh, sh=sh, index=index, protocol=protocol)


def source_archive(data, protocol):
    """Read CMIP5 only, verifying both raw receipt and decoded archival fingerprint."""
    receipts = raw.verify_sources(data, REPO, ("CMIP5",))
    same(
        {name: protocol["raw"][name] for name in receipts},
        {name: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for name, v in receipts.items()},
        "raw CMIP5 receipt differs",
    )
    cmip = inner.load_source(data, "CMIP5")
    same(raw.archive_fingerprint(cmip, "CMIP5"), protocol["archives"]["CMIP5"], "decoded CMIP5 differs")
    for name in ("fields", "labels", "wet", "lat", "lon"):
        getattr(cmip, name).setflags(write=False)
    return cmip


def read_fit(root, context, group, task):
    """Authenticate a fit manifest and summary; checkpoint bytes are verified on load."""
    model, lead, season, seed = task
    need(
        model in MODELS and lead in group_leads(group) and season in SEASONS and seed in SEEDS,
        "unexpected fit task",
    )
    tag = raw.identity(task)
    folder = Path(root) / group / "dev" / tag
    for path in (folder, *tuple(folder.parents)[:5]):
        need(path.is_dir() and not path.is_symlink(), "invalid fit cell directory")
    ident = group + "/" + tag
    rec = inner.signed_json(folder / "done.json", context.index[ident])
    ids, span = RUNS[group]
    samples = len(ids) * (span[1] - span[0])
    expected = dict(
        version=1,
        design=context.dh,
        id=tag,
        group=group,
        arms=list(ARMS[group]),
        samples=samples,
        updates=4 * math.ceil(samples / 32),
        initial=rec["initial"],
        files=rec["files"],
    )
    same(rec, expected, "fit receipt binding differs")
    initials, files = rec["initial"], rec["files"]
    names = {"summary.npz"} | {f"{a}{ep}.pt" for a, ep in product(ARMS[group], PRE)}
    need(
        set(initials) == set(ARMS[group])
        and all(raw.digest_ok(v) for v in initials.values())
        and set(files) == names
        and all(raw.digest_ok(v) for v in files.values())
        and {p.name for p in folder.iterdir()} == names | {"done.json"},
        "unexpected fit manifest or artifacts",
    )
    if group != "inner":
        need(initials["U"] == initials["V"] and initials["UG"] == initials["VG"], "unpaired initialization")
    for name in names:
        audit.regular(folder / name)
    specs = dict(theta=(7,), reference=(2,), moments=(len(ids), 5, 2), loss=(len(ARMS[group]), 4))
    payload = inner.signed_payload(folder / "summary.npz", files["summary.npz"])
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        need(sorted(archive.files) == sorted(specs), "unexpected fit summary keys")
        summary = {name: archive[name] for name in specs}
    for name, shape in specs.items():
        value = summary[name]
        need(
            value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
            f"invalid fit summary {name}",
        )
    need(
        summary["reference"][1] > 0
        and (summary["moments"][..., 1] >= 0).all()
        and (summary["loss"] >= 0).all(),
        "invalid fit summary statistics",
    )
    return folder, rec, summary


def statistics(data, group):
    """Use the registered training subset of precomputed sample-local main-grid fields."""
    ids, (start, stop) = RUNS[group]
    full_ids, (first, last) = RUNS["main"]
    years = last - first
    need(np.array_equal(data.member, np.repeat(full_ids, years)), "unexpected main-grid member calendar")
    # Projection/background is sample-local. Only the selected member-years enter each fit.
    spans = [slice(m * years + start - first, m * years + stop - first) for m in ids]
    coords = np.concatenate([data.coords[sl] for sl in spans])
    truth = np.concatenate([data.truth[sl] for sl in spans])
    theta = reference.ridge(coords, truth)
    p = theta[0] + coords @ theta[1:]
    moments = np.empty((len(ids), 5, 2), dtype=np.float64)
    for i, sl in enumerate(spans):
        for j, name in enumerate(("truth", "coords", "background", "raw", "relative")):
            values = np.asarray(getattr(data, name)[sl], dtype=np.float64)
            moments[i, j] = values.mean(), (values**2).mean()
    return dict(theta=theta, reference=np.array([truth.mean(), p.std()]), moments=moments)


def cell_statistics(source, lead, season):
    """Build the physical fields once per lead/season, irrespective of model and initial seed."""
    data = reference.fields(source, *RUNS["main"], lead, season)
    return {g: statistics(data, g) for g in RUNS if lead in group_leads(g)}


def verify_statistics(expected, observed):
    return max(inner.near(observed[k], expected[k], TOL, f"fit {k} differs") for k in expected)


def checkpoint_states(folder, rec, group, task):
    """Verify all initial signatures, parameter counts and retained tensor payloads."""
    entries = []
    for arm in ARMS[group]:
        net = reference.initial(task, arm)
        same(rank_inner.initial_digest(net), rec["initial"][arm], "initial state digest differs")
        size = sum(v.numel() * (2 if v.is_complex() else 1) for v in net.parameters())
        need(
            size == inner.PARAMS[task[0]] + 64 + (5 if arm.endswith("G") else 0),
            "incorrect parameter count",
        )
        for epoch in PRE:
            name = f"{arm}{epoch}.pt"
            sha = rec["files"][name]
            rank_inner.checkpoint(net, folder / name, sha)
            entries.append((sha, rank_inner.initial_digest(net)))
    return entries


def initialize(root, context, cmip):
    import torch

    global _CTX
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "incorrect worker thread count")
    _CTX = root, context, cmip


def replay_job(job):
    root, context, cmip = _CTX
    lead, season = job
    expected = cell_statistics(cmip, lead, season)
    rows, maximum = [], 0.0
    for group, stats in expected.items():
        for model, seed in product(MODELS, SEEDS):
            task = model, lead, season, seed
            folder, rec, saved = read_fit(root, context, group, task)
            maximum = max(maximum, verify_statistics(stats, saved))
            ident = group + "/" + raw.identity(task)
            rows.append((ident, checkpoint_states(folder, rec, group, task)))
    return job, maximum, rows


def consume(results, context):
    files, states, cells = set(), set(), set()
    counts = {g: 0 for g in RUNS}
    maximum = 0.0
    for position, (job, difference, rows) in enumerate(results):
        need(position < len(JOBS), "unexpected extra fit worker job")
        lead, season = JOBS[position]
        same(job, (lead, season), "fit worker job differs")
        need(type(difference) in (int, float) and 0 <= difference <= TOL, "fit worker tolerance exceeded")
        maximum = max(maximum, difference)
        expected = {
            group + "/" + raw.identity((model, lead, season, seed))
            for group in RUNS
            if lead in group_leads(group)
            for model, seed in product(MODELS, SEEDS)
        }
        need(
            {ident for ident, _ in rows} == expected and len(rows) == len(expected),
            "fit worker coverage differs",
        )
        for ident, entries in rows:
            group = ident.split("/")[0]
            need(
                ident in context.index
                and ident not in cells
                and len(entries) == len(ARMS[group]) * len(PRE),
                "unexpected reviewed cell",
            )
            cells.add(ident)
            counts[group] += 1
            for file_sha, state_sha in entries:
                need(
                    raw.digest_ok(file_sha)
                    and raw.digest_ok(state_sha)
                    and file_sha not in files
                    and state_sha not in states,
                    "invalid or duplicate checkpoint weights",
                )
                files.add(file_sha)
                states.add(state_sha)
        if len(cells) % 360 == 0:
            print(f"fit replay {len(cells)}/{CELLS} cells; max_abs={maximum:.9g}", flush=True)
    need(
        cells == set(context.index) == index_keys()
        and counts == dict(main=3960, inner=3960, members=1080)
        and len(files) == len(states) == STATES,
        "incomplete fit review",
    )
    return maximum


def run(root, previous, data, workers):
    root, previous, data = map(Path, (root, previous, data))
    paths = tuple(p.resolve() for p in (root, previous, data))
    need(
        all(p.is_dir() and not p.is_symlink() for p in (root, previous, data))
        and all(a != b and a not in b.parents and b not in a.parents for a, b in combinations(paths, 2)),
        "overlapping or invalid fit/source paths",
    )
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    checker = audit.hash_file(Path(__file__))
    dependencies = hashes(DEPENDENCIES)
    context = attest(root, previous)
    cmip = source_archive(data, context.protocol)
    args = root, context, cmip
    if workers == 1:
        initialize(*args)
        maximum = consume(map(replay_job, JOBS), context)
    else:
        # Linux Slurm workers share the read-only authenticated input archive by fork.
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize,
            initargs=args,
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            maximum = consume(pool.map(replay_job, JOBS, chunksize=1), context)
    same(vars(attest(root, previous)), vars(context), "sealed fit inputs changed")
    audit.signed(Path(__file__), checker)
    same(hashes(DEPENDENCIES), dependencies, "independent fit sources changed")
    return dict(
        version=1,
        design=context.dh,
        selection=context.sh,
        checker=checker,
        dependencies=dependencies,
        cells=CELLS,
        states=STATES,
        max_abs=maximum,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args(argv)
    try:
        outer.resource_check(args.workers)
        doc = run(args.root, args.previous, args.data, args.workers)
        sha = contract.seal(args.root, "fit_review", doc)
        need(inner.seal(args.root, "fit_review") == (doc, sha), "fit review readback differs")
        print(
            f"fit PASS cells={doc['cells']} states={doc['states']} max_abs={doc['max_abs']:.9g} review={sha}",
            flush=True,
        )
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        TypeError,
        IndexError,
        EOFError,
    ) as exc:
        print(f"fit FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
