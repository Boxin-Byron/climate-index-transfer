"""Authenticate shift training receipts and states; replay source draws and initial statistics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
from itertools import combinations, product
import math
import multiprocessing
from pathlib import Path
import platform
import re
import sys

from validation import replay_shift_drift as drift


old, inner, raw, audit, rank_inner = drift.old, drift.inner, drift.raw, drift.audit, drift.rank_inner
need, same = drift.need, drift.same
REPO = drift.REPO
ARMS = {"main": ("S", "P", "SP"), "members": ("R", "S", "P", "SP")}
HELD = (6, 13, 20)
PROBE = (2, 7, 10, 13, 18, 23)
MODELS, LEADS, SEASONS, SEEDS, PRE = inner.MODELS, inner.LEADS, inner.SEASONS, inner.SEEDS, inner.PRE
YEARS, TOL = 139, 1e-5
CORE = (
    "ocean_shift/PLAN.md",
    "ocean_shift/experiment.py",
    "ocean_shift/model.py",
    "ocean_shift/perturb.py",
)
DEPENDENCIES = ("validation/replay_shift_drift.py", *drift.DEPENDENCIES)
JOBS = tuple(product(LEADS, SEASONS))
_CTX = None


def group_leads(group):
    need(group in ARMS, "unknown fit group")
    return LEADS if group == "main" else PROBE


def tasks(group):
    return product(MODELS, group_leads(group), SEASONS, SEEDS)


def index_keys():
    return {group + "/" + raw.identity(task) for group in ARMS for task in tasks(group)}


def check_tree(root, group):
    top = root / group / "dev"
    need((root / group).is_dir() and not (root / group).is_symlink(), "invalid fit group directory")
    raw.exact_children(top, MODELS)
    for name in MODELS:
        mdir = top / name
        raw.exact_children(mdir, (f"L{lead:02d}" for lead in group_leads(group)))
        for lead in group_leads(group):
            ldir = mdir / f"L{lead:02d}"
            raw.exact_children(ldir, (f"S{season:02d}" for season in SEASONS))
            for season in SEASONS:
                raw.exact_children(ldir / f"S{season:02d}", map(str, SEEDS), workers=True)


def control_seals(root, dh):
    files = {f"{m}/pre{e:02d}.pt" for m, e in product(MODELS, PRE)}
    raw.exact_children(root / "checks", ("0", "1"))
    result = []
    for copy in (0, 1):
        directory = root / "checks" / str(copy)
        seen = set()
        for child in directory.iterdir():
            need(child.is_dir() and not child.is_symlink(), "invalid calibration directory")
            if child.name in MODELS:
                seen.add(child.name)
            else:
                need(
                    re.fullmatch(r"\.[ABC]\.failed\.\d+", child.name) is not None,
                    "unexpected calibration artifact",
                )
        need(seen == set(MODELS), "incomplete calibration directories")
        for name in MODELS:
            need(
                {p.name for p in (directory / name).iterdir()} == {f"pre{e:02d}.pt" for e in PRE},
                "unexpected calibration files",
            )
        doc, sha = inner.seal(root, f"check_{copy}")
        same(doc, dict(design=dh, files=doc["files"]), "calibration seal differs")
        need(set(doc["files"]) == files, "missing calibration states")
        for path, digest in doc["files"].items():
            audit.signed(directory / path, digest)
        result.append(sha)
    return result


def attest(root, previous, reference):
    """Check prior seals and fit manifests; return design, selection and source/R4 context."""
    import numpy as np
    import torch

    root, previous, reference = map(Path, (root, previous, reference))
    context, offsets, _ = drift.attest_reference(reference, previous)
    audit.signed(reference / "offsets.npz", offsets["archive"])
    audit.signed(reference / "offsets.csv", offsets["table"])
    profile = drift.attest_profile(root)
    _, sha, _, _ = drift.read_drift(root, profile)
    review, ticket = inner.seal(root, "drift_review")
    same(
        review,
        dict(
            version=1,
            drift=sha,
            states=3960,
            rows=546,
            checker=audit.hash_file(REPO / "validation/replay_shift_drift.py"),
            max_abs=review["max_abs"],
            dependencies={p: audit.hash_file(REPO / p) for p in drift.DEPENDENCIES},
        ),
        "drift review binding differs",
    )
    need(type(review["max_abs"]) in (int, float) and 0 <= review["max_abs"] <= TOL, "failed drift review")
    design, dh = inner.seal(root, "design")
    same(
        design,
        dict(
            version=1,
            diagnosis=ticket,
            reference=drift.REFERENCE,
            source=rank_inner.BASELINE["protocol"],
            arms=list(ARMS["members"]),
            held=list(HELD),
            probe=list(PROBE),
            runtime=dict(
                python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)
            ),
            code={p: audit.hash_file(REPO / p) for p in CORE},
        ),
        "fit design differs",
    )
    same(
        {k: context.protocol["config"][k] for k in ("batch", "lr", "weight_decay", "clip", "dropout")},
        dict(batch=32, lr=0.003, weight_decay=0.01, clip=1.0, dropout=0.1),
        "training rate or batch differs",
    )
    same(context.protocol["splits"]["CMIP5"], [2, 141], "source calendar differs")
    checks = control_seals(root, dh)
    selection, sh = inner.seal(root, "selection")
    index = selection["index"]
    same(selection, dict(design=dh, checks=checks, index=index), "fit selection differs")
    rank_inner.index_check(index, index_keys())
    for group in ARMS:
        check_tree(root, group)
    return dh, sh, selection, context.protocol, context


def source_archive(data, protocol):
    receipts = raw.verify_sources(data, REPO, ("CMIP5",))
    same(
        {k: protocol["raw"][k] for k in receipts},
        {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in receipts.items()},
        "raw CMIP5 evidence differs",
    )
    cmip = inner.load_source(data, "CMIP5")
    same(raw.archive_fingerprint(cmip, "CMIP5"), protocol["archives"]["CMIP5"], "decoded CMIP5 differs")
    for name in ("fields", "labels", "wet", "lat", "lon"):
        getattr(cmip, name).setflags(write=False)
    return cmip


def member_ids(group):
    need(group in ARMS, "unknown training fold")
    return tuple(i for i in range(21) if group == "main" or i not in HELD)


def calendar(lead, season):
    import numpy as np

    months = raw.cell_months(2, 141, season, lead, 1716)
    target = 24 + 12 * np.arange(2, 141) + season
    need(
        months.shape == (YEARS, 3)
        and np.all(months[:, 2] == target - lead)
        and np.all(np.diff(months, axis=1) == 1)
        and np.all(np.diff(months[:, 0]) == 12),
        "causal year or month differs",
    )
    return months


def blocks():
    # The first four of nine contiguous sections have 16 years; the rest have 15.
    edges = (0, 16, 32, 48, 64, 79, 94, 109, 124, 139)
    return tuple(slice(a, b) for a, b in zip(edges[:-1], edges[1:]))


def source_cells(cmip, group, lead, season):
    """Gather the training fold before constructing any templates or batches."""
    import numpy as np

    members = member_ids(group)
    months = calendar(lead, season)
    x = np.ascontiguousarray(cmip.fields[np.asarray(members)[:, None, None], months[None]])
    wet = cmip.wet[list(members)]
    need(
        x.shape == (len(members), YEARS, 3, 2, 24, 72)
        and x.dtype == np.float32
        and np.isfinite(x).all()
        and wet.shape == (len(members), 2, 24, 72)
        and wet.dtype == np.bool_,
        "invalid member-local training fold",
    )
    target = cmip.labels[list(members), 2:141, season - 1]
    need(target.shape == (len(members), YEARS) and np.isfinite(target).all(), "invalid training targets")
    return x, wet


def regions():
    """The signed profile's disjoint equator, flanks and outside regions."""
    import numpy as np

    lat = np.arange(-55, 65, 5)[:, None]
    lon = np.arange(0, 360, 5)[None, :]
    pacific = (lon >= 120) & (lon <= 280)
    equator = (abs(lat) <= 5) & pacific
    flanks = (abs(lat) > 5) & (abs(lat) <= 20) & pacific
    return equator, flanks, ~(equator | flanks)


def templates(x, wet, months):
    """Independent calendar block averages and the equatorial Pacific exclusion taper."""
    import numpy as np

    lat = np.arange(-55, 65, 5)[:, None]
    lon = np.arange(0, 360, 5)[None, :]
    distance = np.maximum(np.maximum(abs(lat) - 5, 0), np.maximum(120 - lon, lon - 280))
    taper = np.minimum(np.maximum(distance / 10, 0), 1)
    protected, _, _ = regions()
    need(
        np.all(taper[protected] == 0)
        and np.all(taper[(abs(lat) == 10) & (lon >= 120) & (lon <= 280)] == 0.5)
        and np.all(taper[(abs(lat) >= 15) & (abs(lat) <= 20) & (lon >= 120) & (lon <= 280)] == 1),
        "Pacific exclusion or flank taper differs",
    )
    parts = blocks()
    result = np.empty((len(x), len(parts), 2, 24, 72), dtype=np.float32)
    for i, part in enumerate(parts):
        need(np.all(months[part, :] % 12 == months[0] % 12), "donors use a different input calendar")
        result[:, i] = x[:, part].mean(axis=(1, 2), dtype=np.float64) * taper * wet
    need(np.isfinite(result).all() and not np.any(result[..., protected]), "invalid protected template")
    return result


def plans(task, members):
    """Draw two distinct nonadjacent donor blocks using exclusive member-local streams."""
    import numpy as np

    parts = blocks()
    allowed = [np.asarray([j for j in range(9) if abs(j - i) >= 2]) for i in range(9)]
    answer = np.full((4, len(members), YEARS, 2), -1, dtype=np.int64)
    for ep in range(4):
        for k, member in enumerate(members):
            rng = np.random.default_rng(rank_inner.seed_for(task, "shift", "perturb", ep + 1, member))
            for i, part in enumerate(parts):
                for year in range(part.start, part.stop):
                    if rng.random() < 0.5:
                        answer[ep, k, year] = rng.choice(allowed[i], size=2, replace=False)
        for i, part in enumerate(parts):
            pairs = answer[ep, :, part]
            inactive = np.all(pairs == -1, axis=-1)
            valid = np.all((pairs >= 0) & (pairs < 9) & (abs(pairs - i) > 1), axis=-1)
            need(np.all(inactive | (valid & (pairs[..., 0] != pairs[..., 1]))), "invalid donor calendars")
            for j in allowed[i]:
                # An entire intervening block separates the receiver and each donor.
                donor = parts[j]
                need(donor.stop < part.start or part.stop < donor.start, "donor overlaps receiving block")
    return answer


def input_statistics(x, wet, bank, draws):
    """Compute actual float32 first-frame shift RMS for the three disjoint regions."""
    import numpy as np

    rms = np.zeros((4, 2, 3), dtype=np.float64)
    active = (draws[..., 0] >= 0).sum((1, 2))
    partition = regions()
    support = np.stack([wet[:, :, mask].sum((0, 2)) * YEARS for mask in partition], axis=1)
    need(np.all(support > 0), "empty training support")
    for epoch in range(4):
        for k, values in enumerate(x):
            ids = np.flatnonzero(draws[epoch, k, :, 0] >= 0)
            a, b = draws[epoch, k, ids].T
            first = values[ids, 0]
            delta = (first + (bank[k, a] - bank[k, b])) - first
            need(
                not np.any(delta[:, ~wet[k]]) and not np.any(delta[..., partition[0]]),
                "perturbation changed dry or protected input",
            )
            squared = delta.astype(np.float64) ** 2
            for region, mask in enumerate(partition):
                rms[epoch, :, region] += squared[..., mask].sum((0, 2))
    return np.sqrt(rms / support), active


def batch_order(task, members, epoch):
    import torch

    n = len(members) * YEARS
    generator = torch.Generator().manual_seed(rank_inner.seed_for(task, "geo", "order", epoch))
    order = torch.randperm(n, generator=generator)
    steps = math.ceil(n / 32)
    chunks = torch.tensor_split(order, steps)
    need(
        torch.equal(order.sort().values, torch.arange(n))
        and sum(len(chunk) for chunk in chunks) == n
        and all(0 < len(chunk) <= 32 for chunk in chunks),
        "training sample order differs",
    )
    return chunks


def initial_network(task):
    return rank_inner.initial_networks(task)[4]


def forward(net, x, g, separate):
    """Independent R4/S eval, using full zero-field inference for the separated arm."""
    import numpy as np
    import torch

    need(not net.training, "expected frozen evaluation network")
    if not separate:
        return rank_inner.forward(net, x, g)
    lat = np.arange(-55, 65, 5)[:, None]
    lon = np.arange(0, 360, 5)[None, :]
    eq = torch.from_numpy((abs(lat) <= 5) & (lon >= 120) & (lon <= 280))
    support = g.wet[:, None] & eq
    clean = torch.where(g.wet[:, None], x, 0.0)
    area = torch.from_numpy(np.cos(np.deg2rad(lat)).astype(np.float32)).double()
    weights = support * area
    total = weights.sum((-2, -1), keepdim=True)
    mean = (clean.double() * weights).sum((-2, -1), keepdim=True) / torch.where(total > 0, total, 1.0)
    field = torch.where(support, mean.float(), 0.0)
    return rank_inner.forward(net, clean - field, g) + (
        rank_inner.forward(net, field, g) - rank_inner.forward(net, torch.zeros_like(x), g)
    )


def read_fit(root, group, task, dh, sha):
    import numpy as np

    tag = raw.identity(task)
    folder = root / group / "dev" / tag
    files = {"summary.npz"} | {f"{arm}{ep}.pt" for arm, ep in product(ARMS[group], PRE)}
    need(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == files | {"done.json"},
        "unexpected fit cell files",
    )
    rec = inner.signed_json(folder / "done.json", sha)
    samples = len(member_ids(group)) * YEARS
    expected = dict(
        version=1,
        design=dh,
        id=tag,
        group=group,
        arms=list(ARMS[group]),
        params=inner.PARAMS[task[0]] + 64,
        samples=samples,
        updates=4 * math.ceil(samples / 32),
    )
    same(
        {k: v for k, v in rec.items() if k not in ("files", "draws", "initial")},
        expected,
        "fit receipt binding differs",
    )
    need(
        raw.digest_ok(rec["draws"])
        and raw.digest_ok(rec["initial"])
        and set(rec["files"]) == files
        and all(raw.digest_ok(v) for v in rec["files"].values()),
        "invalid fit signatures",
    )
    payload = inner.signed_payload(folder / "summary.npz", rec["files"]["summary.npz"])
    specs = dict(train_mse=(len(ARMS[group]), 4), input_rms=(4, 2, 3), active=(4,), initial_rms=(1,))
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        need(len(z.files) == len(specs) and set(z.files) == set(specs), "unexpected fit statistics")
        summary = {name: z[name] for name in specs}
    for name, shape in specs.items():
        a = summary[name]
        need(
            a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all() and (a >= 0).all(),
            f"invalid fit statistic {name}",
        )
    need(
        np.all(summary["active"] <= samples) and np.all(summary["active"] == summary["active"].astype(int)),
        "invalid activity counts",
    )
    need(not np.any(summary["input_rms"][..., 0]), "protected equatorial RMS must be exactly zero")
    return folder, rec, summary


def calibrations(root, reference, context):
    """Both control copies must exactly match the twelve registered R4 states."""
    for name in MODELS:
        task = (name, 13, 12, 42)
        selected = context.selection["development"]["r4/" + raw.identity(task)]
        folder, rec, _ = rank_inner.read_fit(reference, context.control["protocol"], 4, task, selected)
        baseline = initial_network(task)
        same(rank_inner.initial_digest(baseline), rec["initial"], "R4 calibration initialization differs")
        for ep in PRE:
            file = f"pre{ep:02d}.pt"
            signature = rank_inner.checkpoint(baseline, folder / file, rec["artifacts"][file])
            for copy in (0, 1):
                doc, _ = inner.seal(root, f"check_{copy}")
                path = f"{name}/{file}"
                net = initial_network(task)
                state = rank_inner.checkpoint(net, root / "checks" / str(copy) / path, doc["files"][path])
                same(state, signature, "R4 calibration tensor contents differ")
    return 12


def initialize(root, reference, dh, selection, context, cmip):
    global _CTX
    import torch
    from ocean_geo.grid import compile_grid

    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker thread count differs")
    _CTX = root, reference, dh, selection, context, cmip, compile_grid(torch.from_numpy(cmip.wet.copy()))


def check_controls():
    root, reference, _, _, context, *_ = _CTX
    return calibrations(root, reference, context)


def replay_job(job):
    import numpy as np
    import torch

    root, _, dh, selection, _, cmip, geometry = _CTX
    lead, season = job
    rows = []
    maximum = 0.0
    for group in ARMS:
        if lead not in group_leads(group):
            continue
        members = member_ids(group)
        x, wet = source_cells(cmip, group, lead, season)
        bank = templates(x, wet, calendar(lead, season))
        for seed in SEEDS:
            key = ("A", lead, season, seed)
            draws = plans(key, members)
            rms, count = input_statistics(x, wet, bank, draws)
            digest = hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()
            orders = [batch_order(key, members, ep) for ep in range(1, 5)]
            same(sum(map(len, orders)), 368 if group == "main" else 316, "training updates differ")
            m, year = np.divmod(orders[0][0].numpy(), YEARS)
            first = torch.from_numpy(x[m, year])
            g = geometry.take(torch.from_numpy(np.asarray(members)[m]))
            for name in MODELS:
                task = name, lead, season, seed
                ident = group + "/" + raw.identity(task)
                folder, rec, arr = read_fit(root, group, task, dh, selection["index"][ident])
                net = initial_network(task)
                same(rank_inner.initial_digest(net), rec["initial"], "initial weight digest differs")
                same(rec["draws"], digest, "donor sample digest differs")
                need(np.array_equal(arr["active"], count), "perturbation activity differs")
                difference = forward(net, first, g, True) - forward(net, first, g, False)
                initial_rms = np.sqrt(np.mean(difference.astype(np.float64) ** 2))
                maximum = max(
                    maximum,
                    inner.near(rms, arr["input_rms"], TOL, "perturbation RMS differs"),
                    inner.near(
                        np.asarray([initial_rms]), arr["initial_rms"], TOL, "initial separation RMS differs"
                    ),
                )
                states = []
                for arm, ep in product(ARMS[group], PRE):
                    filename = f"{arm}{ep}.pt"
                    file_sha = rec["files"][filename]
                    states.append((file_sha, rank_inner.checkpoint(net, folder / filename, file_sha)))
                rows.append((ident, states))
        del x, wet, bank
    return job, maximum, rows


def run(root, previous, reference, data, workers):
    old.configure_environment()
    root, previous, reference, data = map(Path, (root, previous, reference, data))
    paths = tuple(p.resolve() for p in (root, previous, reference, data))
    need(
        all(p.is_dir() and not p.is_symlink() for p in (root, previous, reference, data))
        and paths[1].parent == paths[2].parent
        and all(a != b and a not in b.parents and b not in a.parents for a, b in combinations(paths, 2)),
        "overlapping or invalid fit/source paths",
    )
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    dependencies = {name: audit.hash_file(REPO / name) for name in DEPENDENCIES}
    dh, sh, selection, protocol, context = attest(root, previous, reference)
    cmip = source_archive(data, protocol)
    files, states, cells = set(), set(), set()
    counts = dict(main=0, members=0)
    maximum = 0.0

    def consume(results):
        nonlocal maximum
        for expected, result in zip(JOBS, results):
            job, diff, rows = result
            same(job, expected, "worker job differs")
            maximum = max(maximum, diff)
            for ident, entries in rows:
                group = ident.split("/")[0]
                need(
                    ident in selection["index"]
                    and ident not in cells
                    and len(entries) == len(ARMS[group]) * len(PRE),
                    "unexpected fit cell",
                )
                cells.add(ident)
                counts[group] += 1
                for file_sha, state in entries:
                    need(file_sha not in files and state not in states, "duplicate checkpoint weights")
                    files.add(file_sha)
                    states.add(state)
            if len(cells) % 360 == 0:
                print(f"fit replay {len(cells)}/5040 cells; max_abs={maximum:.9g}", flush=True)

    args = root, reference, dh, selection, context, cmip
    if workers == 1:
        initialize(*args)
        controls = check_controls()
        consume(map(replay_job, JOBS))
    else:
        # Slurm runs on Linux; no parent Torch tensor operations are performed before fork.
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize,
            initargs=args,
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            controls = pool.submit(check_controls).result()
            consume(pool.map(replay_job, JOBS, chunksize=1))
    need(
        cells == index_keys()
        and counts == dict(main=3960, members=1080)
        and len(states) == len(files) == 32400
        and controls == 12,
        "incomplete fit review",
    )
    same(attest(root, previous, reference)[:3], (dh, sh, selection), "signed fit inputs changed")
    audit.signed(checker, checker_sha)
    for name, digest in dependencies.items():
        audit.signed(REPO / name, digest)
    return dict(
        version=1,
        design=dh,
        selection=sh,
        checker=checker_sha,
        dependencies=dependencies,
        main=counts["main"],
        members=counts["members"],
        states=len(states),
        controls=controls,
        max_abs=float(maximum),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args(argv)
    try:
        old.resource_check(args.workers)
        report = run(args.root, args.previous, args.reference, args.data, args.workers)
        sha = old.write_seal(args.root, "fit_review", report)
        print(
            f"fit PASS main={report['main']} members={report['members']} states={report['states']} "
            f"controls={report['controls']} max_abs={report['max_abs']:.9g} review_sha256={sha}",
            flush=True,
        )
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
        print(f"fit FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
