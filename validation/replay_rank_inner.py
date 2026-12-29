"""Independently authenticate and replay the fifth-round inner rank experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import io
import itertools
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

from validation import replay_cell as raw
from validation import replay_geo_inner as inner
from validation import replay_memory as audit


REPO = inner.REPO
RANKS = (4, 8)
CORE = {"ocean_rank/__init__.py", "ocean_rank/model.py", "ocean_rank/train.py", "ocean_rank/PLAN.md"}
BASELINE = {
    "protocol": "61b9c8a9a732f71ccc52af06b635e844d8678c3be5afb556e9abaaf3c74b881a",
    "selection": "fb08e95682e44d43d8fbf86e65b07358dd36cce5f2248a40727546c6766f92c9",
    "inner_review": "2a3527af9fa1ad40f0593c6763cdb97ee494d3211136dbcea7120642722eb4c9",
    "freeze": "422b0927e3a27f7ca88c9ab8540efdf0fe63e7963ebc9ddb72efe8e01a11ef09",
    "forecasts": "e3c7fb84dcee621c69abb6d82b9e586b88dedc32f3e088b743a7ff6e92e2c0c9",
    "outer_review": "8fda3abe34a94c98ecc4be9a9a4b3ddf46e0a92d67f45ef312fc3d066a6487b1",
    "report": "6a3edcbef311e9ed9c281d167e083dfdddf7c7caba6f3db5938bc13766cf068f",
}
JOBS = tuple(itertools.product(inner.LEADS, inner.SEASONS))
IDENTITIES = {raw.identity(task) for task in inner.TASKS}
MODELS = {f"r{rank}/{tag}" for rank in RANKS for tag in IDENTITIES}
need, same = inner.need, inner.same
_CTX = None


def schedule():
    return {
        model: {
            f"{lo}-{hi}": dict(pre_epoch=4 if model in ("B", "C") and lo == 2 else 1, mode="source")
            for lo, hi in inner.BANDS
        }
        for model in inner.MODELS
    }


def index_check(index, keys):
    need(isinstance(index, dict) and set(index) == keys, "incomplete selection index")
    need(
        all(raw.digest_ok(h) for h in index.values()) and len(set(index.values())) == len(keys),
        "invalid or duplicate receipt hashes",
    )


def attest(root, previous, repo):
    import numpy as np
    import torch

    runtime = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__))
    protocol, ph = inner.seal(root, "protocol")
    same(
        protocol,
        dict(
            version=1,
            reference=BASELINE,
            ranks=list(RANKS),
            runtime=runtime,
            code={name: audit.hash_file(repo / name) for name in CORE},
        ),
        "rank protocol differs",
    )
    # The published reference hashes authenticate manifests only; never open outer forecasts.
    old = {}
    for name, expected_sha in BASELINE.items():
        old[name], sha = inner.seal(previous, name)
        same(sha, expected_sha, f"different reference {name}")
    source = old["protocol"]
    same(source["runtime"], runtime, "reference numerical runtime changed")
    raw.checked_code(source["code"], inner.CORE, repo)
    ref = old["selection"]
    same(ref["chosen"], schedule(), "reference schedule differs")
    same(ref["protocol_sha256"], BASELINE["protocol"], "reference protocol binding differs")
    audit.signed(repo / "ocean_geo/select.py", ref["selector_sha256"])
    audit.signed(previous / "inner.csv", ref["inner_sha256"])
    audit.signed(previous / "learning.csv", ref["learning_sha256"])
    for name in (
        "validation/replay_cell.py",
        "validation/replay_memory.py",
        "validation/replay_geo_inner.py",
    ):
        audit.signed(repo / name, old["outer_review"]["checker_code"][name])
    review = old["inner_review"]
    expected = dict(
        version=1,
        protocol_sha256=BASELINE["protocol"],
        selection_sha256=BASELINE["selection"],
        checker_sha256=audit.hash_file(repo / "validation/replay_geo_inner.py"),
        states=7920,
        rows=36,
        learning=12,
    )
    same({k: v for k, v in review.items() if k != "max_abs"}, expected, "reference review differs")
    need(
        type(review["max_abs"]) in (int, float) and 0 <= review["max_abs"] <= inner.TOL,
        "failed reference review",
    )
    index_check(ref["development"], IDENTITIES)
    selection, sh = inner.seal(root, "selection")
    same(sorted(selection), ["chosen", "development", "protocol"], "rank selection fields differ")
    same(selection["protocol"], ph, "selection protocol changed")
    same(selection["chosen"], schedule(), "fixed source schedule changed")
    index_check(selection["development"], MODELS)
    return ph, sh, selection, source, ref


def sources(data, protocol, ref, repo):
    import numpy as np

    receipts = raw.verify_sources(data, repo, ("CMIP5", "SODA"))
    same(
        protocol["raw"],
        {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in receipts.items()},
        "source checksum binding differs",
    )
    same(sorted(protocol["archives"]), ["CMIP5", "SODA"], "unexpected source archives")
    cmip = inner.load_source(data, "CMIP5")
    same(raw.archive_fingerprint(cmip, "CMIP5"), protocol["archives"]["CMIP5"], "CMIP5 archive differs")
    full = inner.load_source(data, "SODA")
    same(raw.archive_fingerprint(full, "SODA"), protocol["archives"]["SODA"], "SODA archive differs")
    # Full SODA access ends with decoded-archive authentication.
    soda = SimpleNamespace(
        fields=full.fields[:, :888].copy(), labels=full.labels[:, :72].copy(), wet=full.wet.copy()
    )
    del full
    for source in (cmip, soda):
        for name in ("fields", "labels", "wet"):
            getattr(source, name).setflags(write=False)
    truth = np.concatenate((soda.labels[0, 2:52], soda.labels[0, 57:72]))
    same(
        hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest(),
        ref["truth_sha256"],
        "reference target digest differs",
    )
    return cmip, soda


def seed_for(task, *tags):
    _, lead, season, seed = task
    value = "::".join(map(str, (seed, "ocean_cell", lead, season, *tags)))
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def initial_batch(cmip, task):
    """Gather the first balanced, shuffled CMIP5 batch in member-local calendars."""
    import numpy as np
    import torch

    _, lead, season, _ = task
    need(
        cmip.fields.shape == (21, 1716, 2, 24, 72) and cmip.labels.shape == (21, 141, 12),
        "CMIP5 training dimensions differ",
    )
    n = 21 * 139
    chunks = math.ceil(n / 32)
    need(chunks * 4 == 368, "training update count differs")
    indexes = torch.randperm(n, generator=torch.Generator().manual_seed(seed_for(task, "geo", "order", 1)))
    members, rows = np.divmod(indexes[: math.ceil(n / chunks)].numpy(), 139)
    windows = raw.cell_months(2, 141, season, lead, 1716)[rows]
    x = np.ascontiguousarray(cmip.fields[members[:, None], windows])
    need(x.shape == (32, 3, 2, 24, 72) and np.isfinite(x).all(), "invalid first training batch")
    return torch.from_numpy(x), torch.from_numpy(members)


def initial_networks(task):
    """Reconstruct original initialization and a separate six-row random stream."""
    import torch
    from ocean_geo.models import build

    torch.manual_seed(seed_for(task, "geo", "init"))
    base = build(task[0]).eval()
    bound = 1 / math.sqrt(24)
    generator = torch.Generator().manual_seed(seed_for(task, "rank", "extend"))
    extra = torch.empty((6, 24)).uniform_(-bound, bound, generator=generator)
    need(bool(torch.isfinite(extra).all() and (extra.abs().sum(1) > 0).all()), "invalid added directions")
    networks = {2: base}
    for rank in RANKS:
        net = copy.deepcopy(base)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net.location_projection = torch.nn.Linear(24, rank, bias=False)
            net.readout = torch.nn.Linear(8 * rank, 1)
            net.location_projection.weight.copy_(
                torch.cat((base.location_projection.weight, extra[: rank - 2]))
            )
            net.readout.weight.zero_()
            net.readout.weight.view(8, rank)[:, :2].copy_(base.readout.weight.view(8, 2))
            net.readout.bias.copy_(base.readout.bias)
        networks[rank] = net.eval()
    for rank, net in networks.items():
        need(
            sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
            == inner.PARAMS[task[0]] + 32 * (rank - 2),
            "unexpected network parameter count",
        )
    return networks


def initial_digest(net):
    sha = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        sha.update(name.encode())
        sha.update(value.detach().contiguous().numpy().tobytes())
    return sha.hexdigest()


def forward(net, x, g):
    """Independently assemble the shared network definition and geographic readout."""
    import torch

    with torch.no_grad():
        branches = net.branches(x, g)
        tokens = net.temporal(*branches) * g.block_valid.unsqueeze(-1)
        tokens = net.attention(tokens, g)
        values = net.readout(g.readout(net.location_projection(tokens)).flatten(1))[:, 0]
    need(values.shape == (len(x),) and bool(torch.isfinite(values).all()), "invalid replay forecast")
    return values.numpy()


def predict(net, x, geom):
    import numpy as np
    import torch

    return np.concatenate(
        [
            forward(net, torch.from_numpy(batch), geom.take(torch.zeros(len(batch), dtype=torch.long)))
            for batch in (x[:25], x[25:50], x[50:])
        ]
    )


def read_fit(root, ph, rank, task, sha):
    import numpy as np

    tag = raw.identity(task)
    folder = root / f"r{rank}" / "dev" / tag
    need({p.name for p in folder.iterdir()} == inner.FILES | {"done.json"}, "unexpected rank cell files")
    rec = inner.signed_json(folder / "done.json", sha)
    expected = dict(
        id=tag, rank=rank, protocol=ph, updates=368, params=inner.PARAMS[task[0]] + 32 * (rank - 2)
    )
    same(
        {k: v for k, v in rec.items() if k not in ("artifacts", "initial", "initial_error")},
        expected,
        "rank receipt binding differs",
    )
    need(
        raw.digest_ok(rec["initial"])
        and type(rec["initial_error"]) in (int, float)
        and 0 <= rec["initial_error"] <= 1e-5,
        "invalid initial receipt",
    )
    artifacts = rec["artifacts"]
    need(
        set(artifacts) == inner.FILES and all(raw.digest_ok(v) for v in artifacts.values()),
        "invalid artifacts",
    )
    payload = inner.signed_payload(folder / "inner.npz", artifacts["inner.npz"])
    specs = {
        "truth": ((65,), np.float32),
        "forecast": ((2, 65), np.float32),
        "epoch_mse": ((4,), np.float64),
    }
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        need(len(z.files) == len(specs) and set(z.files) == set(specs), "invalid inner array keys")
        arrays = {name: z[name] for name in specs}
    for name, (shape, dtype) in specs.items():
        v = arrays[name]
        need(v.shape == shape and v.dtype == dtype and np.isfinite(v).all(), f"invalid inner array {name}")
    need((arrays["epoch_mse"] >= 0).all(), "negative training MSE")
    return folder, rec, arrays


def checkpoint(net, path, sha):
    """Load the authenticated bytes into a fresh rank-specific template."""
    import torch

    state = torch.load(io.BytesIO(inner.signed_payload(path, sha)), map_location="cpu", weights_only=True)
    template = net.state_dict()
    need(isinstance(state, dict) and set(state) == set(template), "checkpoint fields differ")
    for name, value in state.items():
        t = template[name]
        need(
            isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and value.shape == t.shape
            and value.dtype == t.dtype
            and value.layout == t.layout
            and bool(torch.isfinite(value).all()),
            "invalid checkpoint tensor",
        )
    for name, value in net.named_buffers():
        need(torch.equal(state[name], value), "fixed checkpoint buffer differs")
    net.load_state_dict(state, strict=True)
    return audit.hash_lines(
        f"{name}:{raw.array_hash(value.detach().numpy())}\n" for name, value in sorted(state.items())
    )


def calibrations(root, previous, ph, ref):
    import torch

    for model in inner.MODELS:
        task = (model, 13, 12, 42)
        tag = raw.identity(task)
        old_dir, artifacts, _ = inner.receipt(previous, task, BASELINE["protocol"], ref["development"][tag])
        old = {}
        for epoch in inner.PRE:
            filename = f"pre{epoch:02d}.pt"
            old[filename], _ = inner.load_network(old_dir / filename, artifacts[filename], model)
        for group in (0, 1):
            folder = root / "checks" / str(group) / model
            for p in (folder.parent.parent, folder.parent, folder):
                need(p.is_dir() and not p.is_symlink(), "invalid calibration directory")
            files = {"pre01.pt", "pre04.pt"}
            need({p.name for p in folder.iterdir()} == files, "unexpected calibration files")
            receipt, _ = inner.seal(root, f"check_{group}_{model}")
            same(
                {k: v for k, v in receipt.items() if k != "states"},
                dict(id=tag, protocol=ph, epochs=list(inner.PRE), steps=368),
                "calibration receipt differs",
            )
            need(set(receipt["states"]) == files, "missing calibration state")
            for name in files:
                net, _ = inner.load_network(folder / name, receipt["states"][name], model)
                target = old[name].state_dict()
                need(
                    all(torch.equal(value, target[k]) for k, value in net.state_dict().items()),
                    "rank-two calibration tensors differ",
                )


def initialize(root, previous, ph, selection, ref, cmip, soda):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    raw.configure_threads()
    cg = compile_grid(torch.from_numpy(cmip.wet.copy()))
    sg = compile_grid(torch.from_numpy(soda.wet.copy()))
    _CTX = root, previous, ph, selection, ref, cmip, soda, cg, sg


def check_calibrations():
    root, previous, ph, _, ref, *_ = _CTX
    calibrations(root, previous, ph, ref)


def replay_job(job):
    import numpy as np

    root, previous, ph, selection, ref, cmip, soda, cg, sg = _CTX
    lead, season = job
    x, truth = inner.cell_inputs(soda, lead, season)
    maximum, rows = 0.0, []
    for seed in inner.SEEDS:
        first, members = initial_batch(cmip, ("A", lead, season, seed))
        g = cg.take(members)
        for model in inner.MODELS:
            task = (model, lead, season, seed)
            tag = raw.identity(task)
            _, _, prior = inner.receipt(previous, task, BASELINE["protocol"], ref["development"][tag])
            need(np.array_equal(prior["truth"], truth), "reference per-cell target differs")
            nets = initial_networks(task)
            baseline = forward(nets[2], first, g)
            for rank in RANKS:
                key = f"r{rank}/{tag}"
                folder, rec, arrays = read_fit(root, ph, rank, task, selection["development"][key])
                net = nets[rank]
                same(initial_digest(net), rec["initial"], "matched initial state differs")
                error = inner.near(
                    forward(net, first, g), baseline, 1e-5, "matched initial forecast differs"
                )
                need(abs(error - rec["initial_error"]) <= 1e-6, "initial forecast receipt differs")
                need(np.array_equal(arrays["truth"], truth), "rank per-cell target differs")
                states = []
                for pi, epoch in enumerate(inner.PRE):
                    name = f"pre{epoch:02d}.pt"
                    sha = rec["artifacts"][name]
                    states.append((sha, checkpoint(net, folder / name, sha)))
                    maximum = max(
                        maximum,
                        inner.near(
                            predict(net, x, sg),
                            arrays["forecast"][pi],
                            inner.TOL,
                            "inner rank forecast differs",
                        ),
                    )
                rows.append((key, states))
    return maximum, rows


def replay(root, previous, data, workers=1, repo=REPO):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight review workers")
    root, previous, data = map(Path, (root, previous, data))
    a, b, d = (p.resolve() for p in (root, previous, data))
    need(
        a != b
        and a.parent == b.parent
        and all(d != p and d not in p.parents and p not in d.parents for p in (a, b)),
        "overlapping run or data paths",
    )
    checker, checker_sha = Path(__file__).resolve(), audit.hash_file(Path(__file__).resolve())
    ph, sh, selection, old_protocol, ref = attest(root, previous, repo)
    raw.check_tree(previous, "dev")
    for rank in RANKS:
        top = root / f"r{rank}"
        need(top.is_dir() and not top.is_symlink(), "invalid rank directory")
        raw.check_tree(top, "dev")
    fit, val = set(), set()
    for lead, season in JOBS:
        _, months = inner.calendar(lead, season)
        fit.update(months[:50].ravel())
        val.update(months[50:].ravel())
    last_fit_target_month = 24 + 12 * 51 + 11 + 2
    need(
        fit == set(range(24, 647))
        and val == set(range(684, 887))
        and min(val) - last_fit_target_month - 1 == 34,
        "inner calendar isolation differs",
    )
    cmip, soda = sources(data, old_protocol, ref, repo)
    args = (root, previous, ph, selection, ref, cmip, soda)
    maximum, cells, files, states = 0.0, set(), set(), set()

    def consume(results):
        nonlocal maximum
        for error, rows in results:
            maximum = max(maximum, error)
            for key, entries in rows:
                need(
                    key in MODELS and key not in cells and len(entries) == len(inner.PRE),
                    "duplicate or invalid cell",
                )
                cells.add(key)
                for file_sha, tensor_sha in entries:
                    need(file_sha not in files and tensor_sha not in states, "duplicate checkpoint weights")
                    files.add(file_sha)
                    states.add(tensor_sha)
            if len(cells) % 720 == 0:
                print(f"Reviewed {len(cells)}/{len(MODELS)} cells, max_abs={maximum:.9g}", flush=True)

    if workers == 1:
        initialize(*args)
        check_calibrations()
        consume(map(replay_job, JOBS))
    else:
        # Slurm is Linux; fork shares authenticated read-only arrays before any parent Torch calculation.
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize,
            initargs=args,
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            pool.submit(check_calibrations).result()
            consume(pool.map(replay_job, JOBS, chunksize=1))
    need(cells == MODELS and len(files) == len(states) == 15840, "inner replay coverage differs")
    same(attest(root, previous, repo)[:2], (ph, sh), "sealed review inputs changed")
    need(audit.hash_file(checker) == checker_sha, "checker source changed")
    return dict(
        version=1,
        protocol=ph,
        selection=sh,
        checker=checker_sha,
        models=len(cells),
        states=len(states),
        predictions=65 * len(states),
        max_abs=maximum,
    )


def main(argv=None):
    from ocean_cell import contract as base
    from scripts.cell_batch import resources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args(argv)
    try:
        resources(args.workers, os.environ)
        report = replay(args.root, args.previous, args.data, args.workers)
        sha = base.seal(args.root, "inner_review", report)
        same(inner.seal(args.root, "inner_review"), (report, sha), "review seal differs")
        print(
            f"inner PASS models={report['models']} states={report['states']} predictions={report['predictions']} "
            f"max_abs={report['max_abs']:.9g} review_sha256={sha}"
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
        print(f"inner FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
