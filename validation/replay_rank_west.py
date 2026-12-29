"""Independent replay of the three frozen western-region state measurements."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

from validation import replay_rank_outer as outer


old, inner, raw, audit = outer.old, outer.inner, outer.raw, outer.audit
rank_inner = outer.rank_inner
need, same = outer.need, outer.same
TOL = 1e-5
_CTX = None


def spatial_weights(source, geometry):
    """Rebuild exact native-area G, then its nonzero balanced western contrast q."""
    import numpy as np

    lat = np.asarray(source.lat, dtype=np.float64)[:, None]
    lon = np.asarray(source.lon, dtype=np.float64)[None, :] % 360
    wet = source.wet[0].all(axis=0)
    need(np.array_equal(wet, geometry.common[0].numpy()), "compiled common wet mask differs")
    area = np.broadcast_to(np.cos(np.deg2rad(lat)), wet.shape) * wet
    index = geometry.block_index.numpy()
    membership = geometry.region_membership.numpy()
    west = wet & (abs(lat) <= 5) & (lon >= 120) & (lon <= 150)
    east = wet & (abs(lat) <= 5) & (lon >= 155) & (lon <= 185)
    support = west | east
    need(
        np.all(membership[0][support]) and not membership[1:, support].any(),
        "western contrast overlaps another region",
    )
    aw, ae = area[west].sum(), area[east].sum()
    need(aw > 0 and ae > 0, "empty western contrast side")
    native = west.astype(np.float64) / aw - east.astype(np.float64) / ae
    native /= np.sqrt(np.sum(area * native**2) / (aw + ae))
    need(
        abs(np.sum(area * native)) < 1e-12 and abs(np.sum(area * native**2) / (aw + ae) - 1) < 1e-12,
        "western native area normalization differs",
    )
    barea = np.bincount(index, weights=area.ravel(), minlength=302)
    overlap = np.stack(
        [np.bincount(index, weights=(area * region).ravel(), minlength=302) for region in membership]
    )
    inner.near(barea, geometry.block_area[0].double().numpy(), 1e-5, "compiled block areas differ")
    inner.near(
        overlap, geometry.region_block_area[0].double().numpy(), 1e-5, "compiled overlap areas differ"
    )
    totals = overlap.sum(axis=1, keepdims=True)
    g = np.divide(overlap, totals, out=np.zeros_like(overlap), where=totals > 0)
    numerator = np.bincount(index, weights=(native * area).ravel(), minlength=302)
    d = np.divide(numerator, barea, out=np.zeros_like(barea), where=barea > 0)
    q = g[0] * d
    need(np.max(np.abs(g @ d)) <= 1e-6 and float(q @ d) > 0, "invalid western spatial contrast")
    compiled = geometry.region_block_area[0].double().numpy()
    sums = compiled.sum(axis=1, keepdims=True)
    compiled = np.divide(compiled, sums, out=np.zeros_like(compiled), where=sums > 0)
    need(
        np.max(np.abs(compiled @ d)) <= 1e-6 and float((compiled[0] * d) @ d) > 0,
        "western contrast fails actual compiled readout",
    )
    return g, q


def representations(net, rank, x, geom, spatial, split):
    """Read actual normal forecasts and two double-precision moments of attention states."""
    import numpy as np
    import torch

    need(
        split in ("fit", "val") and len(x) == (70 if split == "fit" else 23) and not net.training,
        "unexpected representation batch or training mode",
    )
    g, q = spatial
    m, _, _ = outer.readout_matrix(net, rank)
    cache, rows = {}, []
    with torch.no_grad():
        for start in range(0, len(x), 32):
            values = torch.from_numpy(x[start : start + 32])
            geometry = old.masks_for(geom, len(values), cache)
            pair = net.branches(values, geometry)
            tokens = net.attention(net.temporal(*pair) * geometry.block_valid.unsqueeze(-1), geometry)
            f = (
                net.readout(geometry.readout(net.location_projection(tokens)).flatten(1))[:, 0]
                .double()
                .numpy()
            )
            state = tokens.double().numpy()
            reconstructed = np.einsum("nrc,rc->n", g @ state, m) + float(net.readout.bias.item())
            inner.near(f, reconstructed, TOL, "effective full forecast differs")
            western = state @ m[0]
            rows.append(np.column_stack((f, western @ g[0], western @ q)))
    output = np.concatenate(rows)
    need(output.shape == (len(x), 3) and np.isfinite(output).all(), "invalid state measurements")
    return output


def attest(root, previous):
    context = outer.attest(root, previous, outer.REPO)
    doc, sha = inner.seal(root, "outer_review")
    expected = dict(
        version=1,
        forecasts=context.binding["forecasts"],
        checker=context.binding["checker_code"]["validation/replay_rank_outer.py"],
        checker_code=context.binding["checker_code"],
        cells=3960,
        states=11880,
    )
    same(
        {k: v for k, v in doc.items() if k not in ("max_abs", "max_projection_rel", "max_checks")},
        expected,
        "main outer review binding differs",
    )
    need(
        type(doc["max_abs"]) in (int, float)
        and 0 <= doc["max_abs"] <= old.TOL
        and type(doc["max_projection_rel"]) in (int, float)
        and 0 <= doc["max_projection_rel"] <= old.PROJECTION_REL_TOL
        and len(doc["max_checks"]) == 3
        and all(
            type(v) in (int, float) and 0 <= v <= t for v, t in zip(doc["max_checks"], outer.CHECK_TOLS)
        ),
        "main outer review tolerance exceeded",
    )
    return context, sha


def verify_arrays(arrays, split):
    import numpy as np

    need(split in ("fit", "val") and set(arrays) == {"x", "truth"}, "unexpected representation array set")
    n = 70 if split == "fit" else 23
    for name, shape in (("x", (3, 3, 5, n, 3, 12, 22)), ("truth", (n, 12, 22))):
        value = arrays[name]
        need(
            isinstance(value, np.ndarray)
            and value.shape == shape
            and value.dtype == np.float64
            and np.isfinite(value).all(),
            f"invalid representation array {name}",
        )


def initialize(root, previous, context, source, split):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    old.configure_environment()
    raw.configure_threads()
    geometry = compile_grid(torch.from_numpy(source.wet.copy()))
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker thread count differs")
    spatial = spatial_weights(source, geometry)
    for name in (f"{split}_fields", f"{split}_labels", "wet", "lat", "lon"):
        getattr(source, name).setflags(write=False)
    _CTX = SimpleNamespace(
        root=root,
        previous=previous,
        context=context,
        source=source,
        geometry=geometry,
        spatial=spatial,
        split=split,
    )


def replay_task(ctx, task, x, truth):
    import numpy as np

    tag = raw.identity(task)
    folder, sha, rec = outer.receipt(ctx.root, ctx.context, task)
    paths = {folder / "done.json": sha}
    weights, values, states = rec["weights"], [], []
    filename = f"pre{rec['epoch']:02d}.pt"
    networks = rank_inner.initial_networks(task)
    prior = ctx.context.previous.frozen[tag]
    trained, artifacts, _ = inner.receipt(
        ctx.previous, task, rank_inner.BASELINE["protocol"], prior["origin"]
    )
    same(artifacts[filename], weights[0], "reference selected checkpoint differs")
    paths[trained / "done.json"] = prior["origin"]
    paths[trained / "inner.npz"] = artifacts["inner.npz"]
    for i, rank in enumerate(outer.RANKS):
        net = networks[rank]
        if rank != 2:
            selected = ctx.context.selection["development"][f"r{rank}/{tag}"]
            trained, train_rec, _ = rank_inner.read_fit(
                ctx.root, ctx.context.control["protocol"], rank, task, selected
            )
            same(
                rank_inner.initial_digest(net), train_rec["initial"], "rank matched initialization differs"
            )
            same(train_rec["artifacts"][filename], weights[i], "rank selected checkpoint differs")
            paths[trained / "done.json"] = selected
            paths[trained / "inner.npz"] = train_rec["artifacts"]["inner.npz"]
        path = trained / filename
        states.append(rank_inner.checkpoint(net, path, weights[i]))
        paths[path] = weights[i]
        values.append(representations(net, rank, x, ctx.geometry, ctx.spatial, ctx.split))
    measured = np.stack(values)
    error = 0.0
    if ctx.split == "val":
        path = folder / "predictions.npz"
        archived = old.signed_arrays(path, rec["predictions"], outer.ARRAYS)
        need(np.array_equal(archived["truth"], truth), "main outer target differs")
        error = inner.near(measured[:, :, 0], archived["forecast"], TOL, "main outer forecast differs")
        paths[path] = rec["predictions"]
    return tag, measured, weights, states, paths, error


def replay_job(job):
    ctx = _CTX
    _, season, lead = job
    x, truth = old.cell_inputs(ctx.source, lead, season, ctx.split)
    rows = []
    for task in old.job_tasks(job):
        try:
            rows.append(replay_task(ctx, task, x, truth))
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            raise ValueError(f"{raw.identity(task)}: {exc}") from exc
    return job, truth, rows


def replay(root, previous, data, workers, split, arrays):
    """Verify one registered period against archived F/W/z and return its maximum difference."""
    old.configure_environment()
    import numpy as np

    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    verify_arrays(arrays, split)
    root, previous, data = map(Path, (root, previous, data))
    a, b, c = (p.resolve() for p in (root, previous, data))
    need(
        a != b
        and a.parent == b.parent
        and all(c != p and c not in p.parents and p not in c.parents for p in (a, b)),
        "overlapping run or source paths",
    )
    context, rh = attest(root, previous)
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    outer.check_calendar()
    full = old.checked_source(data, context.protocol, outer.REPO)
    names = (f"{split}_fields", f"{split}_labels", "wet", "lat", "lon")
    source = SimpleNamespace(**{name: getattr(full, name) for name in names})
    del full
    cells, weights, states = set(), set(), set()
    verified = {}
    maximum = 0.0

    def consume(results):
        nonlocal maximum
        for expected, (job, truth, rows) in zip(old.JOBS, results):
            same(job, expected, "worker calendar differs")
            same(
                [r[0] for r in rows],
                [raw.identity(t) for t in old.job_tasks(job)],
                "worker model coverage differs",
            )
            seed, season, lead = job
            need(
                np.array_equal(truth, arrays["truth"][:, season - 1, lead - 2]),
                "representation target differs",
            )
            for model, (tag, measured, sha, tensors, paths, error) in zip(old.MODELS, rows):
                need(
                    tag not in cells and tag in old.IDENTITIES and len(sha) == len(tensors) == 3,
                    "duplicate or invalid representation cell",
                )
                cells.add(tag)
                indices = (
                    slice(None),
                    old.MODELS.index(model),
                    old.SEEDS.index(seed),
                    slice(None),
                    slice(None),
                    season - 1,
                    lead - 2,
                )
                maximum = max(
                    maximum,
                    error,
                    inner.near(
                        measured, arrays["x"][indices], TOL, f"{tag}: archived state measurements differ"
                    ),
                )
                for weight, tensor in zip(sha, tensors):
                    need(
                        raw.digest_ok(weight)
                        and raw.digest_ok(tensor)
                        and weight not in weights
                        and tensor not in states,
                        "duplicate or invalid checkpoint",
                    )
                    weights.add(weight)
                    states.add(tensor)
                need(not (set(paths) & set(verified)), "duplicate artifact paths")
                verified.update(paths)
            if len(cells) % 360 == 0:
                print(f"Western {split} replay {len(cells)}/3960; max_abs={maximum:.9g}", flush=True)

    args = root, previous, context, source, split
    if workers == 1:
        initialize(*args)
        consume(map(replay_job, old.JOBS))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize,
            initargs=args,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            consume(pool.map(replay_job, old.JOBS, chunksize=1))
    need(
        cells == old.IDENTITIES and len(weights) == len(states) == len(old.IDENTITIES) * len(outer.RANKS),
        "representation coverage differs",
    )
    for path, sha in verified.items():
        audit.signed(path, sha)
    end, end_rh = attest(root, previous)
    same((end.binding, end_rh), (context.binding, rh), "main outer inputs or review changed during replay")
    audit.signed(checker, checker_sha)
    return float(maximum)
