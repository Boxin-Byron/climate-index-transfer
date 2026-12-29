"""Independently replay and attribute the locked fifth-round R4 input drift."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

from validation import check_rank_offsets as offsets


outer, old, inner, raw, audit = offsets.outer, offsets.old, offsets.inner, offsets.raw, offsets.audit
rank_inner = offsets.rank_inner
need, same = offsets.need, offsets.same
REPO = offsets.REPO
REFERENCE = "6d116a162f04f88a42f1f680e1b07ced428f931735760249fdb82bdbb87097c4"
MODELS, SEEDS = old.MODELS, old.SEEDS
RANK, RANK_INDEX = 4, 1
TOL = 1e-5
ROWS = 546
BANDS = ((2, 6), (7, 12), (13, 23), (2, 23), (2, 13), (12, 23), (19, 23))
FACTORS = ("mean", "pattern", "flanks", "outside", "variability")
TRANSITIONS = (
    ("early-middle", slice(0, 50), slice(50, 65), slice(0, 50), slice(50, 65)),
    ("middle-late", slice(50, 65), slice(65, 88), slice(65, 80), slice(80, 103)),
)
SHAPES = dict(pred=(3, 5, 16, 103, 12, 22), truth=(88, 12, 22))
SOURCES = (
    "ocean_shift/DIAGNOSIS.md",
    "ocean_shift/__init__.py",
    "ocean_shift/profile.py",
    "ocean_shift/drift.py",
    "ocean_rank/offsets.py",
    "ocean_rank/evaluate.py",
)
DEPENDENCIES = (
    "validation/check_shift_profile.py",
    "validation/check_rank_offsets.py",
    *offsets.DEPENDENCIES,
)
_CTX = None


def attest_reference(reference, previous):
    context, origin_sha = offsets.attest(reference, previous)
    doc, sha = inner.seal(reference, "offsets")
    review, ticket = inner.seal(reference, "offsets_review")
    same(ticket, REFERENCE, "different signed offset review")
    same(
        review,
        dict(
            version=1,
            offsets=sha,
            checker=audit.hash_file(REPO / "validation/check_rank_offsets.py"),
            states=11880,
            max_abs=review["max_abs"],
            rows=offsets.ROWS,
            dependencies={name: audit.hash_file(REPO / name) for name in offsets.DEPENDENCIES},
        ),
        "offset review binding differs",
    )
    need(
        type(review["max_abs"]) in (int, float) and 0 <= review["max_abs"] <= TOL,
        "offset review replay tolerance exceeded",
    )
    same(
        doc,
        dict(
            version=1,
            origin_review=origin_sha,
            code={name: audit.hash_file(REPO / name) for name in offsets.SOURCES},
            archive=doc["archive"],
            table=doc["table"],
            rows=offsets.ROWS,
        ),
        "offset seal binding differs",
    )
    return context, doc, sha


def attest_profile(root):
    from validation import check_shift_profile as profile

    _, sha, payloads = profile.read_profile(root)
    review, ticket = inner.seal(root, "profile_review")
    actual_rows = {name: len(payload.splitlines()) - 1 for name, payload in payloads.items()}
    same(
        actual_rows,
        {"support.csv": 4, "fields.csv": 10560, "alignment.csv": 144},
        "profile table coverage differs",
    )
    same(
        review,
        dict(
            version=1,
            profile=sha,
            checker=audit.hash_file(REPO / "validation/check_shift_profile.py"),
            rows=actual_rows,
        ),
        "profile review binding differs",
    )
    return ticket


def read_drift(root, profile_ticket):
    doc, sha = inner.seal(root, "drift")
    same(
        doc,
        dict(
            version=1,
            profile_review=profile_ticket,
            reference=REFERENCE,
            code={name: audit.hash_file(REPO / name) for name in SOURCES},
            archive=doc["archive"],
            table=doc["table"],
            rows=ROWS,
        ),
        "drift seal binding differs",
    )
    arrays = old.signed_arrays(root / "drift.npz", doc["archive"], SHAPES)
    payload = inner.signed_payload(root / "drift.csv", doc["table"])
    return doc, sha, arrays, payload


def displacement(early, late, wet, lat, lon):
    """Partition the actual frame/channel mean change on the native wet cells."""
    import numpy as np

    need(
        early.shape[1:] == late.shape[1:] == (3, 2, 24, 72)
        and early.dtype == late.dtype == np.float32
        and wet.shape == (1, 2, 24, 72)
        and wet.dtype == np.bool_
        and lat.shape == (24,)
        and lon.shape == (72,),
        "invalid source coordinates or field shapes",
    )
    active = wet[0]
    lat = np.abs(lat.astype(np.float64))[:, None]
    lon = lon.astype(np.float64)[None, :] % 360
    pacific = (lon >= 120) & (lon <= 280)
    equator = (lat <= 5) & pacific
    flanks = (lat > 5) & (lat <= 20) & pacific
    outside = ~(equator | flanks)
    area = np.cos(np.deg2rad(lat))
    delta = (late.astype(np.float64).mean(axis=0) - early.astype(np.float64).mean(axis=0)) * active
    support = active & equator
    weight = area * support
    denominator = weight.sum(axis=(-2, -1))
    need((denominator > 0).all(), "empty equatorial support")
    level = (delta * weight).sum(axis=(-2, -1)) / denominator
    uniform = level[..., None, None] * support
    maps = np.stack(
        (
            uniform,
            delta * support - uniform,
            delta * (active & flanks),
            delta * (active & outside),
        )
    )
    need(
        np.isfinite(maps).all()
        and np.allclose(maps.sum(axis=0), delta, rtol=1e-12, atol=1e-12)
        and np.allclose((maps[1] * weight).sum(axis=(-2, -1)) / denominator, 0, atol=1e-12),
        "input drift maps do not close",
    )
    return maps


def scenarios(x, source):
    """For each coalition construct both distributions at the same selected mean maps."""
    import numpy as np

    result = np.empty((16, 103, 3, 2, 24, 72), dtype=np.float32)
    need(x.shape == (88, 3, 2, 24, 72), "incorrect concatenated calendar")
    for _, before, after, left, right in TRANSITIONS:
        first, second = x[before], x[after]
        maps = displacement(first, second, source.wet, source.lat, source.lon)
        first = np.where(source.wet[0], first.astype(np.float64), 0)
        second = np.where(source.wet[0], second.astype(np.float64), 0)
        for code in range(16):
            included = [i for i in range(4) if code & (1 << i)]
            excluded = [i for i in range(4) if not code & (1 << i)]
            result[code, left] = first + maps[included].sum(axis=0)
            result[code, right] = second - maps[excluded].sum(axis=0)
    need(np.isfinite(result).all(), "nonfinite counterfactual inputs")
    return result


def predictions(net, inputs, geom):
    import numpy as np
    import torch

    need(not net.training and inputs.shape == (16, 103, 3, 2, 24, 72), "unexpected inference inputs")
    output = np.empty((16, 103), dtype=np.float64)
    cache = {}
    for code in range(16):
        for _, _, _, left, right in TRANSITIONS:
            for span in (left, right):
                for start in range(span.start, span.stop, 32):
                    end = min(start + 32, span.stop)
                    batch = torch.from_numpy(inputs[code, start:end])
                    geometry = old.masks_for(geom, len(batch), cache)
                    output[code, start:end] = rank_inner.forward(net, batch, geometry)
    need(np.isfinite(output).all(), "nonfinite replay forecast")
    return output


def endpoints(values):
    """Return both copies of the middle normal forecast so neither can be omitted."""
    return values[0, :50], values[15, 50:65], values[0, 65:80], values[15, 80:]


def check_endpoints(values, expected):
    original = (expected[:50], expected[50:65], expected[50:65], expected[65:])
    return max(
        inner.near(measured, signed, TOL, "normal R4 forecast differs")
        for measured, signed in zip(endpoints(values), original)
    )


def replay_task(ctx, task, inputs, truth):
    import numpy as np

    tag = raw.identity(task)
    folder, outer_sha, rec = outer.receipt(ctx.reference, ctx.context, task)
    outer_values = old.signed_arrays(folder / "predictions.npz", rec["predictions"], outer.ARRAYS)
    selected = ctx.context.selection["development"][f"r{RANK}/{tag}"]
    trained, fit, saved = rank_inner.read_fit(
        ctx.reference, ctx.context.control["protocol"], RANK, task, selected
    )
    need(
        np.array_equal(saved["truth"], truth[:65]) and np.array_equal(outer_values["truth"], truth[65:]),
        "signed R4 target differs from source",
    )
    net = rank_inner.initial_networks(task)[RANK]
    same(rank_inner.initial_digest(net), fit["initial"], "matched initialization differs")
    filename = f"pre{rec['epoch']:02d}.pt"
    weight = rec["weights"][RANK_INDEX]
    same(fit["artifacts"][filename], weight, "selected R4 checkpoint differs")
    state = rank_inner.checkpoint(net, trained / filename, weight)
    epoch = inner.PRE.index(rec["epoch"])
    signed = np.concatenate((saved["forecast"][epoch], outer_values["forecast"][RANK_INDEX]))
    value = predictions(net, inputs, ctx.geometry)
    error = check_endpoints(value, signed)
    paths = {
        folder / "done.json": outer_sha,
        folder / "predictions.npz": rec["predictions"],
        trained / "done.json": selected,
        trained / filename: weight,
        trained / "inner.npz": fit["artifacts"]["inner.npz"],
    }
    return tag, value, signed, weight, state, paths, error


def initialize(reference, context, source):
    global _CTX
    import torch
    from ocean_geo.grid import compile_grid

    old.configure_environment()
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker thread count differs")
    geometry = compile_grid(torch.from_numpy(source.wet.copy()))
    for name in ("fit_fields", "fit_labels", "val_fields", "val_labels", "wet", "lat", "lon"):
        getattr(source, name).setflags(write=False)
    _CTX = SimpleNamespace(reference=reference, context=context, source=source, geometry=geometry)


def replay_job(job):
    ctx = _CTX
    _, season, lead = job
    x, y = offsets.cell_inputs(ctx.source, season, lead)
    inputs = scenarios(x, ctx.source)
    rows = []
    for task in old.job_tasks(job):
        try:
            rows.append(replay_task(ctx, task, inputs, y))
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            raise ValueError(f"{raw.identity(task)}: {exc}") from exc
    return job, y, rows


def replay(reference, context, source, arrays, prior, workers):
    import numpy as np

    maximum, cells, weights, states, verified = 0.0, set(), set(), set(), {}

    def consume(results):
        nonlocal maximum
        for expected, (job, truth, rows) in zip(old.JOBS, results):
            same(job, expected, "worker calendar differs")
            same(
                [r[0] for r in rows],
                [raw.identity(t) for t in old.job_tasks(job)],
                "worker architecture coverage differs",
            )
            seed, season, lead = job
            j, s, l = SEEDS.index(seed), season - 1, lead - 2
            need(
                np.array_equal(truth, arrays["truth"][:, s, l])
                and np.array_equal(truth, prior["truth"][:, s, l]),
                "drift or previous offset archive target differs",
            )
            for m, (tag, value, signed, weight, state, paths, error) in enumerate(rows):
                need(tag in old.IDENTITIES and tag not in cells, "duplicate or invalid reviewed cell")
                cells.add(tag)
                need(
                    raw.digest_ok(weight)
                    and raw.digest_ok(state)
                    and weight not in weights
                    and state not in states,
                    "duplicate or invalid R4 checkpoint",
                )
                weights.add(weight)
                states.add(state)
                need(
                    np.array_equal(signed, prior["pred"][RANK_INDEX, m, j, 3, :, s, l]),
                    "normal forecast differs from independently signed offsets",
                )
                archived = arrays["pred"][m, j, :, :, s, l]
                maximum = max(
                    maximum,
                    error,
                    check_endpoints(archived, signed),
                    inner.near(archived, value, TOL, "archived drift forecasts differ"),
                )
                need(not (set(paths) & set(verified)), "duplicate selected artifact paths")
                verified.update(paths)
            if len(cells) % 360 == 0:
                print(f"drift replay {len(cells)}/3960 cells; max_abs={maximum:.9g}", flush=True)

    args = reference, context, source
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
        cells == old.IDENTITIES and len(weights) == len(states) == len(cells),
        "drift replay coverage differs",
    )
    for path, digest in verified.items():
        audit.signed(path, digest)
    return float(maximum), len(states)


def allocation(values):
    """Average marginal contributions along all 120 orders of the five switches."""
    import numpy as np

    need(values.shape[0] == 32 and np.isfinite(values).all(), "invalid five-factor game")
    contributions = np.zeros((5, *values.shape[1:]), dtype=np.float64)
    for order in permutations(range(5)):
        subset = 0
        for factor in order:
            enlarged = subset | (1 << factor)
            contributions[factor] += values[enlarged] - values[subset]
            subset = enlarged
    contributions /= 120
    need(
        np.max(np.abs(contributions.sum(axis=0) - (values[-1] - values[0]))) <= 1e-10,
        "five-factor allocation does not close",
    )
    return contributions


def tables(arrays, months):
    import numpy as np

    need(
        set(arrays) == set(SHAPES)
        and all(
            arrays[k].shape == shape and arrays[k].dtype == np.float64 and np.isfinite(arrays[k]).all()
            for k, shape in SHAPES.items()
        ),
        "invalid drift table arrays",
    )
    truth = arrays["truth"]
    need(np.all(truth == truth[..., :1]), "invalid truth grid")
    need(
        months.shape == (12, 22) and np.all(np.sort(months, axis=0) == np.arange(1, 13)[:, None]),
        "invalid input-end-month grid",
    )
    ensemble = arrays["pred"].mean(axis=1)
    leads = np.asarray(old.LEADS)
    rows = []
    for transition, before, after, left, right in TRANSITIONS:
        early = ensemble[:, :, left].mean(axis=2)
        late = ensemble[:, :, right].mean(axis=2)
        values = np.concatenate((early, late), axis=1).swapaxes(0, 1)
        contributions = allocation(values)
        target = truth[after].mean(axis=0) - truth[before].mean(axis=0)
        change = values[-1] - values[0]
        for m, model in enumerate(MODELS):
            fields = dict(
                before=values[0, m],
                after=values[-1, m],
                forecast_change=change[m],
                target_change=target,
                bias_change=change[m] - target,
                **dict(zip(FACTORS, contributions[:, m])),
                **dict(zip((factor + "_abs" for factor in FACTORS), np.abs(contributions[:, m]))),
            )
            for lo, hi in BANDS:
                band = (leads >= lo) & (leads <= hi)
                for month in range(13):
                    cells = np.broadcast_to(band, months.shape) & ((months == month) if month else True)
                    count = int(cells.sum())
                    need(count == (hi - lo + 1) * (1 if month else 12), "drift table cell coverage differs")
                    rows.append(
                        dict(
                            transition=transition,
                            model=model,
                            band=f"{lo}-{hi}",
                            month=month,
                            n_cells=count,
                            **{name: float(value[cells].mean()) for name, value in fields.items()},
                        )
                    )
    need(len(rows) == ROWS, "drift table row coverage differs")
    return rows


def run(root, previous, reference, data, workers):
    old.configure_environment()
    from validation import check_geo_scores as geo

    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    root, previous, reference, data = map(Path, (root, previous, reference, data))
    resolved = [p.resolve() for p in (root, previous, reference, data)]
    need(
        all(p.is_dir() and not p.is_symlink() for p in (root, previous, reference, data))
        and resolved[1].parent == resolved[2].parent
        and all(a != b and a not in b.parents and b not in a.parents for a, b in combinations(resolved, 2)),
        "overlapping or invalid source paths",
    )
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    dependencies = {name: audit.hash_file(REPO / name) for name in DEPENDENCIES}
    profile_ticket = attest_profile(root)
    context, old_doc, old_sha = attest_reference(reference, previous)
    prior = old.signed_arrays(reference / "offsets.npz", old_doc["archive"], offsets.SHAPES)
    audit.signed(reference / "offsets.csv", old_doc["table"])
    doc, sha, arrays, payload = read_drift(root, profile_ticket)
    months = offsets.verify_calendar(
        inner.signed_payload(REPO / offsets.CALENDAR, dependencies[offsets.CALENDAR])
    )
    source = old.checked_source(data, context.protocol, REPO)
    maximum, states = replay(reference, context, source, arrays, prior, workers)
    need(states == 3960, "incorrect R4 state coverage")
    geo.check_table(payload, tables(arrays, months), "drift")
    end, end_doc, end_sha = attest_reference(reference, previous)
    same((end.binding, end_doc, end_sha), (context.binding, old_doc, old_sha), "previous evidence changed")
    same(attest_profile(root), profile_ticket, "profile evidence changed")
    same(inner.seal(root, "drift"), (doc, sha), "drift seal changed")
    for path, expected in (
        (root / "drift.npz", doc["archive"]),
        (root / "drift.csv", doc["table"]),
        (reference / "offsets.npz", old_doc["archive"]),
        (reference / "offsets.csv", old_doc["table"]),
    ):
        audit.signed(path, expected)
    for name, digest in {**doc["code"], **dependencies}.items():
        audit.signed(REPO / name, digest)
    audit.signed(checker, checker_sha)
    review = dict(
        version=1,
        drift=sha,
        checker=checker_sha,
        states=states,
        rows=ROWS,
        max_abs=maximum,
        dependencies=dependencies,
    )
    digest = old.write_seal(root, "drift_review", review)
    print(
        f"drift PASS states={states} rows={ROWS} max_abs={maximum:.9g} review_sha256={digest}", flush=True
    )
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args(argv)
    try:
        old.resource_check(args.workers)
        run(args.root, args.previous, args.reference, args.data, args.workers)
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
        print(f"drift review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
