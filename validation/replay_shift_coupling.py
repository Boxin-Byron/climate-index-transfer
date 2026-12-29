"""Independently replay frozen four-arm coupling and held-member diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

from validation import replay_shift_forecasts as replay


fit, old, inner, raw, audit = replay.fit, replay.old, replay.inner, replay.raw, replay.audit
rank_inner, need, same = replay.rank_inner, replay.need, replay.same
REPO, TOL, ARMS = replay.REPO, replay.TOL, replay.ARMS
SCORE_TICKET = "a5e5e0cf39a1152b4aa7d09706b314b400672cd750b40c397c6940ae118eb0e0"
CHECKER = "validation/replay_shift_coupling.py"
SOURCES = (
    "ocean_shift/COUPLING.md",
    "ocean_shift/coupling.py",
    "ocean_shift/coupling_stats.py",
    "ocean_shift/SENSITIVITY.md",
    "ocean_shift/uncertainty.py",
)
DEPENDENCIES = tuple(
    sorted(
        set(
            (
                "validation/check_shift_coupling.py",
                "validation/check_shift_uncertainty.py",
                "validation/check_shift_scores.py",
                "validation/check_shift_mechanism.py",
                "validation/replay_shift_forecasts.py",
                *replay.DEPENDENCIES,
            )
        )
    )
)
SHAPES = dict(
    joint=(3, 4, 5, 88, 12, 22),
    k=(3, 4, 5, 88, 12, 22),
    exchange=(3, 4, 5, 38, 12, 22),
    corners=(3, 4, 5, 2, 4, 23, 12, 22),
    held=(3, 4, 5, 3, 139, 12, 6),
)
ROWS = dict(coupling_skill=144, coupling_members=84, coupling_drift=48, coupling_physics=48)
STATES = 20160
_CTX = None


def attest(root, previous, reference):
    from validation import check_shift_uncertainty as uncertainty, check_shift_scores as scores

    need(set(scores.DEPENDENCIES) <= set(DEPENDENCIES), "untracked score review dependency")
    report_inputs, ticket = uncertainty.score_evidence(root, scores)
    same(ticket, SCORE_TICKET, "different independently signed main score review")
    context = replay.attest(root, previous, reference)
    evidence, inputs = scores.input_seals(root, context, reference)
    same(inputs, report_inputs, "main score inputs differ")
    doc, sha = inner.seal(root, "coupling")
    same(
        doc,
        dict(
            version=1,
            score_review=ticket,
            code=replay.hashes((*SOURCES, *scores.SOURCE_FILES)),
            archive=doc["archive"],
            rows=ROWS,
            files={name + ".csv": doc["files"][name + ".csv"] for name in ROWS},
            states=STATES,
        ),
        "coupling manifest differs",
    )
    probe = old.signed_arrays(root / "coupling.npz", doc["archive"], SHAPES)
    payloads = {
        name: inner.signed_payload(root / (name + ".csv"), doc["files"][name + ".csv"]) for name in ROWS
    }
    return SimpleNamespace(
        context=context,
        evidence=evidence,
        inputs=inputs,
        score=ticket,
        doc=doc,
        sha=sha,
        probe=probe,
        payloads=payloads,
    )


def components(x, source):
    """Independently form M, D, stationary exterior U and T without a taper."""
    import numpy as np

    m, d = replay.split(x, source)
    lat = np.abs(source.lat[:, None])
    lon = source.lon[None, :] % 360
    outside = ~((lat <= 5) & (lon >= 120) & (lon <= 280))
    support = outside & source.wet[0]
    mean = d.mean(axis=1, dtype=np.float64).astype(np.float32)
    u = np.broadcast_to(np.where(support, mean, 0.0)[:, None], d.shape)
    t = d - u
    need(not np.any(u[..., ~support]), "stationary component leaks beyond wet exterior")
    return m, d, u, t


def coupled(net, fields, geometry, members=None):
    m, d, _, t = fields

    def f(x):
        return replay.predict(net, x, geometry, False, members)

    return f(d) + f(m + t) - f(t)


def corner_inputs(x, u, source, patterns):
    """All four sign combinations at X and X-U alter only wet T300a."""
    import numpy as np

    heat, tilt = patterns
    result = []
    for base in (x, x - u):
        rows = []
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            changed = base.copy()
            changed[:, :, 1] += (0.2 * (a * heat + b * tilt)).astype(np.float32)
            need(
                np.array_equal(changed[:, :, 0], base[:, :, 0])
                and np.array_equal(changed[:, :, 1, ~source.wet[0, 1]], base[:, :, 1, ~source.wet[0, 1]]),
                "coupling corner changes SST or dry cells",
            )
            rows.append(changed)
        result.append(rows)
    return np.asarray(result)


def held_source(cmip):
    """Keep only the three registered omitted members after authenticating full CMIP5."""
    return SimpleNamespace(
        fields=cmip.fields[list(fit.HELD)],
        labels=cmip.labels[list(fit.HELD)],
        wet=cmip.wet[list(fit.HELD)],
        lat=cmip.lat,
        lon=cmip.lon,
    )


def held_inputs(cmip, lead, season):
    import numpy as np

    months = fit.calendar(lead, season)
    x = np.ascontiguousarray(cmip.fields[np.arange(3)[:, None, None], months[None]])
    y = cmip.labels[:, 2:141, season - 1].astype(np.float64)
    need(
        x.shape == (3, 139, 3, 2, 24, 72)
        and x.dtype == np.float32
        and np.isfinite(x).all()
        and y.shape == (3, 139)
        and np.isfinite(y).all(),
        "invalid held member calendar",
    )
    fields = [
        components(x[i], SimpleNamespace(wet=cmip.wet[i : i + 1], lat=cmip.lat, lon=cmip.lon))
        for i in range(3)
    ]
    return fields, y


def initialize(root, reference, context, evidence, soda, held):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    old.configure_environment()
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker threads differ")
    _CTX = SimpleNamespace(
        root=root,
        reference=reference,
        context=context,
        evidence=evidence,
        soda=soda,
        held=held,
        soda_geom=compile_grid(torch.from_numpy(soda.wet.copy())),
        held_geom=compile_grid(torch.from_numpy(held.wet.copy())),
        proxies=old.geographic_proxies(soda),
    )


def load_selected(d, group, task):
    """Authenticate checkpoint identities against the already accepted independent replay."""
    ident = group + "/" + raw.identity(task)
    rec, saved = replay.read_forecast(d.root, group, task, d.context)
    evidence = d.evidence[ident]
    same(rec["pred"], evidence["pred"], "old forecast changed after accepted replay")
    files, initial, _ = replay.weight_files(d.root, d.reference, d.context, group, task)
    epoch = replay.frozen_epoch(task)
    nets, states = [], []
    for i, arm in enumerate(ARMS):
        net = fit.initial_network(task)
        same(rank_inner.initial_digest(net), initial[arm], "coupling initialization differs")
        path, sha = files[arm, epoch]
        state = rank_inner.checkpoint(net, path, sha)
        same(
            [sha, state],
            evidence["states"][i * len(fit.PRE) + fit.PRE.index(epoch)],
            "selected state differs from replay",
        )
        nets.append(net)
        states.append((path, sha, state))
    return nets, saved, states


def replay_main(d, task, x, truth, fitted, fields, shifted, corners):
    import numpy as np

    nets, saved, states = load_selected(d, "main", task)
    need(
        np.array_equal(saved["truth"], truth) and np.array_equal(saved["fit_truth"], fitted),
        "coupling SODA target differs",
    )
    values = dict(joint=[], k=[], exchange=[], corners=[])
    maximum = 0.0
    for i, (arm, net) in enumerate(zip(ARMS, nets)):
        joint = replay.predict(net, x, d.soda_geom, False)
        k = coupled(net, fields, d.soda_geom)
        exchange = coupled(net, shifted, d.soda_geom)
        if arm in ("R", "P"):
            maximum = max(
                maximum, inner.near(joint, saved["forecast"][i], TOL, "old joint forecast differs")
            )
        else:
            maximum = max(
                maximum,
                inner.near(
                    saved["forecast"][i],
                    saved["rest"][i] + saved["level"][i] - saved["null"][i],
                    TOL,
                    "old separated forecast identity differs",
                ),
                inner.near(
                    exchange - k[50:],
                    saved["exchange"][i, 0] - saved["forecast"][i, 50:],
                    TOL,
                    "separated static exchange response differs",
                ),
            )
        values["joint"].append(joint)
        values["k"].append(k)
        values["exchange"].append(exchange)
        values["corners"].append(
            [[replay.predict(net, v, d.soda_geom, False) for v in side] for side in corners]
        )
    return {k: np.asarray(v) for k, v in values.items()}, states, maximum


def replay_held(d, task, selected):
    import numpy as np

    fields, truth = selected
    nets, saved, states = load_selected(d, "members", task)
    need(np.array_equal(saved["truth"][list(fit.HELD)], truth), "coupling held target differs")
    values = [
        [coupled(net, f, d.held_geom, np.full(139, i, dtype=np.int64)) for i, f in enumerate(fields)]
        for net in nets
    ]
    return np.asarray(values), states


def replay_job(job):
    d = _CTX
    _, season, lead = job
    x, y, fitted = replay.main_inputs(d.soda, lead, season)
    fields = components(x, d.soda)
    shifted = components(replay.exchange(x, d.soda)[0], d.soda)
    corners = corner_inputs(x[65:], fields[2][65:], d.soda, d.proxies[1])
    held = held_inputs(d.held, lead, season) if lead in fit.PROBE else None
    rows = []
    for task in old.job_tasks(job):
        values, states, maximum = replay_main(d, task, x, y, fitted, fields, shifted, corners)
        if held is not None:
            values["held"], found = replay_held(d, task, held)
            states.extend(found)
        rows.append((raw.identity(task), values, states, float(maximum)))
    return job, rows


def verify(root, reference, ctx, soda, held, workers):
    cells, paths, weights, tensors, counts = set(), {}, set(), set(), {"main": 0, "members": 0}
    maximum = 0.0

    def consume(results):
        nonlocal maximum
        for expected, (job, rows) in zip(old.JOBS, results):
            same(job, expected, "coupling worker calendar differs")
            seed, season, lead = job
            j, s, l = fit.SEEDS.index(seed), season - 1, lead - 2
            same(
                [row[0] for row in rows],
                [raw.identity(t) for t in old.job_tasks(job)],
                "coupling architecture order differs",
            )
            for m, (tag, values, states, error) in enumerate(rows):
                names = set(SHAPES) if lead in fit.PROBE else set(SHAPES) - {"held"}
                need(
                    tag in old.IDENTITIES
                    and tag not in cells
                    and set(values) == names
                    and len(states) == (8 if lead in fit.PROBE else 4),
                    "invalid coupling replay coverage",
                )
                cells.add(tag)
                counts["main"] += 4
                if lead in fit.PROBE:
                    counts["members"] += 4
                replay.assert_error(error)
                maximum = max(maximum, error)
                for name, value in values.items():
                    index = fit.PROBE.index(lead) if name == "held" else l
                    maximum = max(
                        maximum,
                        inner.near(
                            ctx.probe[name][m, :, j, ..., s, index],
                            value,
                            TOL,
                            f"coupling {name} differs for {tag}",
                        ),
                    )
                for path, sha, state in states:
                    need(
                        path not in paths
                        and raw.digest_ok(sha)
                        and raw.digest_ok(state)
                        and sha not in weights
                        and state not in tensors,
                        "duplicate or invalid coupling state",
                    )
                    paths[path] = sha
                    weights.add(sha)
                    tensors.add(state)
            if len(cells) % 360 == 0:
                print(f"coupling reviewed {len(cells)}/3960 cells; max_abs={maximum:.9g}", flush=True)

    args = root, reference, ctx.context, ctx.evidence, soda, held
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
        cells == old.IDENTITIES
        and len(paths) == len(weights) == len(tensors) == STATES
        and counts == dict(main=15840, members=4320),
        "incomplete coupling replay",
    )
    for path, digest in paths.items():
        audit.signed(path, digest)
    return float(maximum)


def run(root, previous, reference, data, workers):
    old.configure_environment()
    from validation import check_shift_scores as scores, check_shift_coupling as stats

    root, previous, reference, data = map(Path, (root, previous, reference, data))
    replay.check_paths((root, previous, reference, data))
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    raw.configure_threads()
    dependencies = replay.hashes(DEPENDENCIES)
    checker = replay.hashes((CHECKER,))[CHECKER]
    ctx = attest(root, previous, reference)
    replay.outer.check_calendar()
    soda = old.checked_source(data, ctx.context.protocol)
    held = held_source(fit.source_archive(data, ctx.context.protocol))
    maximum = verify(root, reference, ctx, soda, held, workers)
    main, inputs = scores.collect(root, previous, reference, data)
    same(inputs, ctx.inputs, "main score inputs changed")
    tables = stats.tables(main, ctx.probe)
    same({name: len(rows) for name, rows in tables.items()}, ROWS, "coupling table coverage differs")
    for name, rows in tables.items():
        scores.geo.check_table(ctx.payloads[name], rows, name)
    end = attest(root, previous, reference)
    same(
        (end.context.binding, end.inputs, end.score, end.doc, end.sha),
        (ctx.context.binding, ctx.inputs, ctx.score, ctx.doc, ctx.sha),
        "coupling input seals changed",
    )
    for name, digest in {**dependencies, **ctx.doc["code"], CHECKER: checker}.items():
        audit.signed(REPO / name, digest)
    report = dict(
        version=1,
        coupling=ctx.sha,
        rows=ROWS,
        states=STATES,
        checker=checker,
        dependencies=dependencies,
        max_abs=maximum,
    )
    return report, old.write_seal(root, "coupling_review", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args(argv)
    try:
        old.configure_environment()
        old.resource_check(args.workers)
        report, sha = run(args.root, args.previous, args.reference, args.data, args.workers)
        print(
            f"coupling PASS states={report['states']} max_abs={report['max_abs']:.9g} sha={sha}", flush=True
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
        print(f"coupling FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
