"""Independent replay and accounting of frozen geographic forecast mean offsets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from validation import replay_rank_outer as outer


old, inner, raw, audit, rank_inner = outer.old, outer.inner, outer.raw, outer.audit, outer.rank_inner
need, same = outer.need, outer.same
REPO = outer.REPO
WIDTHS, MODELS, SEEDS = outer.RANKS, old.MODELS, old.SEEDS
TOL = 1e-5
ROWS = 1404
BANDS = ((2, 23), (2, 13), (12, 23), (13, 23))
PERIODS = (("1875-1924", slice(0, 50)), ("1930-1944", slice(50, 65)), ("1950-1972", slice(65, 88)))
SHAPES = dict(pred=(3, 3, 5, 4, 88, 12, 22), intercept=(3, 3, 5, 12, 22), truth=(88, 12, 22))
SOURCES = (
    "ocean_rank/OFFSETS.md",
    "ocean_rank/offsets.py",
    "ocean_rank/origin.py",
    "ocean_rank/report.py",
    "ocean_geo/report.py",
)
CALENDAR = "results/ocean_cell/data_audit/calendar.csv"
DEPENDENCIES = (
    "validation/check_rank_origin.py",
    "validation/check_rank_learning.py",
    "validation/check_rank_scores.py",
    "validation/check_geo_scores.py",
    "validation/replay_rank_inner.py",
    "validation/replay_geo_inner.py",
    "validation/replay_geo_outer.py",
    "validation/replay_rank_outer.py",
    "validation/replay_memory.py",
    "validation/replay_cell.py",
    CALENDAR,
)
_CTX = None


def attest(root, previous):
    from validation import check_rank_origin as origin, check_rank_scores as scores

    context = outer.attest(root, previous, REPO)
    _, outer_sha = scores.checked_review(root, context)
    _, _, _, report_inputs, _, tickets = origin.prior_reviews(root, previous)
    same(
        report_inputs,
        dict(
            protocol=context.control["protocol"],
            selection=context.control["selection"],
            inner_review=context.control["inner_review"],
            forecasts=context.binding["forecasts"],
            outer_review=outer_sha,
        ),
        "origin report refers to different forecast inputs",
    )
    origin_sha, _ = origin.read_origin(root, tickets)
    doc, sha = inner.seal(root, "origin_review")
    same(
        doc,
        dict(
            version=1,
            origin=origin_sha,
            checker=audit.hash_file(REPO / "validation/check_rank_origin.py"),
            rows=origin.ROWS,
            draws=10000,
            dependencies={name: audit.hash_file(REPO / name) for name in origin.DEPENDENCIES},
        ),
        "origin review differs",
    )
    return context, sha


def read_offsets(root, origin_sha):
    doc, sha = inner.seal(root, "offsets")
    same(
        doc,
        dict(
            version=1,
            origin_review=origin_sha,
            code={name: audit.hash_file(REPO / name) for name in SOURCES},
            archive=doc["archive"],
            table=doc["table"],
            rows=ROWS,
        ),
        "offset seal binding differs",
    )
    arrays = old.signed_arrays(root / "offsets.npz", doc["archive"], SHAPES)
    payload = inner.signed_payload(root / "offsets.csv", doc["table"])
    return doc, sha, arrays, payload


def verify_calendar(payload):
    from validation import check_rank_origin as origin
    import numpy as np

    outer.check_calendar()
    months = origin.calendar_months(payload)
    for season in old.SEASONS:
        for lead in old.LEADS:
            for split in ("fit", "val"):
                end_month = old.calendar(lead, season, split)[:, -1] % 12 + 1
                need(np.all(end_month == months[season - 1, lead - 2]), "SODA input month audit differs")
    return months


def cell_inputs(source, season, lead):
    import numpy as np

    xfit, yfit = old.cell_inputs(source, lead, season, "fit")
    xval, yval = old.cell_inputs(source, lead, season, "val")
    return np.concatenate((xfit[:50], xfit[55:], xval)), np.concatenate((yfit[:50], yfit[55:], yval))


def predictions(net, x, geom):
    """Hold the entire original wet geometry fixed, varying only the two anomalies."""
    import numpy as np
    import torch

    need(
        x.shape == (88, 3, 2, 24, 72) and x.dtype == np.float32 and not net.training,
        "unexpected frozen inference inputs",
    )
    result = np.empty((4, len(x)), dtype=np.float64)
    cache = {}
    with torch.no_grad():
        for i, (sst, t300) in enumerate(((False, False), (True, False), (False, True), (True, True))):
            for start in range(0, len(x), 32):
                batch = x[start : start + 32].copy()
                if not sst:
                    batch[:, :, 0] = 0
                if not t300:
                    batch[:, :, 1] = 0
                geometry = old.masks_for(geom, len(batch), cache)
                value = net(torch.from_numpy(batch), geometry)
                result[i, start : start + len(batch)] = value.double().numpy()
    need(np.isfinite(result).all() and np.ptp(result[0]) <= TOL, "zero-anomaly forecast varies by year")
    return result, float(net.readout.bias.item())


def initialize(root, previous, context, source):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    old.configure_environment()
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker thread count differs")
    geometry = compile_grid(torch.from_numpy(source.wet.copy()))
    for name in ("fit_fields", "fit_labels", "val_fields", "val_labels", "wet", "lat", "lon"):
        getattr(source, name).setflags(write=False)
    _CTX = SimpleNamespace(root=root, previous=previous, context=context, source=source, geometry=geometry)


def replay_task(ctx, task, x, truth):
    import numpy as np

    tag = raw.identity(task)
    folder, sha, rec = outer.receipt(ctx.root, ctx.context, task)
    outer_archive = old.signed_arrays(folder / "predictions.npz", rec["predictions"], outer.ARRAYS)
    need(np.array_equal(outer_archive["truth"], truth[65:]), "outer target differs from source")
    paths = {folder / "done.json": sha, folder / "predictions.npz": rec["predictions"]}
    weights, states, results, intercept, reference = rec["weights"], [], [], [], []
    filename = f"pre{rec['epoch']:02d}.pt"
    epoch = inner.PRE.index(rec["epoch"])
    networks = rank_inner.initial_networks(task)
    prior = ctx.context.previous.frozen[tag]
    trained, artifacts, saved = inner.receipt(
        ctx.previous, task, rank_inner.BASELINE["protocol"], prior["origin"]
    )
    paths[trained / "done.json"] = prior["origin"]
    error = 0.0
    for i, rank in enumerate(WIDTHS):
        net = networks[rank]
        name = "base"
        if rank != 2:
            selected = ctx.context.selection["development"][f"r{rank}/{tag}"]
            trained, record, saved = rank_inner.read_fit(
                ctx.root, ctx.context.control["protocol"], rank, task, selected
            )
            same(rank_inner.initial_digest(net), record["initial"], "matched initialization differs")
            artifacts = record["artifacts"]
            paths[trained / "done.json"] = selected
            name = "forecast"
        same(artifacts[filename], weights[i], "selected checkpoint differs")
        checkpoint = trained / filename
        paths[checkpoint] = weights[i]
        paths[trained / "inner.npz"] = artifacts["inner.npz"]
        states.append(rank_inner.checkpoint(net, checkpoint, weights[i]))
        value, bias = predictions(net, x, ctx.geometry)
        need(np.array_equal(saved["truth"], truth[:65]), "inner target differs from source")
        expected = np.concatenate((saved[name][epoch], outer_archive["forecast"][i]))
        error = max(
            error,
            inner.near(
                value[3], expected, TOL, "normal forecast differs from signed inner/outer predictions"
            ),
        )
        reference.append(expected)
        results.append(value)
        intercept.append(bias)
    return tag, np.stack(results), np.asarray(intercept), np.stack(reference), weights, states, paths, error


def replay_job(job):
    ctx = _CTX
    _, season, lead = job
    x, y = cell_inputs(ctx.source, season, lead)
    rows = []
    for task in old.job_tasks(job):
        try:
            rows.append(replay_task(ctx, task, x, y))
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            raise ValueError(f"{raw.identity(task)}: {exc}") from exc
    return job, y, rows


def replay(root, previous, context, source, arrays, workers):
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
            s, l, j = season - 1, lead - 2, SEEDS.index(seed)
            need(np.array_equal(truth, arrays["truth"][:, s, l]), "offset archive target differs")
            for i, (tag, values, bias, reference, checksums, tensors, paths, error) in enumerate(rows):
                need(
                    tag in old.IDENTITIES and tag not in cells and len(checksums) == len(tensors) == 3,
                    "duplicate or invalid offset cell",
                )
                cells.add(tag)
                archived = arrays["pred"][:, i, j, :, :, s, l]
                need(
                    (np.ptp(archived[:, 0], axis=1) <= TOL).all(),
                    "archived zero-anomaly forecast varies by year",
                )
                need(
                    np.array_equal(archived[:, 3], reference),
                    "archived full forecasts differ from signed forecasts",
                )
                need(
                    np.array_equal(arrays["intercept"][:, i, j, s, l], bias),
                    "archived output intercept differs",
                )
                maximum = max(
                    maximum, error, inner.near(archived, values, TOL, "archived offset forecasts differ")
                )
                for h, state in zip(checksums, tensors):
                    need(
                        raw.digest_ok(h)
                        and raw.digest_ok(state)
                        and h not in weights
                        and state not in states,
                        "duplicate or invalid checkpoint",
                    )
                    weights.add(h)
                    states.add(state)
                need(not (set(paths) & set(verified)), "duplicate selected artifact paths")
                verified.update(paths)
            if len(cells) % 360 == 0:
                print(f"offset replay {len(cells)}/3960 cells; max_abs={maximum:.9g}", flush=True)

    args = root, previous, context, source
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
        cells == old.IDENTITIES and len(weights) == len(states) == len(old.IDENTITIES) * len(WIDTHS),
        "offset replay coverage differs",
    )
    for path, sha in verified.items():
        audit.signed(path, sha)
    return float(maximum), len(states)


def tables(arrays, months):
    import numpy as np

    need(
        set(arrays) == set(SHAPES)
        and all(arrays[k].shape == shape and np.isfinite(arrays[k]).all() for k, shape in SHAPES.items()),
        "invalid offset table arrays",
    )
    need(
        np.all(arrays["truth"] == arrays["truth"][..., :1])
        and np.max(np.ptp(arrays["pred"][:, :, :, 0], axis=3)) <= TOL,
        "invalid targets or null offsets",
    )
    need(
        months.shape == (12, 22) and np.all(np.sort(months, axis=0) == np.arange(1, 13)[:, None]),
        "invalid input-end-month grid",
    )
    ensemble = arrays["pred"].mean(axis=2)
    intercept = arrays["intercept"].mean(axis=2)
    leads = np.arange(2, 24)
    rows = []
    for period, years in PERIODS:
        null, sst_only, t300_only, full = np.moveaxis(ensemble[:, :, :, years].mean(axis=3), 2, 0)
        truth = arrays["truth"][years].mean(axis=0)
        interaction = full - sst_only - t300_only + null
        sst = sst_only - null + interaction / 2
        t300 = t300_only - null + interaction / 2
        bias = full - truth
        bias2 = bias**2
        delta = bias2 - bias2[:1]
        costs = [(v - v[:1]) * (bias + bias[:1]) for v in (null, sst, t300)]
        need(
            np.allclose(null + sst + t300, full, rtol=1e-10, atol=1e-12)
            and np.allclose(sum(costs), delta, rtol=1e-10, atol=1e-12),
            "mean offset accounting identity differs",
        )
        fields = dict(
            intercept=intercept,
            null=null,
            sst_only=sst_only,
            t300_only=t300_only,
            full=full,
            truth=np.broadcast_to(truth, full.shape),
            sst=sst,
            t300=t300,
            interaction=interaction,
            mean_abs_interaction=np.abs(interaction),
            bias=bias,
            bias2=bias2,
            delta_bias2=delta,
            null_cost=costs[0],
            sst_cost=costs[1],
            t300_cost=costs[2],
        )
        for m, model in enumerate(MODELS):
            for w, width in enumerate(WIDTHS):
                for lo, hi in BANDS:
                    band = (leads >= lo) & (leads <= hi)
                    for month in range(13):
                        cells = np.broadcast_to(band, months.shape) & ((months == month) if month else True)
                        count = int(cells.sum())
                        need(
                            count == (hi - lo + 1) * (1 if month else 12),
                            "offset table cell coverage differs",
                        )
                        rows.append(
                            dict(
                                period=period,
                                model=model,
                                width=width,
                                band=f"{lo}-{hi}",
                                month=month,
                                years=years.stop - years.start,
                                n_cells=count,
                                **{
                                    name: float(value[w, m][cells].mean()) for name, value in fields.items()
                                },
                            )
                        )
    need(len(rows) == ROWS, "offset table row coverage differs")
    return rows


def run(root, previous, data, workers):
    old.configure_environment()
    from validation import check_geo_scores as geo

    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    root, previous, data = map(Path, (root, previous, data))
    a, b, c = (p.resolve() for p in (root, previous, data))
    need(
        all(p.is_dir() and not p.is_symlink() for p in (root, previous, data))
        and a != b
        and a.parent == b.parent
        and all(c != p and c not in p.parents and p not in c.parents for p in (a, b)),
        "overlapping or invalid input paths",
    )
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    dependencies = {name: audit.hash_file(REPO / name) for name in DEPENDENCIES}
    context, origin_sha = attest(root, previous)
    doc, sha, arrays, payload = read_offsets(root, origin_sha)
    months = verify_calendar(inner.signed_payload(REPO / CALENDAR, dependencies[CALENDAR]))
    source = old.checked_source(data, context.protocol, REPO)
    maximum, states = replay(root, previous, context, source, arrays, workers)
    need(states == 11880, "incorrect state coverage")
    geo.check_table(payload, tables(arrays, months), "offsets")
    end, end_origin = attest(root, previous)
    same((end.binding, end_origin), (context.binding, origin_sha), "reviewed inputs changed")
    same(inner.seal(root, "offsets"), (doc, sha), "offset seal changed")
    audit.signed(root / "offsets.npz", doc["archive"])
    audit.signed(root / "offsets.csv", doc["table"])
    for name, digest in doc["code"].items():
        audit.signed(REPO / name, digest)
    for name, digest in dependencies.items():
        audit.signed(REPO / name, digest)
    audit.signed(checker, checker_sha)
    review = dict(
        version=1,
        offsets=sha,
        checker=checker_sha,
        states=states,
        max_abs=maximum,
        rows=ROWS,
        dependencies=dependencies,
    )
    digest = old.write_seal(root, "offsets_review", review)
    print(
        f"offsets PASS states={states} rows={ROWS} max_abs={maximum:.9g} review_sha256={digest}", flush=True
    )
    return digest


def main(argv=None):
    from scripts.cell_batch import resources

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", required=True, choices=range(1, 9), type=int)
    args = parser.parse_args(argv)
    try:
        resources(args.workers, os.environ)
        run(args.root, args.previous, args.data, args.workers)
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
        print(f"offsets review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
