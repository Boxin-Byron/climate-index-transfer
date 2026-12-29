"""Independently replay the fixed R4 omission cases, including newly computed mean maps."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import io
from itertools import combinations, product
import math
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

from validation import replay_shift_drift as drift


old, inner, raw, audit, rank_inner = drift.old, drift.inner, drift.raw, drift.audit, drift.rank_inner
need, same = drift.need, drift.same
REPO, TOL = drift.REPO, drift.TOL
MODELS, SEEDS = drift.MODELS, drift.SEEDS
LEADS = tuple(range(13, 24))
JOBS = tuple(product(old.SEASONS, LEADS))
ROWS = 108
STATES = 1980
CASES = 36
SHAPES = dict(coalitions=(CASES, 3, 5, 32, 12, 11))
TICKET = "353756ae45c5b2e124162b33fe7cf710f269239e6b9dd9d14bb841a95194d4ce"
SOURCES = (
    "ocean_shift/SENSITIVITY.md",
    "ocean_shift/omissions.py",
    *drift.SOURCES,
    "ocean_shift/uncertainty.py",
)
DEPENDENCIES = (
    "validation/check_shift_uncertainty.py",
    "validation/check_shift_scores.py",
    "validation/replay_shift_forecasts.py",
    "validation/check_shift_fit.py",
    "validation/check_shift_mechanism.py",
    "validation/replay_shift_drift.py",
    *drift.DEPENDENCIES,
)
CHECKER = "validation/replay_shift_omissions.py"
_CASES = None


def hashes(names):
    return {name: audit.hash_file(REPO / name) for name in names}


def cases(middle, late):
    """Return retained local year indices, in the registered 36-case order."""
    import numpy as np

    need(
        middle.shape == (15, 12)
        and late.shape == (23, 12)
        and np.isfinite(middle).all()
        and np.isfinite(late).all(),
        "invalid omission labels",
    )
    a, b = np.arange(15), np.arange(23)

    def omit(ids, start):
        return ids[(ids < start) | (ids >= start + 3)]

    def extreme(y):
        squares = y.astype(np.float64) ** 2
        return int(np.argmax([squares[i : i + 3].mean() for i in range(len(y) - 2)]))

    result = [(a, b)]
    result.extend((omit(a, i), b) for i in range(13))
    result.extend((a, omit(b, i)) for i in range(21))
    result.append((omit(a, extreme(middle)), omit(b, extreme(late))))
    need(len(result) == CASES, "omission case coverage differs")
    return result


def scenarios(first, second, source):
    """Every case starts from new retained maps and both retained distributions."""
    import numpy as np

    maps = drift.displacement(first, second, source.wet, source.lat, source.lon)
    first, second = (np.where(source.wet[0], v.astype(np.float64), 0.0) for v in (first, second))
    result = np.empty((16, len(first) + len(second), *first.shape[1:]), dtype=np.float32)
    for code in range(16):
        included = [i for i in range(4) if code & (1 << i)]
        excluded = [i for i in range(4) if not code & (1 << i)]
        result[code, : len(first)] = first + maps[included].sum(axis=0)
        result[code, len(first) :] = second - maps[excluded].sum(axis=0)
    need(np.isfinite(result).all(), "nonfinite omission counterfactuals")
    return result


def predictions(net, inputs, geometry):
    import numpy as np
    import torch

    need(
        not net.training and inputs.shape[0] == 16 and inputs.shape[2:] == (3, 2, 24, 72),
        "invalid omission inference input",
    )
    flat = inputs.reshape((-1, *inputs.shape[2:]))
    cache, rows = {}, []
    for start in range(0, len(flat), 32):
        batch = torch.from_numpy(flat[start : start + 32])
        rows.append(rank_inner.forward(net, batch, old.masks_for(geometry, len(batch), cache)))
    return np.concatenate(rows).astype(np.float64).reshape(inputs.shape[:2])


def coalition_means(values, signed_middle, signed_late):
    """Check every retained original endpoint before replacing it by the signed output."""
    import numpy as np

    n = len(signed_middle)
    need(values.shape == (16, n + len(signed_late)) and np.isfinite(values).all(), "invalid case forecasts")
    error = max(
        inner.near(values[0, :n], signed_middle, TOL, "retained middle endpoint differs"),
        inner.near(values[15, n:], signed_late, TOL, "retained late endpoint differs"),
    )
    values = values.copy()
    values[0, :n], values[15, n:] = signed_middle, signed_late
    return np.concatenate((values[:, :n].mean(axis=1), values[:, n:].mean(axis=1))), error


def signed_network(ctx, task, truth):
    """Resolve the old registered R4 checkpoint and both signed annual forecast archives."""
    import numpy as np

    tag = raw.identity(task)
    folder, outer_sha, rec = drift.outer.receipt(ctx.reference, ctx.context, task)
    late = old.signed_arrays(folder / "predictions.npz", rec["predictions"], drift.outer.ARRAYS)
    selected = ctx.context.selection["development"][f"r{drift.RANK}/{tag}"]
    trained, fit, before = rank_inner.read_fit(
        ctx.reference, ctx.context.control["protocol"], drift.RANK, task, selected
    )
    need(
        np.array_equal(before["truth"], truth[:65]) and np.array_equal(late["truth"], truth[65:]),
        "signed R4 target differs from source",
    )
    net = rank_inner.initial_networks(task)[drift.RANK]
    same(rank_inner.initial_digest(net), fit["initial"], "matched R4 initialization differs")
    filename = f"pre{rec['epoch']:02d}.pt"
    weight = rec["weights"][drift.RANK_INDEX]
    same(fit["artifacts"][filename], weight, "selected R4 checkpoint differs")
    state = rank_inner.checkpoint(net, trained / filename, weight)
    signed = np.concatenate(
        (before["forecast"][inner.PRE.index(rec["epoch"])], late["forecast"][drift.RANK_INDEX])
    )
    paths = {
        folder / "done.json": outer_sha,
        folder / "predictions.npz": rec["predictions"],
        trained / "done.json": selected,
        trained / filename: weight,
        trained / "inner.npz": fit["artifacts"]["inner.npz"],
    }
    return net, signed, weight, state, paths


def initialize(reference, context, source, selected):
    global _CASES
    drift.initialize(reference, context, source)
    _CASES = selected


def replay_job(job):
    import numpy as np

    ctx = drift._CTX
    season, lead = job
    x, y = drift.offsets.cell_inputs(ctx.source, season, lead)
    tasks = tuple((m, lead, season, s) for m, s in product(MODELS, SEEDS))
    networks = [signed_network(ctx, task, y) for task in tasks]
    values = np.empty((len(tasks), CASES, 32), dtype=np.float64)
    errors = np.zeros(len(tasks))
    middle, late = x[50:65], x[65:]
    for case, (a, b) in enumerate(_CASES):
        inputs = scenarios(middle[a], late[b], ctx.source)
        for i, (net, signed, *_) in enumerate(networks):
            output = predictions(net, inputs, ctx.geometry)
            means, error = coalition_means(output, signed[50:65][a], signed[65:][b])
            values[i, case] = means
            errors[i] = max(errors[i], error)
    return (
        job,
        y,
        [
            (raw.identity(task), networks[i][1], *networks[i][2:], values[i], float(errors[i]))
            for i, task in enumerate(tasks)
        ],
    )


def attest(root, previous, reference):
    from validation import check_shift_scores as scores, check_shift_uncertainty as uncertainty

    need(set(scores.DEPENDENCIES) <= set(DEPENDENCIES), "untracked score review dependency")
    _, score_ticket = uncertainty.score_evidence(root, scores)
    profile_ticket = drift.attest_profile(root)
    context, prior, prior_sha = drift.attest_reference(reference, previous)
    pilot, pilot_sha, arrays, _ = drift.read_drift(root, profile_ticket)
    review, dh = inner.seal(root, "drift_review")
    same(dh, TICKET, "different independently signed diagnosis")
    same(
        review,
        dict(
            version=1,
            drift=pilot_sha,
            checker=hashes(("validation/replay_shift_drift.py",))["validation/replay_shift_drift.py"],
            states=3960,
            rows=drift.ROWS,
            max_abs=review["max_abs"],
            dependencies=hashes(drift.DEPENDENCIES),
        ),
        "diagnosis review binding differs",
    )
    need(
        type(review["max_abs"]) in (int, float) and 0 <= review["max_abs"] <= TOL,
        "invalid diagnosis review",
    )
    doc, sha = inner.seal(root, "omissions")
    same(
        doc,
        dict(
            version=1,
            drift_review=dh,
            score_review=score_ticket,
            code=hashes(SOURCES),
            archive=doc["archive"],
            files={"omissions.csv": doc["files"]["omissions.csv"]},
            rows=ROWS,
        ),
        "omission manifest differs",
    )
    omitted = old.signed_arrays(root / "omissions.npz", doc["archive"], SHAPES)["coalitions"]
    payload = inner.signed_payload(root / "omissions.csv", doc["files"]["omissions.csv"])
    baseline = old.signed_arrays(reference / "offsets.npz", prior["archive"], drift.offsets.SHAPES)
    audit.signed(reference / "offsets.csv", prior["table"])
    return SimpleNamespace(
        context=context,
        pilot=pilot,
        pilot_sha=pilot_sha,
        arrays=arrays,
        doc=doc,
        sha=sha,
        coalitions=omitted,
        payload=payload,
        baseline=baseline,
        prior=prior,
        prior_sha=prior_sha,
        profile_ticket=profile_ticket,
    )


def tables(coalitions, truth, selected):
    import numpy as np

    need(
        coalitions.shape == SHAPES["coalitions"]
        and coalitions.dtype == np.float64
        and np.isfinite(coalitions).all()
        and truth.shape == (88, 12, 22)
        and np.all(truth == truth[..., :1]),
        "invalid omission table input",
    )
    rows = []
    for case, (a, b) in enumerate(selected):
        target = float((truth[65 + b, :, 0].mean(axis=0) - truth[50 + a, :, 0].mean(axis=0)).mean())
        values = coalitions[case].mean(axis=1).swapaxes(0, 1)
        contributions = drift.allocation(values)
        change = values[-1] - values[0]
        for m, model in enumerate(MODELS):
            delta = float(change[m].mean())
            rows.append(
                dict(
                    case=case,
                    model=model,
                    n_middle=len(a),
                    n_late=len(b),
                    forecast_change=delta,
                    target_change=target,
                    bias_change=delta - target,
                    **{name: float(value[m].mean()) for name, value in zip(drift.FACTORS, contributions)},
                )
            )
    need(len(rows) == ROWS, "incorrect omission table row count")
    return rows


def check_table(payload, expected):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    same(reader.fieldnames, list(expected[0]), "omission CSV fields differ")
    found = list(reader)
    need(len(found) == len(expected), "omission CSV row count differs")
    for row, values in zip(found, expected):
        need(
            row.keys() == values.keys() and all(v is not None for v in row.values()),
            "malformed omission CSV row",
        )
        for name, value in values.items():
            if isinstance(value, float):
                actual = float(row[name])
                need(math.isfinite(actual) and abs(actual - value) <= 1e-9, f"omission CSV {name} differs")
            else:
                same(row[name], str(value), f"omission CSV {name} differs")


def replay(reference, ctx, source, selected, workers):
    import numpy as np

    maximum, cells, weights, states, verified = 0.0, set(), set(), set(), {}
    arrays = ctx.arrays
    baseline = ctx.baseline
    expected_cells = {
        raw.identity((m, l, s, seed)) for m, l, s, seed in product(MODELS, LEADS, old.SEASONS, SEEDS)
    }
    pilot = np.concatenate(
        (
            arrays["pred"][:, :, :, 65:80, :, 11:].mean(axis=3),
            arrays["pred"][:, :, :, 80:103, :, 11:].mean(axis=3),
        ),
        axis=2,
    )
    maximum = max(
        maximum, inner.near(ctx.coalitions[0], pilot, TOL, "complete case differs from signed pilot")
    )

    def consume(results):
        nonlocal maximum
        for expected, (job, y, rows) in zip(JOBS, results):
            same(job, expected, "worker calendar differs")
            season, lead = job
            s, l = season - 1, lead - 2
            tasks = tuple((m, lead, season, seed) for m, seed in product(MODELS, SEEDS))
            same([r[0] for r in rows], [raw.identity(task) for task in tasks], "worker R4 coverage differs")
            need(
                np.array_equal(y, arrays["truth"][:, s, l])
                and np.array_equal(y, baseline["truth"][:, s, l]),
                "omission source target differs from signed archives",
            )
            for i, (tag, signed, weight, state, paths, values, error) in enumerate(rows):
                m, j = divmod(i, len(SEEDS))
                need(
                    tag in expected_cells
                    and tag not in cells
                    and raw.digest_ok(weight)
                    and raw.digest_ok(state)
                    and weight not in weights
                    and state not in states,
                    "duplicate or invalid reviewed R4 state",
                )
                cells.add(tag)
                weights.add(weight)
                states.add(state)
                need(
                    np.array_equal(signed, baseline["pred"][drift.RANK_INDEX, m, j, 3, :, s, l]),
                    "normal R4 forecast differs from signed offsets",
                )
                need(type(error) is float and 0 <= error <= TOL, "invalid retained endpoint error")
                maximum = max(
                    maximum,
                    error,
                    inner.near(
                        ctx.coalitions[:, m, j, :, s, lead - 13], values, TOL, "omission coalitions differ"
                    ),
                )
                need(not (set(paths) & set(verified)), "duplicate selected artifact paths")
                verified.update(paths)
            if len(cells) % 165 == 0:
                print(f"omission replay {len(cells)}/{STATES}, max_abs={maximum:.9g}", flush=True)

    args = reference, ctx.context, source, selected
    if workers == 1:
        initialize(*args)
        consume(map(replay_job, JOBS))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize,
            initargs=args,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            consume(pool.map(replay_job, JOBS, chunksize=1))
    need(cells == expected_cells and len(weights) == len(states) == STATES, "incomplete omission replay")
    for path, digest in verified.items():
        audit.signed(path, digest)
    return float(maximum), len(states)


def run(root, previous, reference, data, workers):
    old.configure_environment()
    import numpy as np

    root, previous, reference, data = map(Path, (root, previous, reference, data))
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    resolved = [p.resolve() for p in (root, previous, reference, data)]
    need(
        all(p.is_dir() and not p.is_symlink() for p in (root, previous, reference, data))
        and resolved[1].parent == resolved[2].parent
        and all(a != b and a not in b.parents and b not in a.parents for a, b in combinations(resolved, 2)),
        "invalid or overlapping source paths",
    )
    code = hashes((CHECKER, *DEPENDENCIES))
    ctx = attest(root, previous, reference)
    truth = ctx.arrays["truth"]
    need(
        np.array_equal(truth, ctx.baseline["truth"]) and np.all(truth == truth[..., :1]),
        "signed truth differs",
    )
    selected = cases(truth[50:65, :, 0], truth[65:, :, 0])
    drift.offsets.verify_calendar(
        inner.signed_payload(REPO / drift.offsets.CALENDAR, code[drift.offsets.CALENDAR])
    )
    source = old.checked_source(data, ctx.context.protocol, REPO)
    maximum, states = replay(reference, ctx, source, selected, workers)
    check_table(ctx.payload, tables(ctx.coalitions, truth, selected))
    end = attest(root, previous, reference)
    same(
        (
            end.context.binding,
            end.prior,
            end.prior_sha,
            end.pilot,
            end.pilot_sha,
            end.profile_ticket,
            end.doc,
            end.sha,
        ),
        (
            ctx.context.binding,
            ctx.prior,
            ctx.prior_sha,
            ctx.pilot,
            ctx.pilot_sha,
            ctx.profile_ticket,
            ctx.doc,
            ctx.sha,
        ),
        "signed omission inputs changed during replay",
    )
    for name, digest in {**code, **ctx.doc["code"]}.items():
        audit.signed(REPO / name, digest)
    report = dict(
        version=1,
        omissions=ctx.sha,
        checker=code[CHECKER],
        dependencies={name: code[name] for name in DEPENDENCIES},
        max_abs=maximum,
        states=states,
        rows=ROWS,
    )
    return report, old.write_seal(root, "omissions_review", report)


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
            f"omission PASS states={report['states']} rows={report['rows']} max_abs={report['max_abs']:.9g} sha={sha}",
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
        print(f"omission FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
