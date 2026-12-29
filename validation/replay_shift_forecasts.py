"""Independently replay the frozen four-arm SODA and CMIP5 member forecasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

from validation import check_shift_fit as fit


old, inner, raw, audit, rank_inner = fit.old, fit.inner, fit.raw, fit.audit, fit.rank_inner
outer = fit.drift.outer
need, same = fit.need, fit.same
REPO, TOL = fit.REPO, fit.TOL
ARMS, PRE = fit.ARMS["members"], fit.PRE
CHECKER = "validation/replay_shift_forecasts.py"
DEPENDENCIES = tuple(sorted(set(("validation/check_shift_fit.py", *fit.DEPENDENCIES))))
CODE = ("ocean_shift/predict.py", "ocean_geo/attribution.py", "ocean/perturb.py")
SHAPES = {
    "main": dict(
        truth=(88,),
        fit_truth=(70,),
        persistence=(23,),
        forecast=(4, 88),
        inner=(4, 2, 65),
        null=(4,),
        level=(4, 88),
        rest=(4, 88),
        thermal=(4, 4, 23),
        permutation=(4, 2, 4, 23),
        exchange=(4, 3, 38),
    ),
    "members": dict(truth=(21, 139), forecast=(4, 2, 21, 139)),
}
PARTS = 4
_CTX = None


def hashes(paths):
    return {name: audit.hash_file(REPO / name) for name in paths}


def assert_error(error):
    need(type(error) in (int, float) and 0 <= error <= TOL, "forecast replay tolerance exceeded")


def output_tree(root):
    top = root / "outputs"
    raw.exact_children(top, SHAPES)
    for group in SHAPES:
        directory = top / group
        raw.exact_children(directory, fit.MODELS)
        for model in fit.MODELS:
            base = directory / model
            raw.exact_children(base, (f"L{lead:02d}" for lead in fit.group_leads(group)))
            for lead in fit.group_leads(group):
                band = base / f"L{lead:02d}"
                raw.exact_children(band, (f"S{season:02d}" for season in fit.SEASONS))
                for season in fit.SEASONS:
                    raw.exact_children(band / f"S{season:02d}", map(str, fit.SEEDS), workers=True)


def attest(root, previous, reference):
    dh, sh, selection, protocol, prior = fit.attest(root, previous, reference)
    review, rh = inner.seal(root, "fit_review")
    same(
        review,
        dict(
            version=1,
            design=dh,
            selection=sh,
            checker=hashes(("validation/check_shift_fit.py",))["validation/check_shift_fit.py"],
            dependencies=hashes(fit.DEPENDENCIES),
            main=3960,
            members=1080,
            states=32400,
            controls=12,
            max_abs=review["max_abs"],
        ),
        "fit review binding differs",
    )
    assert_error(review["max_abs"])
    control = dict(design=dh, selection=sh, fit_review=rh, code=hashes(CODE))
    forecasts, sha = inner.seal(root, "forecasts")
    same(forecasts, dict(version=1, control=control, index=forecasts["index"]), "forecast manifest differs")
    rank_inner.index_check(forecasts["index"], fit.index_keys())
    output_tree(root)
    binding = dict(forecasts=sha, checker=hashes((CHECKER,))[CHECKER], dependencies=hashes(DEPENDENCIES))
    return SimpleNamespace(
        control=control,
        selection=selection,
        protocol=protocol,
        prior=prior,
        index=forecasts["index"],
        binding=binding,
    )


def read_forecast(root, group, task, context):
    """Return authenticated per-cell receipt and float64 prediction arrays."""
    tag = raw.identity(task)
    ident = group + "/" + tag
    folder = Path(root) / "outputs" / ident
    need(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == {"done.json", "pred.npz"},
        "unexpected output directory",
    )
    rec = inner.signed_json(folder / "done.json", context.index[ident])
    same(
        rec,
        dict(
            id=tag,
            group=group,
            control=context.control,
            fit=context.selection["index"][ident],
            pred=rec["pred"],
        ),
        "forecast cell receipt differs",
    )
    return rec, old.signed_arrays(folder / "pred.npz", rec["pred"], SHAPES[group])


def frozen_epoch(task):
    model, lead, _, _ = task
    return 4 if model in ("B", "C") and lead <= 6 else 1


def weight_files(root, reference, context, group, task):
    """Resolve every two-epoch arm and the previously signed R4 control archives."""
    tag = raw.identity(task)
    ident = group + "/" + tag
    folder, rec, _ = fit.read_fit(
        root, group, task, context.control["design"], context.selection["index"][ident]
    )
    files = {
        (arm, ep): (folder / f"{arm}{ep}.pt", rec["files"][f"{arm}{ep}.pt"])
        for arm, ep in product(fit.ARMS[group], PRE)
    }
    records = None
    initial = {arm: rec["initial"] for arm in fit.ARMS[group]}
    if group == "main":
        prior = context.prior
        sha = prior.selection["development"]["r4/" + tag]
        source, old_rec, archived_inner = rank_inner.read_fit(
            reference, prior.control["protocol"], 4, task, sha
        )
        initial["R"] = old_rec["initial"]
        for ep in PRE:
            name = f"pre{ep:02d}.pt"
            files["R", ep] = source / name, old_rec["artifacts"][name]
        outer_folder, _, old_outer = outer.receipt(reference, prior, task)
        same(old_outer["epoch"], frozen_epoch(task), "old R4 epoch differs")
        same(old_outer["weights"][1], files["R", frozen_epoch(task)][1], "old R4 outer checkpoint differs")
        archived_outer = old.signed_arrays(
            outer_folder / "predictions.npz", old_outer["predictions"], outer.ARRAYS
        )
        records = archived_inner, archived_outer
    return files, initial, records


def main_inputs(source, lead, season):
    import numpy as np

    xfit, yfit = old.cell_inputs(source, lead, season, "fit")
    xval, yval = old.cell_inputs(source, lead, season, "val")
    x = np.concatenate((xfit[:50], xfit[55:], xval))
    y = np.concatenate((yfit[:50], yfit[55:], yval))
    need(x.shape[0] == y.shape[0] == 88, "invalid SODA early/middle/late calendar")
    return x, y, yfit


def member_inputs(cmip, lead, season):
    import numpy as np

    x, _ = fit.source_cells(cmip, "main", lead, season)
    y = cmip.labels[:, 2:141, season - 1].astype(np.float64)
    need(y.shape == SHAPES["members"]["truth"] and np.isfinite(y).all(), "invalid member truth")
    return x, y


def split(x, source):
    """Compute each input month's own wet-area mean and residual from native coordinates."""
    import numpy as np

    lat = source.lat.astype(np.float64)[:, None]
    lon = source.lon.astype(np.float64)[None, :] % 360
    wet = source.wet[0]
    support = wet & (abs(lat) <= 5) & (lon >= 120) & (lon <= 280)
    area = np.cos(np.deg2rad(lat)).astype(np.float32).astype(np.float64)
    weights = support * area
    denom = weights.sum(axis=(-2, -1), keepdims=True)
    clean = np.where(wet, x, 0.0)
    mu = (clean.astype(np.float64) * weights).sum(axis=(-2, -1), keepdims=True) / np.where(
        denom > 0, denom, 1.0
    )
    level = np.where(support, mu.astype(np.float32), 0.0)
    rest = clean - level
    need(not np.any(level[..., ~support]), "mean leaks outside wet equatorial region")
    return level, rest


def exchange(x, source):
    import numpy as np

    lat = source.lat[:, None]
    lon = source.lon[None, :] % 360
    pacific = (lon >= 120) & (lon <= 280)
    equator = (abs(lat) <= 5) & pacific
    flanks = (abs(lat) > 5) & (abs(lat) <= 20) & pacific
    outside = ~(equator | flanks)
    d = np.maximum(np.maximum(abs(lat) - 5.0, 0.0), np.maximum(120.0 - lon, lon - 280.0))
    taper = np.clip(d / 10.0, 0.0, 1.0)
    mid, late = x[50:65], x[65:]
    change = late.mean((0, 1), dtype=np.float64) - mid.mean((0, 1), dtype=np.float64)
    delta = (change * taper * source.wet[0]).astype(np.float32)
    need(
        not np.any(delta[..., equator]) and not np.any(delta[~source.wet[0]]),
        "invalid drift exchange mask",
    )
    return np.stack([np.concatenate((mid + q, late - q)) for q in (delta, delta * flanks, delta * outside)])


def predict(net, x, geometry, separate, members=None):
    import numpy as np
    import torch

    if members is None:
        members = np.zeros(len(x), dtype=np.int64)
    need(len(x) == len(members), "forecast/member mismatch")
    rows = []
    for start in range(0, len(x), 32):
        sl = slice(start, start + 32)
        g = geometry.take(torch.from_numpy(members[sl]))
        rows.append(fit.forward(net, torch.from_numpy(x[sl]), g, separate))
    return np.concatenate(rows).astype(np.float64)


def diagnostics(net, arm, x, geometry, source, proxies):
    import numpy as np

    separate = "S" in arm
    fn = lambda values: predict(net, values, geometry, separate)
    base = lambda values: predict(net, values, geometry, False)
    m, d = split(x, source)
    level, rest, null = base(m), base(d), float(base(np.zeros_like(x[:1]))[0])
    late = x[65:]
    thermal = []
    for pattern in proxies[1]:
        for sign in (1, -1):
            modified = late.copy()
            modified[:, :, 1] += (sign * 0.2 * pattern).astype(np.float32)
            need(
                np.array_equal(modified[:, :, 0], late[:, :, 0])
                and np.array_equal(modified[:, :, 1, ~source.wet[0, 1]], late[:, :, 1, ~source.wet[0, 1]]),
                "thermal perturbation changes SST or dry cells",
            )
            thermal.append(fn(modified))
    shifts = (5, -5, 11, -11)
    if separate:
        permutation = [
            [np.roll(level[65:], k) + rest[65:] - null for k in shifts],
            [level[65:] + np.roll(rest[65:], k) - null for k in shifts],
        ]
    else:
        permutation = [
            [base(np.roll(m[65:], k, axis=0) + d[65:]) for k in shifts],
            [base(m[65:] + np.roll(d[65:], k, axis=0)) for k in shifts],
        ]
    return dict(
        level=level,
        rest=rest,
        null=null,
        thermal=np.asarray(thermal),
        permutation=np.asarray(permutation),
        exchange=np.stack([fn(values) for values in exchange(x, source)]),
    )


def compare(saved, results):
    import numpy as np

    need(set(saved) == set(results), "prediction array coverage differs")
    maximum = 0.0
    for name in saved:
        if name.endswith("truth"):
            need(np.array_equal(saved[name], results[name]), f"authenticated {name} differs")
        else:
            maximum = max(maximum, inner.near(saved[name], results[name], TOL, f"archived {name} differs"))
    return maximum


def compare_reference(saved, records, epoch):
    """Cross-check all applicable R4 artifacts with the fixed prior experiment."""
    import numpy as np

    prev_inner, prev_outer = records
    need(
        np.array_equal(saved["truth"][:65], prev_inner["truth"])
        and np.array_equal(saved["truth"][65:], prev_outer["truth"]),
        "prior R4 labels differ",
    )
    return max(
        inner.near(saved["inner"][0], prev_inner["forecast"], TOL, "prior R4 inner differs"),
        inner.near(
            saved["forecast"][0, :65],
            prev_inner["forecast"][PRE.index(epoch)],
            TOL,
            "prior R4 selected inner differs",
        ),
        inner.near(saved["forecast"][0, 65:], prev_outer["forecast"][1], TOL, "prior R4 late differs"),
        inner.near(saved["thermal"][0], prev_outer["thermal"][1, :4], TOL, "prior R4 thermal differs"),
        inner.near(saved["persistence"], prev_outer["persistence"], TOL, "prior persistence differs"),
    )


def replay_cell(d, group, task, inputs):
    import numpy as np

    rec, saved = read_forecast(d.root, group, task, d.context)
    files, initial, records = weight_files(d.root, d.reference, d.context, group, task)
    states = []
    x, y = inputs[:2]
    result = dict(truth=y)
    if group == "members":
        result["forecast"] = np.empty(SHAPES[group]["forecast"], dtype=np.float64)
        members = np.repeat(np.arange(21, dtype=np.int64), 139)
        x = x.reshape((-1, *x.shape[2:]))
    else:
        result.update(
            fit_truth=inputs[2],
            persistence=np.sum(x[65:, -1, 0].astype(np.float64) * d.proxies[0], axis=(1, 2)),
        )
        result.update(
            {k: np.empty(v, dtype=np.float64) for k, v in SHAPES[group].items() if k not in result}
        )
    for i, arm in enumerate(ARMS):
        net = fit.initial_network(task)
        same(rank_inner.initial_digest(net), initial[arm], "forecast initialization differs")
        for j, ep in enumerate(PRE):
            path, sha = files[arm, ep]
            states.append([sha, rank_inner.checkpoint(net, path, sha)])
            separate = "S" in arm
            if group == "members":
                result["forecast"][i, j] = predict(net, x, d.member_geom, separate, members).reshape(
                    21, 139
                )
            elif ep == frozen_epoch(task):
                f = predict(net, x, d.soda_geom, separate)
                result["forecast"][i] = f
                result["inner"][i, j] = f[:65]
                for name, value in diagnostics(net, arm, x, d.soda_geom, d.soda, d.proxies).items():
                    result[name][i] = value
            else:
                result["inner"][i, j] = predict(net, x[:65], d.soda_geom, separate)
    maximum = compare(saved, result)
    if group == "main":
        maximum = max(maximum, compare_reference(saved, records, frozen_epoch(task)))
        maximum = max(
            maximum,
            inner.near(
                result["forecast"][[1, 3]],
                result["rest"][[1, 3]] + result["level"][[1, 3]] - result["null"][[1, 3], None],
                TOL,
                "separated forecast decomposition differs",
            ),
        )
    return dict(pred=rec["pred"], states=states, max_abs=maximum)


def initialize(root, reference, context, soda, cmip, directory):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker thread count differs")
    _CTX = SimpleNamespace(
        root=root,
        reference=reference,
        context=context,
        soda=soda,
        cmip=cmip,
        soda_geom=compile_grid(torch.from_numpy(soda.wet.copy())),
        member_geom=compile_grid(torch.from_numpy(cmip.wet.copy())),
        proxies=old.geographic_proxies(soda),
        directory=directory,
    )


def job_cells(job):
    return [
        (group, task)
        for group in SHAPES
        for task in old.job_tasks(job)
        if task[1] in fit.group_leads(group)
    ]


def replay_job(job):
    d = _CTX
    _, season, lead = job
    inputs = {"main": main_inputs(d.soda, lead, season)}
    if lead in fit.PROBE:
        inputs["members"] = member_inputs(d.cmip, lead, season)
    records = {}
    for group, task in job_cells(job):
        ident = group + "/" + raw.identity(task)
        try:
            records[ident] = replay_cell(d, group, task, inputs[group])
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            raise ValueError(f"{ident}: {exc}") from exc
    sha = old.write_seal(
        d.directory,
        old.job_name(job),
        dict(version=1, binding=d.context.binding, job=list(job), cells=records),
    )
    print(f"Forecast replay {old.job_name(job)}: {len(records)} cells", flush=True)
    return job, sha


def checked_job(root, reference, context, directory, job, verify_artifacts):
    doc, sha = inner.seal(directory, old.job_name(job))
    same(
        doc,
        dict(version=1, binding=context.binding, job=list(job), cells=doc["cells"]),
        "job binding differs",
    )
    expected = {group + "/" + raw.identity(task): (group, task) for group, task in job_cells(job)}
    need(set(doc["cells"]) == set(expected), "job coverage differs")
    for ident, (group, task) in expected.items():
        rec = doc["cells"][ident]
        need(set(rec) == {"pred", "states", "max_abs"}, "invalid forecast replay evidence")
        assert_error(rec["max_abs"])
        need(
            raw.digest_ok(rec["pred"])
            and len(rec["states"]) == 8
            and all(
                isinstance(v, list) and len(v) == 2 and all(raw.digest_ok(h) for h in v)
                for v in rec["states"]
            ),
            "invalid forecast state evidence",
        )
        if verify_artifacts:
            found, _ = read_forecast(root, group, task, context)
            same(rec["pred"], found["pred"], "prediction archive changed after replay")
            files, _, _ = weight_files(root, reference, context, group, task)
            for (arm, ep), (file_sha, _) in zip(product(ARMS, PRE), rec["states"]):
                path, expected_sha = files[arm, ep]
                same(file_sha, expected_sha, "reviewed checkpoint differs")
                audit.signed(path, file_sha)
    return sha, doc["cells"]


def summarize(cells):
    need(bool(cells), "empty forecast review partition")
    states = [pair for rec in cells.values() for pair in rec["states"]]
    need(
        len({v[0] for v in states}) == len({v[1] for v in states}) == len(states),
        "duplicate reviewed weights",
    )
    return dict(
        main=sum(k.startswith("main/") for k in cells),
        members=sum(k.startswith("members/") for k in cells),
        max_abs=max(v["max_abs"] for v in cells.values()),
    )


def collect_part(root, reference, context, part, verify_artifacts):
    jobs = old.jobs_for(part, PARTS)
    directory = root / "forecast_parts" / f"p{part}"
    need(directory.is_dir() and not directory.is_symlink(), "invalid forecast review partition")
    expected = {f"{old.job_name(job)}.{suffix}" for job in jobs for suffix in ("sha256", "json")}
    need(old.review_members(directory) == expected, "partition job coverage differs")
    groups, cells = {}, {}
    for job in jobs:
        sha, found = checked_job(root, reference, context, directory, job, verify_artifacts)
        need(not set(cells) & set(found), "duplicate partition cells")
        cells.update(found)
        groups[old.job_name(job)] = sha
    return dict(
        version=1, part=part, parts=PARTS, binding=context.binding, groups=groups, **summarize(cells)
    ), cells


def check_paths(paths):
    need(all(p.is_dir() and not p.is_symlink() for p in paths), "missing or linked run/source directory")
    need(
        all(
            a != b and a not in b.parents and b not in a.parents
            for a, b in combinations(map(Path.resolve, paths), 2)
        ),
        "overlapping run/source paths",
    )


def run(root, previous, reference, data, workers, part, parts):
    old.configure_environment()
    root, previous, reference, data = map(Path, (root, previous, reference, data))
    check_paths((root, previous, reference, data))
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    jobs = old.jobs_for(part, parts)
    context = attest(root, previous, reference)
    outer.check_calendar()
    soda = old.checked_source(data, context.protocol)
    cmip = fit.source_archive(data, context.protocol)
    for a in vars(soda).values():
        a.setflags(write=False)
    parent = old.dir_path(root / "forecast_parts")
    directory = old.dir_path(parent / f"p{part}")
    pending = []
    for job in jobs:
        if old.complete_seal(directory, old.job_name(job)):
            checked_job(root, reference, context, directory, job, True)
        else:
            pending.append(job)
    args = root, reference, context, soda, cmip, directory
    if workers == 1:
        initialize(*args)
        for job in pending:
            replay_job(job)
    elif pending:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize,
            initargs=args,
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            for expected, (job, sha) in zip(pending, pool.map(replay_job, pending, chunksize=1)):
                need(job == expected and raw.digest_ok(sha), "worker job differs")
    same(attest(root, previous, reference).binding, context.binding, "forecast review inputs changed")
    doc, _ = collect_part(root, reference, context, part, False)
    old.write_seal(parent, f"p{part}", doc)
    return doc


def close(root, previous, reference):
    old.configure_environment()
    root, previous, reference = map(Path, (root, previous, reference))
    check_paths((root, previous, reference))
    context = attest(root, previous, reference)
    directory = root / "forecast_parts"
    need(directory.is_dir() and not directory.is_symlink(), "forecast review partitions missing")
    need(
        old.review_members(directory)
        == {f"p{i}{suffix}" for i in range(PARTS) for suffix in ("", ".json", ".sha256")},
        "unexpected forecast review partitions",
    )
    parts, cells = {}, {}
    for part in range(PARTS):
        recorded, sha = inner.seal(directory, f"p{part}")
        doc, found = collect_part(root, reference, context, part, True)
        same(recorded, doc, "forecast partition summary differs")
        need(not set(cells) & set(found), "overlapping forecast partitions")
        cells.update(found)
        parts[f"p{part}"] = sha
    need(set(cells) == fit.index_keys(), "forecast review coverage differs")
    counts = summarize(cells)
    need(counts["main"] == 3960 and counts["members"] == 1080, "forecast review counts differ")
    same(
        attest(root, previous, reference).binding,
        context.binding,
        "forecast review inputs changed during closure",
    )
    result = dict(version=1, **context.binding, parts=parts, **counts)
    old.write_seal(root, "forecast_review", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("run", "close"):
        q = sub.add_parser(stage)
        for name in ("root", "previous", "reference"):
            q.add_argument(f"--{name}", type=Path, required=True)
        if stage == "run":
            q.add_argument("--data", type=Path, required=True)
            q.add_argument("--workers", type=int, choices=range(1, 9), required=True)
            q.add_argument("--part", type=int, required=True)
            q.add_argument("--parts", type=int, choices=(PARTS,), required=True)
    args = parser.parse_args(argv)
    try:
        if args.stage == "run":
            old.resource_check(args.workers)
            doc = run(
                args.root, args.previous, args.reference, args.data, args.workers, args.part, args.parts
            )
        else:
            doc = close(args.root, args.previous, args.reference)
        print(
            f"Forecast {args.stage} PASS main={doc['main']} members={doc['members']} max_abs={doc['max_abs']:.9g}",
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
        print(f"Forecast {args.stage} FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
