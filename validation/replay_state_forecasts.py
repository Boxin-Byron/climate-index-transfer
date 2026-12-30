"""Independently replay the physical-state forecasts and signed interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import multiprocessing
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from validation import check_state_fit as fit

import numpy as np


audit, raw, inner, outer = fit.audit, fit.raw, fit.inner, fit.outer
reference, rank_inner = fit.reference, fit.rank_inner
need, same, hashes = fit.need, fit.same, fit.hashes
MODELS, LEADS, SEASONS, SEEDS, PRE = fit.MODELS, fit.LEADS, fit.SEASONS, fit.SEEDS, fit.PRE
ARMS, PROBE_LEADS = reference.ARMS, fit.PROBE_LEADS
REPO = fit.REPO
CHECKER = "validation/replay_state_forecasts.py"
DEPENDENCIES = tuple(sorted(set(("validation/check_state_fit.py", *fit.DEPENDENCIES))))
CODE = ("ocean_state/predict.py", "ocean_geo/attribution.py")
JOBS, PARTS, TOL = tuple(product(LEADS, SEASONS)), 4, 1e-5
SODA_SPANS = ((11, 52), (57, 72), (77, 100))
CORNERS = tuple(product((1, -1), repeat=2))
SHAPES = dict(
    truth=(79,),
    fit_truth=(70,),
    persistence=(23,),
    coords=(79, 6),
    p=(79,),
    reference=(2,),
    components=(3, 5, 5, 2, 3, 79),
    thermal=(3, 5, 5, 2, 4, 23),
    exchange=(3, 5, 5, 2, 38),
    alpha=(3, 5, 5),
    cal_y=(6, 88),
    cal_p=(6, 88),
    cal=(3, 5, 2, 6, 88),
)
MEMBER_SHAPES = dict(src_y=(21, 115), src_p=(21, 115), src=(3, 5, 5, 2, 21, 115))
SAMPLE_FIELDS = ("x", "coords", "raw", "relative", "member", "truth")
_CTX = None


def identity(job):
    lead, season = job
    need(job in JOBS, "invalid lead/season")
    return f"L{lead:02d}/S{season:02d}"


def job_name(job):
    return identity(job).replace("/", "_")


def jobs_for(part, parts=PARTS):
    need(type(part) is int and parts == PARTS and 0 <= part < parts, "invalid forecast partition")
    return JOBS[part::parts]


def shapes(lead):
    return {**SHAPES, **(MEMBER_SHAPES if lead in PROBE_LEADS else {})}


def frozen_epoch(model, lead):
    return 4 if model in ("B", "C") and lead <= 6 else 1


def assert_error(value, tol=TOL):
    need(type(value) in (int, float) and 0 <= value <= tol, "invalid forecast review error")


def check_paths(*paths):
    need(all(p.is_dir() and not p.is_symlink() for p in paths), "missing or linked run/source directory")
    need(
        all(
            a != b and a not in b.parents and b not in a.parents
            for a, b in combinations(map(Path.resolve, paths), 2)
        ),
        "overlapping run/source paths",
    )


def output_tree(root):
    top = root / "outputs"
    raw.exact_children(top, (f"L{lead:02d}" for lead in LEADS))
    for lead in LEADS:
        directory = top / f"L{lead:02d}"
        expected = {f"S{season:02d}" for season in SEASONS}
        seen = set()
        for path in directory.iterdir():
            need(not path.is_symlink(), "linked forecast artifact")
            if path.name in expected:
                need(path.is_dir(), "invalid forecast directory")
                seen.add(path.name)
            else:
                lock = re.fullmatch(r"\.(S\d{2})\.lock", path.name)
                failed = re.fullmatch(r"\.(S\d{2})(?:\.work)?\.failed\.\d+", path.name)
                need(
                    (lock and lock[1] in expected and path.is_file())
                    or (failed and failed[1] in expected and path.is_dir()),
                    "unexpected forecast sidecar",
                )
        need(seen == expected, "incomplete forecast seasons")


def attest(root, previous):
    context = fit.attest(root, previous)
    review, fh = inner.seal(root, "fit_review")
    same(
        review,
        dict(
            version=1,
            design=context.dh,
            selection=context.sh,
            checker=hashes(("validation/check_state_fit.py",))["validation/check_state_fit.py"],
            dependencies=hashes(fit.DEPENDENCIES),
            cells=fit.CELLS,
            states=fit.STATES,
            max_abs=review["max_abs"],
        ),
        "fit review binding differs",
    )
    assert_error(review["max_abs"], fit.TOL)
    repeat, rh = inner.seal(root, "repeat_review")
    same(repeat, dict(version=1, selection=context.sh, fits=33, states=66), "repeat review binding differs")
    control = dict(
        design=context.dh, selection=context.sh, fit_review=fh, repeat_review=rh, code=hashes(CODE)
    )
    forecast, sha = inner.seal(root, "forecasts")
    index = forecast["index"]
    same(forecast, dict(version=1, control=control, index=index), "forecast seal differs")
    rank_inner.index_check(index, {identity(job) for job in JOBS})
    output_tree(root)
    binding = dict(forecasts=sha, checker=hashes((CHECKER,))[CHECKER], dependencies=hashes(DEPENDENCIES))
    return SimpleNamespace(fit=context, control=control, index=index, binding=binding)


def receipt(root, control, index, lead, season):
    ident = identity((lead, season))
    folder = Path(root) / "outputs" / ident
    for directory in (folder, folder.parent, folder.parent.parent):
        need(directory.is_dir() and not directory.is_symlink(), "invalid forecast directory")
    need({p.name for p in folder.iterdir()} == {"done.json", "pred.npz"}, "unexpected prediction artifacts")
    rec = inner.signed_json(folder / "done.json", index[ident])
    same(rec, dict(version=1, id=ident, control=control, pred=rec["pred"]), "prediction receipt differs")
    need(raw.digest_ok(rec["pred"]), "invalid prediction digest")
    return folder, rec


def read_result(root, control, index, lead, season):
    """Return authenticated finite float64 arrays with the registered cell shapes."""
    folder, rec = receipt(root, control, index, lead, season)
    result = outer.signed_arrays(folder / "pred.npz", rec["pred"], shapes(lead))
    verify_controls(result, lead)
    return result


def soda_archive(data, protocol):
    records = raw.verify_sources(data, REPO, ("SODA",))
    same(
        {name: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for name, v in records.items()},
        {name: protocol["raw"][name] for name in records},
        "raw SODA receipt differs",
    )
    soda = inner.load_source(data, "SODA")
    same(raw.archive_fingerprint(soda, "SODA"), protocol["archives"]["SODA"], "decoded SODA differs")
    for name in ("fields", "labels", "wet", "lat", "lon"):
        getattr(soda, name).setflags(write=False)
    return soda


def merge_samples(samples, names=SAMPLE_FIELDS):
    return SimpleNamespace(**{name: np.concatenate([getattr(s, name) for s in samples]) for name in names})


def subset(data, selection, names=SAMPLE_FIELDS):
    return SimpleNamespace(**{name: getattr(data, name)[selection] for name in names})


def changed(source, data, offset, paired=False):
    """Apply the prescribed float32 temperature offset then independently project the changed fields."""
    offset = np.asarray(offset, dtype=np.float32)
    x = data.x + offset
    background = data.background + offset[:, 0] if paired else data.background
    need(np.array_equal(x[..., ~source.wet[0]], data.x[..., ~source.wet[0]]), "perturbed dry cell")
    coords, remainder, relative = reference.project(x, background, source, data.member)
    return SimpleNamespace(x=x, coords=coords, raw=remainder, relative=relative, member=data.member)


def thermal_inputs(source, data):
    patterns, _ = reference.basis(source, 0)
    result = []
    for variation in (np.full(3, 0.2), np.array([-0.1, 0.0, 0.1])):
        corners = []
        for h, d in CORNERS:
            shift = 0.2 * h * patterns[1] + d * variation[:, None, None, None] * patterns[2]
            corners.append(changed(source, data, shift[None]))
        result.append(corners)
    return result


def exchange_inputs(source, data):
    """Exchange the observed later-minus-earlier complementary mean between both periods."""
    need(len(data.x) == 38, "unexpected exchange calendar")
    delta = data.raw[15:].mean((0, 1), dtype=np.float64) - data.raw[:15].mean((0, 1), dtype=np.float64)
    offset = np.where(np.arange(38)[:, None, None, None, None] < 15, delta, -delta)
    out = [changed(source, data, offset), changed(source, data, offset, paired=True)]
    inner.near(out[0].coords, data.coords, TOL, "exchange changes resolved state")
    inner.near(out[1].relative, data.relative, TOL, "paired exchange changes relative field")
    return out


def soda_inputs(source, lead, season):
    data = merge_samples(
        [reference.fields(source, (0,), span, lead, season) for span in SODA_SPANS],
        (*SAMPLE_FIELDS, "background"),
    )
    _, weights = reference.basis(source, 0)
    persistence = np.einsum("bchw,chw->b", data.x[-23:, -1].astype(np.float64), weights[0])
    fields = (*SAMPLE_FIELDS, "background")
    thermal = thermal_inputs(source, subset(data, slice(-23, None), fields))
    exchange = exchange_inputs(source, subset(data, slice(-38, None), fields))
    interventions = merge_samples(
        [v for corner_set in thermal for v in corner_set] + exchange,
        ("x", "coords", "raw", "relative", "member"),
    )
    return SimpleNamespace(
        main=data,
        truth=source.labels[0, 2:72, season - 1].astype(np.float64),
        persistence=persistence,
        interventions=interventions,
    )


def source_inputs(source, lead, season):
    """Compute the CMIP5 fields once per member and reuse every selected sample across all weights."""
    train_x, train_y = [], []
    cal_samples, member_samples = [], []
    for m in range(21):
        rows = reference.fields(source, (m,), (11, 141), lead, season)
        train_x.append(rows.coords)
        train_y.append(rows.truth)
        if m in fit.CAL:
            cal_samples.append(subset(rows, slice(0, 88)))
        if lead in PROBE_LEADS:
            member_samples.append(subset(rows, np.r_[0:88, 103:130]))
    coords, truth = np.asarray(train_x), np.asarray(train_y)
    stats = {}
    for group, (ids, (_, end)) in fit.RUNS.items():
        if lead not in fit.group_leads(group):
            continue
        x = coords[list(ids), : end - 11].reshape(-1, 6)
        y = truth[list(ids), : end - 11].ravel()
        theta = reference.ridge(x, y)
        stats[group] = dict(theta=theta, reference=np.array([y.mean(), anchor(x, theta).std()]))
    cal = merge_samples(cal_samples)
    members = merge_samples(member_samples) if member_samples else None
    return stats, cal, members


def anchor(coords, theta):
    return theta[0] + coords @ theta[1:]


def components(net, arm, data, geom):
    values = data.x if arm == "R" else data.raw if arm in ("U", "UG") else data.relative
    return reference.forward(net, arm, values, data.coords, geom, data.member)


def full_prediction(net, arm, data, geom, theta):
    bare = components(net, arm, data, geom).sum(axis=0)
    return bare if arm == "R" else bare + anchor(data.coords, theta)


def mixed(values):
    need(values.shape[-2] == 4, "missing four intervention corners")
    return values[..., 0, :] - values[..., 1, :] - values[..., 2, :] + values[..., 3, :]


def diagnostics(net, arm, data, geom, theta, baseline):
    values = full_prediction(net, arm, data.interventions, geom, theta)
    thermal = values[:184].reshape(2, 4, 23)
    exchange = values[184:].reshape(2, 38)
    alpha = float(net.gate[0].detach()) if arm.endswith("G") else 0.0
    if arm != "R":
        target = np.zeros((2, 23), dtype=np.float64)
        heat = data.main.coords[-23:, 1]
        target[1] = 0.4 * alpha * (np.tanh(heat + 0.2) - np.tanh(heat - 0.2))
        inner.near(mixed(thermal), target, TOL, "thermal four-corner response differs from equation")
    if arm in ("V", "VG"):
        inner.near(exchange[1], baseline[-38:], TOL, "paired exchange forecast differs")
    return thermal, exchange, alpha


def verify_controls(arrays, lead):
    need(
        np.array_equal(arrays["truth"][:56], arrays["fit_truth"][np.r_[9:50, 55:70]])
        and arrays["reference"][1] > 0,
        "wrong development labels or anchor scale",
    )
    need(
        not arrays["alpha"][:, (0, 1, 3)].any() and not arrays["components"][:, (0, 1, 3), :, :, 1:].any(),
        "unexpected heat gate contribution",
    )
    response = mixed(arrays["thermal"])
    heat = arrays["coords"][-23:, 1]
    expected = 0.4 * arrays["alpha"][..., None] * (np.tanh(heat + 0.2) - np.tanh(heat - 0.2))
    inner.near(
        response[:, 1:, :, 0], np.zeros_like(expected[:, 1:]), TOL, "saved static mixed response differs"
    )
    inner.near(response[:, 1:, :, 1], expected[:, 1:], TOL, "saved dynamic mixed response differs")
    for m, model in enumerate(MODELS):
        e = PRE.index(frozen_epoch(model, lead))
        baseline = arrays["components"][m, 3:, :, e, :, -38:].sum(axis=2) + arrays["p"][-38:]
        inner.near(arrays["exchange"][m, 3:, :, 1], baseline, TOL, "saved paired relative forecast differs")


def fit_tasks(job):
    lead, season = job
    return {
        group + "/" + raw.identity((model, lead, season, seed)): (group, (model, lead, season, seed))
        for group in fit.RUNS
        if lead in fit.group_leads(group)
        for model, seed in product(MODELS, SEEDS)
    }


def compare(saved, actual):
    need(set(saved) == set(actual), "forecast field coverage differs")
    errors = []
    for name in saved:
        if name in ("truth", "fit_truth", "cal_y", "src_y"):
            need(np.array_equal(saved[name], actual[name]), f"archive labels differ: {name}")
        else:
            errors.append(inner.near(saved[name], actual[name], TOL, f"forecast {name} differs"))
    return max(errors, default=0.0)


def replay_cell(d, job):
    lead, season = job
    folder, rec = receipt(d.root, d.context.control, d.context.index, lead, season)
    saved = outer.signed_arrays(folder / "pred.npz", rec["pred"], shapes(lead))
    verify_controls(saved, lead)
    soda = soda_inputs(d.soda, lead, season)
    stats, cal, members = source_inputs(d.cmip, lead, season)
    result = {name: np.full(shape, np.nan, dtype=np.float64) for name, shape in shapes(lead).items()}
    result.update(
        truth=soda.main.truth,
        fit_truth=soda.truth,
        persistence=soda.persistence,
        coords=soda.main.coords,
        reference=stats["main"]["reference"],
        p=anchor(soda.main.coords, stats["main"]["theta"]),
        cal_y=cal.truth.reshape(6, 88),
        cal_p=anchor(cal.coords, stats["inner"]["theta"]).reshape(6, 88),
    )
    if members is not None:
        result.update(
            src_y=members.truth.reshape(21, 115),
            src_p=anchor(members.coords, stats["members"]["theta"]).reshape(21, 115),
        )
    verified, cache, maximum = {}, {}, 0.0
    for ident, (group, task) in fit_tasks(job).items():
        model, _, _, seed = task
        m, j = MODELS.index(model), SEEDS.index(seed)
        folder, manifest, summary = fit.read_fit(d.root, d.context.fit, group, task)
        maximum = max(maximum, fit.verify_statistics(stats[group], summary))
        pair = (summary["theta"], summary["reference"])
        if group not in cache:
            cache[group] = pair
        need(all(np.array_equal(a, b) for a, b in zip(cache[group], pair)), "unpaired fit anchor")
        theta = stats[group]["theta"]
        entries = []
        for arm in fit.ARMS[group]:
            a = ARMS.index(arm)
            net = reference.initial(task, arm)
            initial = rank_inner.initial_digest(net)
            same(initial, manifest["initial"][arm], "forecast initialization differs")
            size = sum(v.numel() * (2 if v.is_complex() else 1) for v in net.parameters())
            need(
                size == inner.PARAMS[model] + 64 + (5 if arm.endswith("G") else 0),
                "incorrect parameter count",
            )
            for e, epoch in enumerate(PRE):
                name = f"{arm}{epoch}.pt"
                sha = manifest["files"][name]
                state = rank_inner.checkpoint(net, folder / name, sha)
                entries.append([initial, sha, state])
                if group == "inner":
                    result["cal"][m, j, e] = (
                        components(net, arm, cal, d.member_geom).sum(axis=0).reshape(6, 88)
                    )
                elif group == "members":
                    result["src"][m, a, j, e] = full_prediction(
                        net, arm, members, d.member_geom, theta
                    ).reshape(21, 115)
                else:
                    value = components(net, arm, soda.main, d.soda_geom)
                    result["components"][m, a, j, e] = value
                    if epoch == frozen_epoch(model, lead):
                        baseline = value.sum(axis=0) + (0 if arm == "R" else result["p"])
                        t, ex, alpha = diagnostics(net, arm, soda, d.soda_geom, theta, baseline)
                        result["thermal"][m, a, j], result["exchange"][m, a, j] = t, ex
                        result["alpha"][m, a, j] = alpha
        verified[ident] = dict(fit=d.context.fit.index[ident], states=entries)
    return dict(
        receipt=d.context.index[identity(job)],
        pred=rec["pred"],
        fits=verified,
        max_abs=max(maximum, compare(saved, result)),
    )


def initialize(root, context, soda, cmip, directory):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "incorrect worker thread count")
    _CTX = SimpleNamespace(
        root=root,
        context=context,
        soda=soda,
        cmip=cmip,
        directory=directory,
        soda_geom=compile_grid(torch.from_numpy(soda.wet.copy())),
        member_geom=compile_grid(torch.from_numpy(cmip.wet.copy())),
    )


def replay_job(job):
    d = _CTX
    try:
        value = replay_cell(d, job)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
        raise ValueError(f"forecast {identity(job)}: {exc}") from exc
    sha = outer.write_seal(
        d.directory,
        job_name(job),
        dict(version=1, binding=d.context.binding, job=list(job), evidence=value),
    )
    print(f"forecast replay {identity(job)}: max_abs={value['max_abs']:.9g}", flush=True)
    return job, sha


def checked_job(root, context, directory, job, verify_weights):
    doc, sha = inner.seal(directory, job_name(job))
    found = doc["evidence"]
    same(
        doc,
        dict(version=1, binding=context.binding, job=list(job), evidence=found),
        "forecast job seal differs",
    )
    need(set(found) == {"receipt", "pred", "fits", "max_abs"}, "invalid cell evidence")
    assert_error(found["max_abs"])
    lead, season = job
    folder, rec = receipt(root, context.control, context.index, lead, season)
    same(found["receipt"], context.index[identity(job)], "reviewed forecast receipt differs")
    same(found["pred"], rec["pred"], "reviewed prediction differs")
    audit.signed(folder / "pred.npz", rec["pred"])
    expected = fit_tasks(job)
    need(set(found["fits"]) == set(expected), "forecast fit coverage differs")
    for ident, (group, task) in expected.items():
        item = found["fits"][ident]
        need(set(item) == {"fit", "states"}, "invalid fit evidence")
        same(item["fit"], context.fit.index[ident], "reviewed fit receipt differs")
        folder, manifest, _ = fit.read_fit(root, context.fit, group, task)
        order = list(product(fit.ARMS[group], PRE))
        need(len(item["states"]) == len(order), "checkpoint coverage differs")
        for (arm, epoch), state in zip(order, item["states"]):
            need(
                isinstance(state, list) and len(state) == 3 and all(raw.digest_ok(x) for x in state),
                "invalid checkpoint evidence",
            )
            initial, file_sha, _ = state
            name = f"{arm}{epoch}.pt"
            same(initial, manifest["initial"][arm], "reviewed initialization differs")
            same(file_sha, manifest["files"][name], "reviewed checkpoint differs")
            if verify_weights:
                audit.signed(folder / name, file_sha)
    return sha, found


def summarize(cells):
    fits, files, tensors = set(), set(), set()
    maximum = 0.0
    for item in cells.values():
        maximum = max(maximum, item["max_abs"])
        for ident, rec in item["fits"].items():
            need(ident not in fits, "duplicate reviewed fit")
            fits.add(ident)
            for _, file_sha, state_sha in rec["states"]:
                need(file_sha not in files and state_sha not in tensors, "duplicate reviewed checkpoint")
                files.add(file_sha)
                tensors.add(state_sha)
    return dict(cells=len(cells), states=len(files), max_abs=maximum), fits


def collect_part(root, context, part, verify_weights):
    jobs = jobs_for(part)
    directory = root / "forecast_parts" / f"p{part}"
    need(directory.is_dir() and not directory.is_symlink(), "invalid forecast review partition")
    need(
        outer.review_members(directory)
        == {f"{job_name(job)}.{ext}" for job in jobs for ext in ("json", "sha256")},
        "partition job coverage differs",
    )
    index, cells = {}, {}
    for job in jobs:
        sha, found = checked_job(root, context, directory, job, verify_weights)
        index[identity(job)], cells[identity(job)] = sha, found
    summary, _ = summarize(cells)
    return dict(version=1, binding=context.binding, part=part, parts=PARTS, index=index, **summary), cells


def collect_all(root, context, verify_weights):
    directory = root / "forecast_parts"
    need(directory.is_dir() and not directory.is_symlink(), "missing forecast review partitions")
    need(
        outer.review_members(directory)
        == {f"p{i}{suffix}" for i in range(PARTS) for suffix in ("", ".json", ".sha256")},
        "unexpected forecast review partitions",
    )
    parts, cells = {}, {}
    for part in range(PARTS):
        name = f"p{part}"
        recorded, sha = inner.seal(directory, name)
        current, found = collect_part(root, context, part, verify_weights)
        same(recorded, current, "forecast partition summary differs")
        need(not set(cells) & set(found), "overlapping forecast review partitions")
        cells.update(found)
        parts[name] = sha
    summary, fits = summarize(cells)
    need(
        set(cells) == set(context.index)
        and fits == set(context.fit.index)
        and summary["cells"] == len(JOBS)
        and summary["states"] == fit.STATES,
        "incomplete forecast review",
    )
    return dict(version=1, **context.binding, parts=parts, **summary)


def run(root, previous, data, workers, part, parts=PARTS):
    root, previous, data = map(Path, (root, previous, data))
    check_paths(root, previous, data)
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    jobs = jobs_for(part, parts)
    context = attest(root, previous)
    soda, cmip = soda_archive(data, context.fit.protocol), fit.source_archive(data, context.fit.protocol)
    parent = outer.dir_path(root / "forecast_parts")
    directory = outer.dir_path(parent / f"p{part}")
    pending = []
    for job in jobs:
        if outer.complete_seal(directory, job_name(job)):
            checked_job(root, context, directory, job, True)
        else:
            pending.append(job)
    args = root, context, soda, cmip, directory
    if workers == 1 and pending:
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
                need(job == expected and raw.digest_ok(sha), "unexpected worker result")
    same(attest(root, previous).binding, context.binding, "review inputs changed during replay")
    doc, _ = collect_part(root, context, part, False)
    outer.write_seal(parent, f"p{part}", doc)
    return doc


def close(root, previous, data):
    root, previous, data = map(Path, (root, previous, data))
    check_paths(root, previous, data)
    context = attest(root, previous)
    doc = collect_all(root, context, True)
    same(attest(root, previous).binding, context.binding, "review inputs changed during closure")
    outer.write_seal(root, "forecast_review", doc)
    return doc


def read_all(root, previous):
    """Authenticate all cell receipts, reviewed state identities and partition seals."""
    root, previous = map(Path, (root, previous))
    check_paths(root, previous)
    context = attest(root, previous)
    review, sha = inner.seal(root, "forecast_review")
    same(review, collect_all(root, context, False), "forecast review binding differs")
    same(attest(root, previous).binding, context.binding, "forecast review inputs changed")
    return context.control, context.index, context.binding["forecasts"], sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("run", "close"):
        q = sub.add_parser(stage)
        for name in ("root", "previous", "data"):
            q.add_argument(f"--{name}", type=Path, required=True)
        if stage == "run":
            q.add_argument("--workers", type=int, choices=range(1, 9), default=1)
            q.add_argument("--part", type=int, choices=range(PARTS), required=True)
            q.add_argument("--parts", type=int, choices=(PARTS,), default=PARTS)
    args = parser.parse_args(argv)
    try:
        outer.resource_check(args.workers if args.stage == "run" else 1)
        doc = (
            run(args.root, args.previous, args.data, args.workers, args.part, args.parts)
            if args.stage == "run"
            else close(args.root, args.previous, args.data)
        )
        print(
            f"forecast {args.stage} PASS cells={doc['cells']} states={doc['states']} max_abs={doc['max_abs']:.9g}",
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
        print(f"forecast FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
