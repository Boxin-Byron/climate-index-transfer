"""Independently replay matched SODA outer forecasts and readout interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from validation import replay_geo_outer as old
from validation import replay_rank_inner as rank_inner


inner, raw, audit = old.inner, old.raw, old.audit
need, same = old.need, old.same
RANKS = (2, 4, 8)
REPO = old.REPO
SHAPES = dict(
    forecast=(23,),
    truncated=(23,),
    singular=(8,),
    interventions=(8, 4, 23),
    projection_ss=(2, 2),
    thermal=(6, 23),
    thermal_cut=(6, 23),
    checks=(3,),
)
ARRAYS = dict(truth=(23,), persistence=(23,), **{k: (3, *v) for k, v in SHAPES.items()})
CHECK_TOLS = (1e-5, 1e-6, 1e-5)
CHECKER_CODE = tuple(
    sorted(old.CHECKER_CODE | {"validation/replay_rank_inner.py", "validation/replay_rank_outer.py"})
)
OUTER_CODE = ("ocean_rank/evaluate.py", "ocean_rank/probes.py", "validation/replay_rank_inner.py")
_CTX = None


def proxies(source):
    import numpy as np

    weight, thermal = old.geographic_proxies(source)
    lat = source.lat.astype(np.float64)[:, None]
    lon = source.lon.astype(np.float64)[None, :] % 360
    common = source.wet[0, 0] & source.wet[0, 1]
    area = np.broadcast_to(np.cos(np.deg2rad(lat)), common.shape)
    west = common & (abs(lat) <= 5) & (lon >= 120) & (lon <= 150)
    east = common & (abs(lat) <= 5) & (lon >= 155) & (lon <= 185)
    aw, ae = area[west].sum(), area[east].sum()
    need(aw > 0 and ae > 0, "empty western contrast support")
    pattern = west.astype(float) / aw - east.astype(float) / ae
    pattern /= np.sqrt(np.sum(area * pattern**2) / (aw + ae))
    need(abs(np.sum(area * pattern)) < 1e-12 and np.isfinite(pattern).all(), "invalid western contrast")
    return weight, thermal + (pattern,)


def spatial_operator(geom, pattern):
    """Reconstruct G and the nonzero native-induced block contrast after masking."""
    import numpy as np

    wet = geom.common[0].numpy().ravel()
    area = geom.area.double().numpy().ravel() * wet
    index = geom.block_index.numpy()
    native = pattern.ravel()
    need(not np.any(native[~wet]), "western contrast outside common wet mask")
    blocks = np.bincount(index, weights=area, minlength=302)
    region = np.stack(
        [
            np.bincount(index, weights=area * member, minlength=302)
            for member in geom.region_membership.numpy().reshape(8, -1)
        ]
    )
    inner.near(blocks, geom.block_area[0].double().numpy(), 1e-5, "block area mismatch")
    inner.near(region, geom.region_block_area[0].double().numpy(), 1e-5, "region area mismatch")
    sums = region.sum(axis=1, keepdims=True)
    g = np.divide(region, sums, out=np.zeros_like(region), where=sums > 0)
    block = np.divide(
        np.bincount(index, weights=area * native, minlength=302),
        blocks,
        out=np.zeros_like(blocks),
        where=blocks > 0,
    )
    need(np.any(block > 0) and np.any(block < 0), "masked block contrast vanished")
    d = np.broadcast_to(block[:, None], (302, 24))
    regional = g @ d
    need(np.max(np.abs(regional)) <= CHECK_TOLS[1], "western contrast outside the spatial null space")
    return g, d, regional


def readout_matrix(net, rank):
    import numpy as np

    p = net.location_projection.weight.detach().double().numpy()
    v = net.readout.weight.detach().double().numpy()
    need(p.shape == (rank, 24) and v.shape == (1, 8 * rank), "unexpected rank parameters")
    m = v.reshape(8, rank) @ p
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    cut = (u[:, :2] * s[:2]) @ vh[:2]
    need((s[rank:] <= 1e-12 * max(1.0, s[0])).all(), "matrix exceeds its registered rank")
    need(
        np.allclose(np.sum((m - cut) ** 2), np.sum(s[2:] ** 2), rtol=1e-10, atol=1e-12),
        "invalid best rank-two approximation",
    )
    return m, cut, s


def reconstruct(net, pair, geometry, operator, m, cut):
    """Evaluate the shared network definition and separately contract its full effective weights."""
    import numpy as np

    tokens = net.attention(net.temporal(*pair) * geometry.block_valid.unsqueeze(-1), geometry)
    features = geometry.readout(net.location_projection(tokens)).flatten(1)
    original = net.readout(features)[:, 0].double().numpy()
    state = operator @ tokens.double().numpy()
    bias = float(net.readout.bias.item())
    full = np.einsum("nrc,rc->n", state, m) + bias
    truncated = np.einsum("nrc,rc->n", state, cut) + bias
    error = inner.near(original, full, CHECK_TOLS[0], "full effective matrix forecast differs")
    return original, truncated, error


def replay_net(net, rank, xfit, xval, geom, thermal, spatial, prior=None):
    import numpy as np
    import torch

    operator, d, regional = spatial
    cache = {}
    g = old.masks_for(geom, 23, cache)
    m, cut, singular = readout_matrix(net, rank)
    need(not net.training and len(xfit) == 70 and len(xval) == 23, "unexpected outer replay inputs")
    with torch.no_grad():
        pair = net.branches(torch.from_numpy(xval), g)
        forecast, truncated, error = reconstruct(net, pair, g, operator, m, cut)
        if prior is None:
            fit = old.pair_batches(net, xfit, geom, (slice(0, 32), slice(32, 64), slice(64, 70)), cache)
            f0, f1 = (v.numpy() for v in fit)
            v0, v1 = (v.numpy() for v in pair)
            local, q0 = old.projected_residual(f1, f0, v1, v0)
            second, q1 = old.projected_residual(f0, f1, v0, v1)
            projection_ss = np.stack((q0, q1))
            interventions = np.empty((8, 4, 23), dtype=np.float64)
            for i in range(len(old.PATHS)):
                for j in (0, 2):
                    a = old.changed_pair(pair, (local, second), i, old.SHIFTS[j])
                    b = old.changed_pair(pair, (local, second), i, old.SHIFTS[j + 1])
                    joined = tuple(torch.cat((x, y)) for x, y in zip(a, b))
                    values = net.readout(net.features(*joined, old.masks_for(geom, 46, cache)))[:, 0]
                    interventions[i, j : j + 2] = values.numpy().reshape(2, 23)
        else:
            interventions, projection_ss = prior["interventions"], prior["projection_ss"]
        perturbed, perturbed_cut = [], []
        for pattern in thermal:
            for sign in (1, -1):
                x = xval.copy()
                x[:, :, 1] += (sign * 0.2 * pattern).astype(np.float32)
                need(np.array_equal(x[:, :, 0], xval[:, :, 0]), "thermal perturbation changes SST")
                need(
                    np.array_equal(
                        x[:, :, 1, ~geom.wet[0, 1].numpy()], xval[:, :, 1, ~geom.wet[0, 1].numpy()]
                    ),
                    "thermal perturbation changes dry cells",
                )
                f, t, diff = reconstruct(net, net.branches(torch.from_numpy(x), g), g, operator, m, cut)
                perturbed.append(f)
                perturbed_cut.append(t)
                error = max(error, diff)
        # Exercise the actual shared readout on the nonzero masked block contrast.
        actual = geom.readout(torch.from_numpy(d.copy())[None]).numpy()[0]
        inner.near(regional, actual, CHECK_TOLS[1], "actual geographic operator disagrees")
        residual = float(np.abs(actual).max())
        impact = float(abs(np.sum(actual * m)))
        checks = np.array([error, residual, impact])
        need((checks <= CHECK_TOLS).all(), "full reconstruction or null-space tolerance exceeded")
    thermal, thermal_cut = np.stack(perturbed), np.stack(perturbed_cut)
    if rank == 2:
        inner.near(forecast, truncated, CHECK_TOLS[0], "rank-two normal forecast changed by truncation")
        inner.near(thermal, thermal_cut, CHECK_TOLS[0], "rank-two thermal forecast changed by truncation")
    return dict(
        forecast=forecast,
        truncated=truncated,
        singular=singular,
        interventions=interventions,
        projection_ss=projection_ss,
        thermal=thermal,
        thermal_cut=thermal_cut,
        checks=checks,
    )


def compare(saved, results, truth, persistence):
    import numpy as np

    need(np.array_equal(saved["truth"], truth), "authenticated target mismatch")
    errors = {
        "truth": 0.0,
        "persistence": inner.near(saved["persistence"], persistence, old.TOL, "persistence differs"),
    }
    relative = 0.0
    for name in SHAPES:
        reference = np.stack([v[name] for v in results])
        if name == "projection_ss":
            need((saved[name] >= 0).all(), "negative projection squares")
            delta = np.abs(reference - saved[name])
            relative = float((delta / np.maximum(1.0, saved[name])).max())
            need(relative <= old.PROJECTION_REL_TOL, "projection squares differ")
        elif name == "checks":
            need(((saved[name] >= 0) & (saved[name] <= CHECK_TOLS)).all(), "invalid archived checks")
            for i, tolerance in enumerate(CHECK_TOLS):
                inner.near(saved[name][:, i], reference[:, i], tolerance, "archived checks differ")
        else:
            tolerance = 1e-9 if name == "singular" else old.TOL
            if name == "singular":
                need(
                    (saved[name] >= 0).all() and (np.diff(saved[name], axis=1) <= 0).all(),
                    "singular values must be nonnegative and ordered",
                )
            errors[name] = inner.near(saved[name], reference, tolerance, f"archived {name} differs")
    return errors, relative


def attest(root, previous, repo):
    ph, sh, selection, protocol, ref = rank_inner.attest(root, previous, repo)
    previous_context = old.attest(previous, repo)
    prior_review, prior_review_sha = inner.seal(previous, "outer_review")
    same(prior_review_sha, rank_inner.BASELINE["outer_review"], "reference review mismatch")
    same(
        {k: prior_review[k] for k in previous_context.binding},
        previous_context.binding,
        "reference outer review input or code mismatch",
    )
    same(previous_context.protocol, protocol, "reference protocol mismatch")
    same(previous_context.selection, ref, "reference selection mismatch")
    review, ih = inner.seal(root, "inner_review")
    expected = dict(
        version=1,
        protocol=ph,
        selection=sh,
        models=7920,
        states=15840,
        predictions=65 * 15840,
        checker=audit.hash_file(repo / "validation/replay_rank_inner.py"),
    )
    same({k: v for k, v in review.items() if k != "max_abs"}, expected, "invalid inner review binding")
    need(
        type(review["max_abs"]) in (float, int) and 0 <= review["max_abs"] <= inner.TOL,
        "inner replay tolerance exceeded",
    )
    control = dict(
        protocol=ph,
        selection=sh,
        inner_review=ih,
        code={name: audit.hash_file(repo / name) for name in OUTER_CODE},
    )
    forecasts, oh = inner.seal(root, "forecasts")
    same(forecasts, dict(version=1, control=control, outer=forecasts["outer"]), "outer manifest differs")
    rank_inner.index_check(forecasts["outer"], old.IDENTITIES)
    raw.check_tree(root, "outer")
    for rank in rank_inner.RANKS:
        top = root / f"r{rank}"
        need(top.is_dir() and not top.is_symlink(), "invalid rank path")
        raw.check_tree(top, "dev")
    checkers = {name: audit.hash_file(repo / name) for name in CHECKER_CODE}
    return SimpleNamespace(
        protocol=protocol,
        selection=selection,
        control=control,
        forecasts=forecasts["outer"],
        previous=previous_context,
        binding=dict(forecasts=oh, checker_code=checkers),
    )


def receipt(root, context, task):
    """Authenticate the matched receipt, production files and fixed checkpoint schedule."""
    tag = raw.identity(task)
    folder = root / "outer" / tag
    need(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == {"done.json", "predictions.npz"},
        "incorrect outer cell files",
    )
    sha = context.forecasts[tag]
    rec = inner.signed_json(folder / "done.json", sha)
    prior = context.previous.frozen[tag]
    epoch = old.schedule(context.selection, task)["pre_epoch"]
    same(epoch, prior["pre_epoch"], "reference epoch mismatch")
    same(
        rec,
        dict(
            id=tag,
            control=context.control,
            epoch=epoch,
            weights=rec["weights"],
            predictions=rec["predictions"],
        ),
        "outer receipt binding differs",
    )
    need(
        isinstance(rec["weights"], list)
        and len(rec["weights"]) == 3
        and all(raw.digest_ok(h) for h in rec["weights"])
        and raw.digest_ok(rec["predictions"]),
        "invalid outer artifact digest",
    )
    same(rec["weights"][0], prior["pre_sha256"], "rank-two checkpoint differs")
    return folder, sha, rec


def initialize(root, previous, context, source):
    import torch
    from ocean_geo.grid import compile_grid

    global _CTX
    old.configure_environment()
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "workers must use one thread")
    geom = compile_grid(torch.from_numpy(source.wet.copy()))
    weight, thermal = proxies(source)
    spatial = spatial_operator(geom, thermal[-1])
    for field in ("fit_fields", "fit_labels", "val_fields", "val_labels", "wet", "lat", "lon"):
        getattr(source, field).setflags(write=False)
    _CTX = SimpleNamespace(
        root=root,
        previous=previous,
        context=context,
        source=source,
        geom=geom,
        weight=weight,
        thermal=thermal,
        spatial=spatial,
    )


def check_calendar():
    fit, val = set(), set()
    for lead in old.LEADS:
        for season in old.SEASONS:
            fit.update((old.calendar(lead, season, "fit") + 24).ravel())
            val.update((old.calendar(lead, season, "val") + 924).ravel())
    last_fit_target_month = 24 + 12 * 71 + 11 + 2
    need(
        fit == set(range(24, 887))
        and val == set(range(924, 1223))
        and min(val) - last_fit_target_month - 1 == 34,
        "outer calendar isolation differs",
    )


def replay_task(d, task, xfit, yfit, xval, yval):
    import numpy as np

    tag = raw.identity(task)
    folder, outer_sha, rec = receipt(d.root, d.context, task)
    saved = old.signed_arrays(folder / "predictions.npz", rec["predictions"], ARRAYS)
    evidence, base, ref_fit, ref_val = old.receipts(d.previous, d.context.previous, task, replay=True)
    fit, val = old.replay_cell(base, xfit, yfit, xval, yval, d.geom, (d.weight, d.thermal[:2]), "source")
    old_errors, old_rel = old.compare(fit, val, ref_fit, ref_val, "source")
    for k in ("forecast", "persistence"):
        value = saved[k][0] if k == "forecast" else saved[k]
        inner.near(value, ref_val[k], old.TOL, f"rank-two {k} differs from published reference")
    inner.near(
        saved["interventions"][0], ref_val["interventions"], old.TOL, "reference interventions differ"
    )
    inner.near(saved["thermal"][0, :4], ref_val["thermal"], old.TOL, "reference thermal forecasts differ")

    result = [replay_net(base, 2, xfit, xval, d.geom, d.thermal, d.spatial, prior=val)]
    states = [evidence["state"]]
    files = {folder / "done.json": outer_sha, folder / "predictions.npz": rec["predictions"]}
    filename = f"pre{rec['epoch']:02d}.pt"
    networks = rank_inner.initial_networks(task)
    for i, rank in enumerate(rank_inner.RANKS, 1):
        net = networks[rank]
        sha = d.context.selection["development"][f"r{rank}/{tag}"]
        trained, train_rec, _ = rank_inner.read_fit(d.root, d.context.control["protocol"], rank, task, sha)
        same(train_rec["artifacts"][filename], rec["weights"][i], "trained checkpoint differs")
        states.append(rank_inner.checkpoint(net, trained / filename, rec["weights"][i]))
        files[trained / "done.json"] = sha
        for name, digest in train_rec["artifacts"].items():
            if name not in (filename, "inner.npz"):
                audit.signed(trained / name, digest)
            files[trained / name] = digest
        result.append(replay_net(net, rank, xfit, xval, d.geom, d.thermal, d.spatial))
    errors, relative = compare(saved, result, yval, val["persistence"])
    maximum = max(
        max(errors.values()), max(v for k, v in old_errors.items() if k not in old.PROJECTION_FIELDS)
    )
    checks = np.maximum(saved["checks"].max(axis=0), np.stack([v["checks"] for v in result]).max(axis=0))
    return tag, rec["weights"], states, files, evidence, maximum, max(old_rel, relative), checks.tolist()


def replay_job(job):
    d = _CTX
    _, season, lead = job
    xfit, yfit = old.cell_inputs(d.source, lead, season, "fit")
    xval, yval = old.cell_inputs(d.source, lead, season, "val")
    rows = []
    for task in old.job_tasks(job):
        try:
            rows.append(replay_task(d, task, xfit, yfit, xval, yval))
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            raise ValueError(f"{raw.identity(task)}: {exc}") from exc
    return job, rows


def replay(root, previous, data, workers=1, repo=REPO):
    old.configure_environment()
    need(type(workers) is int and 1 <= workers <= 8, "expected one to eight workers")
    root, previous, data = map(Path, (root, previous, data))
    a, b, c = (p.resolve() for p in (root, previous, data))
    need(
        a != b
        and a.parent == b.parent
        and all(c != p and c not in p.parents and p not in c.parents for p in (a, b)),
        "overlapping run or source paths",
    )
    context = attest(root, previous, repo)
    check_calendar()
    source = old.checked_source(data, context.protocol, repo)
    cells, weights, states = set(), set(), set()
    maximum, relative, checks = 0.0, 0.0, [0.0] * 3
    verified = []

    def consume(results):
        nonlocal maximum, relative, checks
        for expected, (job, rows) in zip(old.JOBS, results):
            same(job, expected, "worker result order differs")
            same(
                [r[0] for r in rows],
                [raw.identity(t) for t in old.job_tasks(job)],
                "worker architecture coverage differs",
            )
            for tag, shafts, tensors, files, evidence, error, rel, check in rows:
                need(tag in old.IDENTITIES and tag not in cells, "duplicate or invalid reviewed cell")
                cells.add(tag)
                need(len(shafts) == len(tensors) == len(check) == 3, "invalid worker rank coverage")
                for weight, state in zip(shafts, tensors):
                    need(
                        weight not in weights
                        and state not in states
                        and raw.digest_ok(weight)
                        and raw.digest_ok(state),
                        "duplicate or invalid checkpoint",
                    )
                    weights.add(weight)
                    states.add(state)
                need(
                    math.isfinite(error)
                    and 0 <= error <= old.TOL
                    and 0 <= rel <= old.PROJECTION_REL_TOL
                    and all(0 <= q <= t for q, t in zip(check, CHECK_TOLS)),
                    "invalid worker tolerances",
                )
                maximum, relative = max(maximum, error), max(relative, rel)
                checks = [max(a, b) for a, b in zip(checks, check)]
                verified.append((tag, files, evidence))
            if len(cells) % 360 == 0:
                print(f"Reviewed {len(cells)}/3960 cells; max_abs={maximum:.9g}", flush=True)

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
    need(cells == old.IDENTITIES and len(states) == len(weights) == 11880, "outer replay coverage differs")
    end = attest(root, previous, repo)
    same(end.binding, context.binding, "outer manifests or code changed during replay")
    tasks = {raw.identity(task): task for task in old.TASKS}
    for tag, files, evidence in verified:
        for path, digest in files.items():
            audit.signed(path, digest)
        found = old.receipts(previous, end.previous, tasks[tag], replay=False)
        same(found, {k: evidence[k] for k in found}, "reference artifacts changed during replay")
    same(
        inner.seal(root, "forecasts")[1],
        context.binding["forecasts"],
        "forecast manifest changed during closure",
    )
    for name, sha in context.binding["checker_code"].items():
        audit.signed(repo / name, sha)
    return dict(
        version=1,
        forecasts=context.binding["forecasts"],
        checker=context.binding["checker_code"]["validation/replay_rank_outer.py"],
        checker_code=context.binding["checker_code"],
        cells=len(cells),
        states=len(states),
        max_abs=maximum,
        max_projection_rel=relative,
        max_checks=checks,
    )


def main(argv=None):
    from scripts.cell_batch import resources

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "data"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args(argv)
    try:
        resources(args.workers, os.environ)
        report = replay(args.root, args.previous, args.data, args.workers)
        sha = old.write_seal(args.root, "outer_review", report)
        print(
            f"outer PASS cells={report['cells']} states={report['states']} max_abs={report['max_abs']:.9g} "
            f"max_projection_rel={report['max_projection_rel']:.9g} review_sha256={sha}",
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
        print(f"outer FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
