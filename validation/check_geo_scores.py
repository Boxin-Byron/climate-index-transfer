"""Independently authenticate and recompute the geographic development score tables."""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import csv
import hashlib
import io
from itertools import combinations
import math
from pathlib import Path
import platform
import sys

import numpy as np

from validation import replay_cell as old_audit
from validation import replay_geo_inner as inner
from validation import replay_geo_outer as outer
from validation import replay_memory as audit


REPO = Path(__file__).resolve().parents[1]
REFERENCE = "d0db073f8189f6f30c6471e3151cc38f00eb4c8e120cb75c510ccb86802e758c"
MODELS = ("A", "B", "C")
SEEDS = (42, 43, 44, 45, 46)
SEASONS = tuple(range(1, 13))
LEADS = tuple(range(2, 24))
BANDS = ((2, 6), (7, 12), (13, 23), (2, 23), (8, 19), (13, 18), (19, 23))
BRANCH_BANDS = BANDS[:4]
PATHS = (
    "local",
    "second",
    "local_physical",
    "local_learned",
    "second_physical",
    "second_learned",
    "local_conditional",
    "second_conditional",
)
SHIFTS = (5, -5, 11, -11)
SOURCE_FILES = ("ocean_geo/report.py", "ocean_geo/skill.py", "ocean_geo/branch_stats.py")
ROWS = dict(
    cells=2904,
    axes=374,
    bands=77,
    comparisons=105,
    branch_cells=6336,
    branch_shifts=384,
    branch_effects=96,
    thermal=156,
    projection=24,
    agreement=24,
    extremes=48,
)
SHAPES = dict(
    truth=(23, 12, 22),
    persistence=(23, 12, 22),
    fit_truth=(70, 12, 22),
    forecast=(3, 5, 23, 12, 22),
    source=(3, 5, 23, 12, 22),
    previous=(3, 5, 23, 12, 22),
    fit_pred=(3, 5, 70, 12, 22),
    interventions=(3, 5, 8, 4, 23, 12, 22),
    thermal=(3, 5, 4, 23, 12, 22),
    projection_ss=(3, 5, 2, 2, 12, 22),
)
need, same = audit.need, audit.same


def previous_context(previous, protocol, truth):
    """Bind the previously signed third-round development archive and 1+0 schedule."""
    import torch

    doc, ph = inner.seal(previous, "protocol")
    fields = dict(
        version=1,
        models=list(MODELS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        seeds=list(SEEDS),
        months=3,
        threads=1,
        splits=old_audit.SPLITS,
        config=old_audit.CONFIG,
        params=old_audit.PARAMS,
        runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
    )
    need(
        set(doc) == set(fields) | {"archives", "data_files", "code_sha256"},
        "reference protocol fields differ",
    )
    for name, value in fields.items():
        same(doc[name], value, f"reference protocol mismatch: {name}")
    old_audit.checked_code(doc["code_sha256"], old_audit.CORE, REPO)
    same(doc["archives"], protocol["archives"], "reference decoded archives differ")
    same(doc["data_files"], protocol["raw"], "reference raw archives differ")
    selection, sh = inner.seal(previous, "selection")
    need(sh == REFERENCE, "reference selection is not the signed third-round development selection")
    same(selection["protocol_sha256"], ph, "reference selection protocol differs")
    same(selection["primary"], "C", "reference primary architecture differs")
    same(
        selection["chosen"],
        {m: dict(pre_epoch=1, ft_epoch=0) for m in MODELS},
        "reference schedule differs",
    )
    same(
        selection["truth_sha256"],
        hashlib.sha256(np.asarray(truth, dtype="<f4").tobytes()).hexdigest(),
        "reference selection truth differs",
    )
    for name, path in (
        ("dev_summary_sha256", previous / "dev_summary.csv"),
        ("dev_pretrain_sha256", previous / "dev_pretrain.csv"),
        ("selector_sha256", REPO / "ocean_cell/select.py"),
    ):
        audit.signed(path, selection[name])
    outer.index_check(selection["development"], "reference")
    old_audit.check_tree(previous, "dev")
    return ph, selection["development"]


def previous_prediction(previous, task, protocol_sha, receipt_sha, truth):
    model, lead, season, seed = task
    path = previous / "dev" / old_audit.identity(task)
    need(path.is_dir() and not path.is_symlink(), "invalid reference development cell")
    files = old_audit.PRE_FILES | {"dev.npz"}
    need({p.name for p in path.iterdir()} == files | {"done.json"}, "reference cell membership differs")
    done = inner.signed_json(path / "done.json", receipt_sha)
    expected = dict(
        model=model,
        lead=lead,
        season=season,
        seed=seed,
        stage="develop",
        threads=1,
        protocol_sha256=protocol_sha,
        params=old_audit.PARAMS[model],
    )
    need(set(done) == set(expected) | {"elapsed_sec", "artifacts"}, "reference receipt fields differ")
    for name, value in expected.items():
        same(done[name], value, f"reference receipt {name} differs")
    audit.telemetry(done)
    need(
        set(done["artifacts"]) == files and all(old_audit.digest_ok(v) for v in done["artifacts"].values()),
        "reference artifact list differs",
    )
    payload = inner.signed_payload(path / "dev.npz", done["artifacts"]["dev.npz"])
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        need(
            len(archive.files) == len(old_audit.DEV_SHAPES)
            and set(archive.files) == set(old_audit.DEV_SHAPES),
            "reference array fields differ",
        )
        arrays = {k: archive[k] for k in archive.files}
    for name, shape in old_audit.DEV_SHAPES.items():
        a = arrays[name]
        need(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(), "reference array invalid")
    need(np.array_equal(arrays["truth"], truth), "reference truth differs from raw SODA development labels")
    return arrays["pred"][0, 0].astype(np.float64)


def checked_review(root, context):
    """Check the closed replay evidence and its exact cell coverage without replaying weights."""
    review, rh = inner.seal(root, "outer_review")
    directory = root / "review"
    need(directory.is_dir() and not directory.is_symlink(), "missing replay evidence directory")
    parts = outer.PARTS
    expected = {f"p{i}{suffix}" for i in range(parts) for suffix in ("", ".json", ".sha256")}
    need(outer.review_members(directory) == expected, "unexpected outer review membership")
    receipts, hashes = {}, {}
    for i in range(parts):
        name = f"p{i}"
        recorded, sha = inner.seal(directory, name)
        recomputed, cells = outer.collect_part(root, context, i, parts, verify_artifacts=False)
        same(recorded, recomputed, f"outer review part {i} differs")
        need(not (set(receipts) & set(cells)), "duplicate replay evidence cell")
        receipts.update(cells)
        hashes[name] = sha
    need(set(receipts) == outer.IDENTITIES, "incomplete outer replay coverage")
    same(
        review,
        dict(
            version=1,
            **context.binding,
            parts=parts,
            part_sha256=hashes,
            source=outer.source_evidence(context.protocol),
            **outer.summarize(receipts),
        ),
        "closed replay review differs from independent evidence",
    )
    return receipts, rh


def source_series(source, lead, season):
    """Coarse Niño3.4 last-input-month persistence from authenticated SODA fields."""
    x, y = outer.cell_inputs(source, lead, season, "val")
    # Use the SST wet support, exact inclusive 5S–5N, 170W–120W, and cosine latitude area.
    lat, lon = source.lat.astype(float), source.lon.astype(float) % 360
    wet = source.wet[0, 0] & (np.abs(lat[:, None]) <= 5) & (lon[None, :] >= 190) & (lon[None, :] <= 240)
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], wet.shape)[wet]
    need(weights.size > 0, "empty Niño3.4 persistence support")
    persistence = np.average(x[:, -1, 0][:, wet].astype(float), weights=weights, axis=1)
    return y, persistence


def collect(root, previous, data):
    roots = [root.resolve(), previous.resolve(), data.resolve()]
    need(all(not p.is_symlink() and p.is_dir() for p in (root, previous, data)), "invalid input directory")
    need(
        all(p != q and p not in q.parents and q not in p.parents for p, q in combinations(roots, 2)),
        "run and source directories overlap",
    )
    context = outer.attest(root)
    source = outer.checked_source(data, context.protocol)
    evidence, rh = checked_review(root, context)
    ph, old_index = previous_context(previous, context.protocol, source.val_labels)
    arrays = {name: np.full(shape, np.nan) for name, shape in SHAPES.items()}
    for season in SEASONS:
        for lead in LEADS:
            s, l = season - 1, lead - 2
            truth, persistence = source_series(source, lead, season)
            fit_truth = source.fit_labels[:, s].astype(float)
            arrays["truth"][:, s, l] = truth
            arrays["fit_truth"][:, s, l] = fit_truth
            for mi, model in enumerate(MODELS):
                for si, seed in enumerate(SEEDS):
                    task = (model, lead, season, seed)
                    key = old_audit.identity(task)
                    head = context.frozen[key]
                    record = evidence[key]
                    receipt = inner.signed_json(root / "outer" / key / "done.json", record["outer_done"])
                    same(
                        receipt,
                        dict(
                            freeze=context.binding["freeze_sha256"],
                            id=key,
                            head=head,
                            predictions=record["predictions"],
                        ),
                        "forecast receipt differs",
                    )
                    val = outer.signed_arrays(
                        root / "outer" / key / "predictions.npz", record["predictions"], outer.FORECAST
                    )
                    fit = outer.signed_arrays(root / "refit" / key / "head.npz", record["head"], outer.HEAD)
                    need(
                        np.array_equal(val["truth"], truth) and np.array_equal(fit["truth"], fit_truth),
                        "archived truth differs from raw SODA",
                    )
                    need(
                        np.allclose(val["persistence"], persistence, rtol=1e-10, atol=1e-10),
                        "archived persistence differs from raw SODA",
                    )
                    if mi == si == 0:
                        arrays["persistence"][:, s, l] = val["persistence"]
                    need(
                        np.array_equal(arrays["persistence"][:, s, l], val["persistence"]),
                        "persistence differs by seed or model",
                    )
                    if head["mode"] == "source":
                        need(np.array_equal(val["forecast"], val["source"]), "source-only forecast changed")
                    arrays["previous"][mi, si, :, s, l] = previous_prediction(
                        previous, task, ph, old_index[key], truth
                    )
                    arrays["fit_pred"][mi, si, :, s, l] = fit["fit_pred"]
                    for name in ("forecast", "source", "interventions", "thermal", "projection_ss"):
                        arrays[name][mi, si, ..., s, l] = val[name]
    validate_arrays(arrays)
    inputs = dict(
        protocol=context.binding["protocol_sha256"],
        selection=context.binding["selection_sha256"],
        inner_review=context.binding["inner_review_sha256"],
        freeze=context.binding["freeze_sha256"],
        forecasts=context.binding["forecasts_sha256"],
        outer_review=rh,
        previous_selection=REFERENCE,
    )
    return arrays, inputs


def validate_arrays(arrays):
    for name, shape in SHAPES.items():
        value = arrays[name]
        need(value.shape == shape and np.isfinite(value).all(), f"invalid score array {name}")
    for name in ("truth", "fit_truth"):
        value = arrays[name]
        need(np.all(value == value[..., :1]), f"{name} differs across leads")
    need((arrays["projection_ss"] >= 0).all(), "negative projection squares")


def band_slice(band):
    return slice(band[0] - 2, band[1] - 1)


def band_name(band):
    return f"{band[0]}-{band[1]}"


def centered(a, axis):
    # Origin subtraction also makes a constant non-binary series exactly zero.
    origin = np.expand_dims(np.take(a, 0, axis=axis), axis)
    shifted = a - origin
    return shifted - shifted.mean(axis=axis, keepdims=True)


def pearson(a, b, axis=0):
    x, y = centered(a, axis), centered(b, axis)
    xx, yy = np.sum(x**2, axis=axis), np.sum(y**2, axis=axis)
    den = np.sqrt(xx) * np.sqrt(yy)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(np.sum(x * y, axis=axis) / den, -1, 1)


def rmse(a, b, axis=0):
    return np.sqrt(np.mean(np.square(a - b), axis=axis))


def points(x, y):
    ex = x - y
    r = pearson(x, y)
    sx, sy = (np.sqrt(np.mean(centered(v, 0) ** 2, axis=0)) for v in (x, y))
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = sx / sy
    # A zero-variance target has no valid amplitude ratio even with nonzero forecast variance.
    ratio = np.where(sy > 0, ratio, np.nan)
    effective = np.where(np.isfinite(r), r, 0)
    mse, bias = np.mean(ex**2, axis=0), np.mean(ex, axis=0)
    bias2, amplitude = bias**2, (sx - effective * sy) ** 2
    unexplained = sy**2 * (1 - effective**2)
    need(
        np.allclose(mse, bias2 + amplitude + unexplained, rtol=1e-10, atol=1e-12),
        "independent decomposition failed",
    )
    return dict(
        r=r,
        rmse=np.sqrt(mse),
        bias=bias,
        sd_ratio=ratio,
        mse=mse,
        bias2=bias2,
        amplitude=amplitude,
        unexplained=unexplained,
    )


def bootstrap_indices(draws):
    need(type(draws) is int and draws > 0, "invalid bootstrap draw count")
    starts = np.random.default_rng(20261228).integers(0, 23, size=(draws, 8))
    rows = np.stack((starts, (starts + 1) % 23, (starts + 2) % 23), axis=2)
    return rows.reshape(draws, 24)[:, :23]


def bootstrap_bands(x, y, indices, bands, normal=None):
    """Recompute every resample by indexing the 23 actual years directly."""
    names = ("r", "rmse") if normal is None else ("r", "rmse", "change")
    out = {band: {name: np.empty(len(indices)) for name in names} for band in bands}
    errors2 = (x - y) ** 2
    changes2 = None if normal is None else (x - normal) ** 2
    for start in range(0, len(indices), 128):
        sl = slice(start, start + 128)
        selected = indices[sl]
        scores = dict(
            r=pearson(x[selected], y[selected], axis=1), rmse=np.sqrt(errors2[selected].mean(axis=1))
        )
        if changes2 is not None:
            scores["change"] = np.sqrt(changes2[selected].mean(axis=1))
        for band, values in out.items():
            for name, score in scores.items():
                values[name][sl] = score[:, :, band_slice(band)].mean(axis=(1, 2))
    return out


def interval(values, tail=0.025):
    mask = np.isfinite(values)
    missing = int(len(values) - mask.sum())
    if missing == len(values):
        return np.nan, np.nan, missing
    lo, hi = np.quantile(values[mask], (tail, 1 - tail))
    return float(lo), float(hi), missing


def point_group(metrics, index):
    result = {k: float(value[index].mean()) for k, value in metrics.items()}
    r = metrics["r"][index]
    result.update(n_cells=int(r.size), n_undefined_r=int(np.count_nonzero(~np.isfinite(r))))
    return result


def wins(a, b, band):
    span = band_slice(band)
    result = {}
    for label, axis in (("cell", None), ("lead", 0), ("season", 1)):
        ar, br, ae, be = (
            scores[name][:, span] for scores, name in ((a, "r"), (b, "r"), (a, "rmse"), (b, "rmse"))
        )
        if axis is not None:
            ar, br, ae, be = (z.mean(axis=axis) for z in (ar, br, ae, be))
        rw, ew = ar > br, ae < be
        if label == "cell":
            result.update(r_cell_wins=int(rw.sum()), rmse_cell_wins=int(ew.sum()))
        result.update({label + "_wins": int((rw & ew).sum()), label + "_total": int(rw.size)})
    return result


def skill_tables(arrays, indices):
    truth = arrays["truth"]
    forecasts = {
        m + suffix: arrays[name][i].mean(axis=0)
        for name, suffix in (("forecast", ""), ("source", "_source"), ("previous", "_previous"))
        for i, m in enumerate(MODELS)
    }
    forecasts.update(persistence=arrays["persistence"], zero=np.zeros_like(truth))
    scores, boot = {}, {}
    cells, axes, bands, comparisons = [], [], [], []
    for model, x in forecasts.items():
        metrics = scores[model] = points(x, truth)
        boot[model] = bootstrap_bands(x, truth, indices, BANDS)
        extra = {}
        if model in MODELS:
            i = MODELS.index(model)
            members = arrays["forecast"][i]
            seed_errors = members - truth
            seed_rmse = rmse(members, truth, axis=1).mean(axis=0)
            extra = dict(
                mean_seed_rmse=seed_rmse,
                ensemble_gain=seed_rmse - metrics["rmse"],
                seed_error_corr=np.mean(
                    [pearson(seed_errors[a], seed_errors[b]) for a, b in combinations(range(5), 2)], axis=0
                ),
                fit_rmse=rmse(arrays["fit_pred"][i].mean(axis=0), arrays["fit_truth"]),
            )
        for s, season in enumerate(SEASONS):
            for l, lead in enumerate(LEADS):
                cells.append(dict(model=model, season=season, lead=lead, **point_group(metrics, (s, l))))
        for l, lead in enumerate(LEADS):
            axes.append(
                dict(model=model, axis="lead", value=lead, **point_group(metrics, (slice(None), l)))
            )
        for s, season in enumerate(SEASONS):
            axes.append(
                dict(model=model, axis="season", value=season, **point_group(metrics, (s, slice(None))))
            )
        for band in BANDS:
            sl = (slice(None), band_slice(band))
            extras = {
                name: float(extra[name][sl].mean()) if name in extra else np.nan
                for name in ("mean_seed_rmse", "ensemble_gain", "seed_error_corr", "fit_rmse")
            }
            bands.append(dict(model=model, band=band_name(band), **point_group(metrics, sl), **extras))
    pairs = [(m, ref) for m in MODELS for ref in (m + "_previous", m + "_source", "persistence", "zero")]
    pairs += [("A", "C"), ("B", "C"), ("A", "B")]
    for model, ref in pairs:
        for band in BANDS:
            a, b = scores[model], scores[ref]
            ar, br = boot[model][band], boot[ref][band]
            sl = band_slice(band)
            rlo, rhi, mr = interval(ar["r"] - br["r"])
            elo, ehi, me = interval(ar["rmse"] - br["rmse"])
            need(me == 0, "undefined bootstrap RMSE difference")
            comparisons.append(
                dict(
                    model=model,
                    reference=ref,
                    band=band_name(band),
                    delta_r=float(a["r"][:, sl].mean() - b["r"][:, sl].mean()),
                    delta_rmse=float(a["rmse"][:, sl].mean() - b["rmse"][:, sl].mean()),
                    delta_r_lo=rlo,
                    delta_r_hi=rhi,
                    delta_rmse_lo=elo,
                    delta_rmse_hi=ehi,
                    n_boot=len(indices),
                    n_undefined_r_draws=mr,
                    **wins(a, b, band),
                )
            )
    return dict(cells=cells, axes=axes, bands=bands, comparisons=comparisons), boot


def branch_group(metrics, band):
    selected = {name: value[:, band_slice(band)] for name, value in metrics.items()}
    delta_r = selected["delta_r"]
    return dict(
        **{k: float(v.mean()) for k, v in selected.items()},
        n_cells=delta_r.size,
        n_undefined_r_cells=int(np.count_nonzero(~np.isfinite(delta_r))),
    )


def branch_tables(arrays, indices, normal_boot):
    truth = arrays["truth"]
    cells, shifts, effects = [], [], []
    for i, model in enumerate(MODELS):
        members = arrays["forecast"][i]
        normal = members.mean(axis=0)
        normal_rmse, normal_r = rmse(normal, truth), pearson(normal, truth)
        leaves = [np.delete(members, j, axis=0).mean(axis=0) for j in range(5)]
        leave_rmse = np.stack([rmse(x, truth) for x in leaves])
        for k, path in enumerate(PATHS):
            changed_members = arrays["interventions"][i, :, k]
            changed = changed_members.mean(axis=0)
            per_shift, resampled, omitted = [], [], []
            for j, shift in enumerate(SHIFTS):
                x = changed[j]
                per_shift.append(
                    dict(
                        change_rms=rmse(x, normal),
                        delta_rmse=rmse(x, truth) - normal_rmse,
                        delta_r=pearson(x, truth) - normal_r,
                        normal_rmse=normal_rmse,
                        normal_r=normal_r,
                    )
                )
                resampled.append(bootstrap_bands(x, truth, indices, BRANCH_BANDS, normal))
                omitted.append(
                    np.stack(
                        [
                            rmse(np.delete(changed_members[:, j], member, axis=0).mean(axis=0), truth)
                            for member in range(5)
                        ]
                    )
                    - leave_rmse
                )
            point = {key: np.mean([row[key] for row in per_shift], axis=0) for key in per_shift[0]}
            omitted = np.mean(omitted, axis=0)
            for s, season in enumerate(SEASONS):
                for l, lead in enumerate(LEADS):
                    cells.append(
                        dict(
                            model=model,
                            path=path,
                            season=season,
                            lead=lead,
                            **{key: float(value[s, l]) for key, value in point.items()},
                        )
                    )
            for band in BRANCH_BANDS:
                identity = dict(model=model, path=path, band=band_name(band))
                for shift, values in zip(SHIFTS, per_shift):
                    shifts.append(dict(**identity, shift=shift, **branch_group(values, band)))
                center = normal_boot[model][band]
                change = np.mean([b[band]["change"] for b in resampled], axis=0)
                delta_e = np.mean([b[band]["rmse"] - center["rmse"] for b in resampled], axis=0)
                delta_r = np.mean([b[band]["r"] - center["r"] for b in resampled], axis=0)
                clo, chi, mc = interval(change)
                elo, ehi, me = interval(delta_e)
                rlo, rhi, mr = interval(delta_r)
                blo, bhi = np.nan, np.nan
                if k < 2:
                    blo, bhi, _ = interval(delta_e, 0.05 / 48)
                leave = omitted[:, :, band_slice(band)].mean(axis=(1, 2))
                effects.append(
                    dict(
                        **identity,
                        **branch_group(point, band),
                        n_boot=len(indices),
                        change_rms_lo=clo,
                        change_rms_hi=chi,
                        delta_rmse_lo=elo,
                        delta_rmse_hi=ehi,
                        delta_r_lo=rlo,
                        delta_r_hi=rhi,
                        n_undefined_change_rms_draws=mc,
                        n_undefined_rmse_draws=me,
                        n_undefined_r_draws=mr,
                        delta_rmse_bonferroni_lo=blo,
                        delta_rmse_bonferroni_hi=bhi,
                        delta_rmse_leave_one_min=float(leave.min()),
                        delta_rmse_leave_one_max=float(leave.max()),
                    )
                )
    return dict(branch_cells=cells, branch_shifts=shifts, branch_effects=effects)


def physical_tables(arrays):
    thermal, projection = [], []
    for i, model in enumerate(MODELS):
        for j, pattern in enumerate(("heat", "tilt")):
            plus, minus = arrays["thermal"][i, :, 2 * j : 2 * j + 2].transpose(1, 0, 2, 3, 4)
            member_derivatives = (plus - minus) / 0.4
            response = member_derivatives.mean(axis=0)
            mean = response.mean(axis=0)
            member_mean = member_derivatives.mean(axis=1)
            consistent = (member_mean.min(axis=0) > 0) | (member_mean.max(axis=0) < 0)
            scopes = [("lead", str(lead), (lead, lead)) for lead in LEADS]
            scopes.extend(("band", band_name(band), band) for band in BRANCH_BANDS)
            for axis, group, band in scopes:
                sl = band_slice(band)
                annual = response[..., sl]
                selected = mean[:, sl]
                thermal.append(
                    dict(
                        model=model,
                        pattern=pattern,
                        scope=axis,
                        group=group,
                        n_cells=selected.size,
                        gain=float(selected.mean()),
                        mean_abs_gain=float(np.abs(annual).mean()),
                        rms_gain=float(np.sqrt(np.mean(annual**2, axis=0)).mean()),
                        positive_cells=int((selected > 0).sum()),
                        unanimous_cells=int(consistent[:, sl].sum()),
                    )
                )
        for j, path in enumerate(PATHS[:2]):
            residual, reference = arrays["projection_ss"][i, :, j].transpose(1, 0, 2, 3)
            score = np.full(residual.shape, np.nan)
            defined = reference > 0
            score[defined] = 1 - residual[defined] / reference[defined]
            for band in BRANCH_BANDS:
                group = score[..., band_slice(band)]
                projection.append(
                    dict(
                        model=model,
                        path=path,
                        band=band_name(band),
                        n_cells=group.size // 5,
                        n_seeds=5,
                        relative_skill=float(group.mean()),
                        positive=int((group > 0).sum()),
                        n_undefined=int((~np.isfinite(group)).sum()),
                        total=group.size,
                    )
                )
    return dict(thermal=thermal, projection=projection)


def agreement_tables(arrays):
    rows = []
    y = arrays["truth"]
    for period in ("forecast", "previous"):
        forecasts = arrays[period].mean(axis=1)
        for i, j in combinations(range(3), 2):
            x, z = forecasts[i], forecasts[j]
            quantities = dict(
                forecast_r=pearson(x, z), error_r=pearson(x - y, z - y), difference_rms=rmse(x, z)
            )
            for band in BRANCH_BANDS:
                row = dict(
                    period=period,
                    model=MODELS[i],
                    reference=MODELS[j],
                    band=band_name(band),
                    n_cells=12 * (band[1] - band[0] + 1),
                )
                for key, grid in quantities.items():
                    values = grid[:, band_slice(band)]
                    row[key] = float(values.mean())
                    row[key + "_undefined"] = int((~np.isfinite(values)).sum())
                rows.append(row)
    return rows


def extreme_tables(arrays):
    rows = []
    observed = arrays["truth"][:, :, 0]
    fitted = arrays["fit_truth"][:, :, 0]
    center = fitted.mean(axis=0)
    scale = np.sqrt(np.mean(centered(fitted, 0) ** 2, axis=0))
    for state, sign in (("warm", 1), ("cold", -1)):
        events = [
            np.flatnonzero(sign * (observed[:, s] - center[s]) >= 1.5 * scale[s])
            if scale[s] > 0
            else np.empty(0, dtype=int)
            for s in range(12)
        ]
        n_windows = sum(map(len, events))
        n_present = sum(bool(len(event)) for event in events)
        n_undefined = int((scale <= 0).sum())
        for band in BRANCH_BANDS:
            width = band[1] - band[0] + 1
            for name in ("forecast", "previous"):
                forecasts = arrays[name].mean(axis=1)
                for i, model in enumerate(MODELS):
                    seasonal = []
                    for s, event in enumerate(events):
                        if len(event) == 0:
                            continue
                        y = observed[event, s, None]
                        prediction = forecasts[i, event, s, band_slice(band)]
                        seasonal.append(
                            (
                                np.mean(sign * (y - center[s])),
                                np.mean(sign * (prediction - center[s])),
                                np.mean(prediction - y),
                                np.mean(np.abs(prediction - y)),
                            )
                        )
                    amp, pred_amp, bias, mae = np.mean(seasonal, axis=0) if seasonal else (np.nan,) * 4
                    rows.append(
                        dict(
                            model=model if name == "forecast" else model + "_previous",
                            band=band_name(band),
                            state=state,
                            n_target_windows=n_windows,
                            seasons_present=n_present,
                            n_undefined_seasons=n_undefined,
                            n_cells=n_present * width,
                            observed_amplitude=float(amp),
                            forecast_amplitude=float(pred_amp),
                            amplitude_ratio=float(pred_amp / amp) if amp > 0 else np.nan,
                            signed_bias=float(bias),
                            mae=float(mae),
                        )
                    )
    return rows


def calculate(arrays, draws=10000):
    validate_arrays(arrays)
    indices = bootstrap_indices(draws)
    tables, boot = skill_tables(arrays, indices)
    tables.update(branch_tables(arrays, indices, boot))
    tables.update(physical_tables(arrays))
    tables["agreement"] = agreement_tables(arrays)
    tables["extremes"] = extreme_tables(arrays)
    same({name: len(rows) for name, rows in tables.items()}, ROWS, "independent table coverage differs")
    return tables


def compare_value(actual, expected, label):
    if isinstance(expected, (int, np.integer)):
        need(actual == str(expected), f"{label}: incorrect integer {actual!r}, expected {expected}")
    elif isinstance(expected, (float, np.floating)):
        if math.isnan(expected):
            need(actual == "", f"{label}: expected an undefined value")
        else:
            need(math.isfinite(expected) and actual != "", f"{label}: missing or invalid number")
            value = float(actual)
            need(
                math.isfinite(value) and math.isclose(value, expected, rel_tol=1e-8, abs_tol=1e-10),
                f"{label}: number {value:.12g} differs from {expected:.12g}",
            )
    else:
        need(actual == expected, f"{label}: value {actual!r} differs from {expected!r}")


def check_table(payload, rows, name):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    need(reader.fieldnames == list(rows[0]), f"{name}: incorrect CSV fields or order")
    observed = list(reader)
    need(len(observed) == len(rows), f"{name}: incorrect row count")
    for index, (actual, expected) in enumerate(zip(observed, rows), start=2):
        need(
            actual.keys() == expected.keys() and all(v is not None for v in actual.values()),
            f"{name}:{index}: missing or additional CSV value",
        )
        for field, value in expected.items():
            compare_value(actual[field], value, f"{name}:{index}:{field}")


def read_report(root):
    report, sha = inner.seal(root, "report")
    need(
        set(report) == {"version", "inputs", "sources", "rows", "files"}
        and type(report["version"]) is int
        and report["version"] == 1,
        "incorrect score report fields",
    )
    same(report["rows"], ROWS, "score report row coverage differs")
    need(set(report["sources"]) == set(SOURCE_FILES), "unexpected report source list")
    for name in SOURCE_FILES:
        audit.signed(REPO / name, report["sources"][name])
    directory = root / "scores"
    expected = {name + ".csv" for name in ROWS}
    need(directory.is_dir() and not directory.is_symlink(), "invalid score directory")
    need(
        {p.name for p in directory.iterdir()} == expected == set(report["files"]),
        "score directory coverage differs",
    )
    payloads = {
        name: inner.signed_payload(directory / (name + ".csv"), report["files"][name + ".csv"])
        for name in ROWS
    }
    return report, sha, payloads


def run(root, previous, data):
    report, sha, payloads = read_report(root)
    arrays, inputs = collect(root, previous, data)
    same(report["inputs"], inputs, "report inputs differ from independently authenticated artifacts")
    print("score artifacts authenticated; recomputing 10000 synchronized year resamples", flush=True)
    tables = calculate(arrays)
    for name, rows in tables.items():
        check_table(payloads[name], rows, name)
    end_report, end_sha, end_payloads = read_report(root)
    need(
        end_report == report and end_sha == sha and end_payloads == payloads,
        "report changed during verification",
    )
    for name, expected in inputs.items():
        if name == "previous_selection":
            need(
                inner.seal(previous, "selection")[1] == expected,
                "reference selection changed during verification",
            )
        else:
            need(inner.seal(root, name)[1] == expected, f"{name} changed during verification")
    print(
        f"score PASS report_sha256={sha} draws=10000 rows={sum(ROWS.values())} "
        "comparisons=105 branch_effects=96 bonferroni=24",
        flush=True,
    )
    return sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run(args.root, args.previous, args.data)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError, EOFError) as exc:
        print(f"score FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
