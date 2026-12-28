"""Independently replay the registered geographic SODA outer development experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace

from validation import replay_cell as raw
from validation import replay_geo_inner as inner
from validation import replay_memory as audit


REPO = Path(__file__).resolve().parents[1]
MODELS, LEADS, SEASONS, SEEDS = inner.MODELS, inner.LEADS, inner.SEASONS, inner.SEEDS
TASKS = tuple(itertools.product(MODELS, LEADS, SEASONS, SEEDS))
JOBS = tuple(itertools.product(SEEDS, SEASONS, LEADS))
IDENTITIES = {raw.identity(task) for task in TASKS}
OUTER_CODE = {
    "ocean_geo/assess.py",
    "ocean_geo/attribution.py",
    "ocean_geo/select.py",
    "validation/replay_geo_inner.py",
    "ocean/perturb.py",
}
CHECKER_CODE = {
    "validation/replay_geo_outer.py",
    "validation/replay_geo_inner.py",
    "validation/replay_cell.py",
    "validation/replay_memory.py",
}
HEAD = dict(
    truth=(70,), source=(70,), features=(70, 16), center=(16,), scale=(16,), theta=(17,), fit_pred=(70,)
)
FORECAST = dict(
    truth=(23,),
    source=(23,),
    features=(23, 16),
    forecast=(23,),
    persistence=(23,),
    interventions=(8, 4, 23),
    thermal=(4, 23),
    projection_ss=(2, 2),
)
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
THERMAL = ("heat_plus", "heat_minus", "tilt_plus", "tilt_minus")
PARTS = 4
TOL = 1e-4
PROJECTION_REL_TOL = 1e-6
GROUP_HASHES = ("origin", "pre_sha256", "state", "done", "head", "outer_done", "predictions")
UNIQUE_HASHES = ("origin", "pre_sha256", "state", "done", "outer_done")
DETAILS = tuple(f"interventions.{path}.{shift:+d}" for path in PATHS for shift in SHIFTS)
DETAILS += tuple(f"thermal.{name}" for name in THERMAL)
PROJECTION_FIELDS = ("projection_ss",) + tuple(
    f"projection_ss.{branch}.{kind}" for branch in ("local", "second") for kind in ("residual", "reference")
)
FIELDS = tuple(f"fit_{name}" for name in HEAD) + tuple(FORECAST) + DETAILS + PROJECTION_FIELDS[1:]
need, same = audit.need, audit.same
_CTX = None


def configure_environment():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def index_check(index, label):
    need(isinstance(index, dict) and set(index) == IDENTITIES, f"incomplete {label} index")
    if label != "frozen head":
        need(
            all(raw.digest_ok(v) for v in index.values()) and len(set(index.values())) == len(index),
            f"incorrect {label} digests",
        )


def schedule(selection, task):
    model, lead, _, _ = task
    band = next(f"{a}-{b}" for a, b in inner.BANDS if a <= lead <= b)
    return selection["chosen"][model][band]


def attest(root, repo=REPO):
    """Authenticate the selection, independent inner review and immutable outer manifests."""
    import numpy as np
    import torch

    protocol, ph = inner.seal(root, "protocol")
    definition = dict(
        name="independent-ocean-geography-v1",
        models=list(MODELS),
        seeds=list(SEEDS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        pre_epochs=list(inner.PRE),
        modes=list(inner.MODES),
        bands=[list(b) for b in inner.BANDS],
        points_per_member=264,
        months=3,
        threads=1,
        params=inner.PARAMS,
        config=inner.CONFIG,
        splits=inner.SPLITS,
        runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
    )
    need(set(protocol) == set(definition) | {"archives", "raw", "code"}, "incorrect protocol fields")
    for k, v in definition.items():
        same(protocol[k], v, f"protocol mismatch {k}")
    raw.checked_code(protocol["code"], inner.CORE, repo)
    need(set(protocol["archives"]) == {"CMIP5", "SODA"}, "unexpected archive list")
    need(set(protocol["raw"]) == set(raw.RAW["CMIP5"] + raw.RAW["SODA"]), "unexpected raw archive list")

    selection, sh = inner.seal(root, "selection")
    need(
        set(selection)
        == {
            "version",
            "protocol_sha256",
            "selector_sha256",
            "inner_sha256",
            "learning_sha256",
            "development",
            "chosen",
            "truth_sha256",
        }
        and selection["version"] == 1
        and selection["protocol_sha256"] == ph,
        "invalid selection",
    )
    audit.signed(repo / "ocean_geo/select.py", selection["selector_sha256"])
    audit.signed(root / "inner.csv", selection["inner_sha256"])
    audit.signed(root / "learning.csv", selection["learning_sha256"])
    need(raw.digest_ok(selection["truth_sha256"]), "invalid selection truth digest")
    index_check(selection["development"], "development")
    need(set(selection["chosen"]) == set(MODELS), "incorrect schedule architectures")
    for choices in selection["chosen"].values():
        need(set(choices) == {f"{a}-{b}" for a, b in inner.BANDS}, "incorrect schedule bands")
        for choice in choices.values():
            need(
                set(choice) == {"pre_epoch", "mode"}
                and type(choice["pre_epoch"]) is int
                and choice["pre_epoch"] in inner.PRE
                and choice["mode"] in inner.MODES,
                "invalid schedule choice",
            )

    review, rh = inner.seal(root, "inner_review")
    review_fields = dict(
        version=1,
        protocol_sha256=ph,
        selection_sha256=sh,
        states=7920,
        rows=36,
        learning=12,
        checker_sha256=audit.hash_file(repo / "validation/replay_geo_inner.py"),
    )
    need(set(review) == set(review_fields) | {"max_abs"}, "incorrect inner review fields")
    for k, v in review_fields.items():
        same(review[k], v, f"invalid inner review {k}")
    need(type(review["max_abs"]) in (int, float) and 0 <= review["max_abs"] <= TOL, "failed inner review")

    frozen, fh = inner.seal(root, "freeze")
    code = {name: audit.hash_file(repo / name) for name in OUTER_CODE}
    control = dict(protocol=ph, selection=sh, inner_review=rh, code=code)
    need(
        set(frozen) == {"version", "control", "heads"} and frozen["version"] == 1, "invalid freeze manifest"
    )
    same(frozen["control"], control, "outer code or control changed")
    index_check(frozen["heads"], "frozen head")
    head_hashes = {key: set() for key in ("origin", "pre_sha256", "done")}
    for task in TASKS:
        token = raw.identity(task)
        head = frozen["heads"][token]
        choice = schedule(selection, task)
        same(
            {k: head[k] for k in ("id", "origin", "pre_epoch", "mode")},
            dict(id=token, origin=selection["development"][token], **choice),
            "wrong frozen task schedule",
        )
        need(
            set(head) == {"id", "origin", "pre_sha256", "pre_epoch", "mode", "done", "head"},
            "invalid frozen head entry",
        )
        need(raw.digest_ok(head["head"]), "invalid frozen head digest")
        for key, seen in head_hashes.items():
            value = head[key]
            need(raw.digest_ok(value) and value not in seen, f"duplicate frozen {key}")
            seen.add(value)

    forecasts, oh = inner.seal(root, "forecasts")
    expected = dict(
        version=1,
        control=control,
        freeze=fh,
        paths=list(PATHS),
        shifts=list(SHIFTS),
        thermal=list(THERMAL),
        projection_ridge=0.1,
        heat=0.2,
    )
    need(set(forecasts) == set(expected) | {"outer"}, "incorrect forecasts manifest fields")
    for k, v in expected.items():
        same(forecasts[k], v, f"incorrect forecasts manifest {k}")
    index_check(forecasts["outer"], "forecasts")
    for stage in ("dev", "refit", "outer"):
        raw.check_tree(root, stage)
    checkers = {name: audit.hash_file(repo / name) for name in CHECKER_CODE}
    binding = dict(
        protocol_sha256=ph,
        selection_sha256=sh,
        inner_review_sha256=rh,
        freeze_sha256=fh,
        forecasts_sha256=oh,
        checker_sha256=checkers["validation/replay_geo_outer.py"],
        checker_code=checkers,
    )
    return SimpleNamespace(
        protocol=protocol,
        selection=selection,
        control=control,
        frozen=frozen["heads"],
        forecast_index=forecasts["outer"],
        binding=binding,
    )


def source_evidence(protocol):
    return dict(
        raw={name: protocol["raw"][name] for name in raw.RAW["SODA"]}, archive=protocol["archives"]["SODA"]
    )


def checked_source(data, protocol, repo=REPO):
    """Authenticate raw and decoded SODA, then retain only the two registered windows."""
    records = raw.verify_sources(data, repo, ("SODA",))
    found = {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in records.items()}
    source = inner.load_source(data, "SODA")
    evidence = source_evidence(protocol)
    same(found, evidence["raw"], "raw SODA receipt differs")
    same(raw.archive_fingerprint(source, "SODA"), evidence["archive"], "decoded SODA digest differs")
    return SimpleNamespace(
        fit_fields=source.fields[0, 24:887].copy(),
        fit_labels=source.labels[0, 2:72].copy(),
        val_fields=source.fields[0, 924:1223].copy(),
        val_labels=source.labels[0, 77:100].copy(),
        wet=source.wet.copy(),
        lat=source.lat.copy(),
        lon=source.lon.copy(),
    )


def calendar(lead, season, split):
    import numpy as np

    need(lead in LEADS and season in SEASONS and split in ("fit", "val"), "invalid task calendar")
    begin, end, offset, stop = (2, 72, 24, 887) if split == "fit" else (77, 100, 924, 1223)
    target = 24 + 12 * np.arange(begin, end) + season - 1
    # Last input is lead months before the center of the three-month target season.
    months = target[:, None] + 1 - lead + np.arange(-2, 1)
    need(months.min() >= offset and months.max() < stop, "window crosses authenticated segment")
    return months - offset


def cell_inputs(source, lead, season, split):
    import numpy as np

    fields = getattr(source, f"{split}_fields")
    labels = getattr(source, f"{split}_labels")
    n, length = (70, 863) if split == "fit" else (23, 299)
    need(fields.shape == (length, 2, 24, 72) and labels.shape == (n, 12), "unexpected source segment")
    x = np.ascontiguousarray(fields[calendar(lead, season, split)])
    y = labels[:, season - 1].astype(np.float64)
    need(
        x.shape == (n, 3, 2, 24, 72)
        and x.dtype == np.float32
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid input or target",
    )
    return x, y


def signed_arrays(path, sha, shapes):
    import numpy as np

    payload = inner.signed_payload(path, sha)
    with np.load(io.BytesIO(payload), allow_pickle=False) as loaded:
        need(len(loaded.files) == len(shapes) and set(loaded.files) == set(shapes), "incorrect NPZ fields")
        arrays = {k: loaded[k] for k in shapes}
    for k, shape in shapes.items():
        v = arrays[k]
        need(v.shape == shape and v.dtype == np.float64 and np.isfinite(v).all(), f"invalid NPZ array {k}")
    return arrays


def receipts(root, context, task, replay):
    """Authenticate all manifest links and exact per-cell artifact memberships."""
    token = raw.identity(task)
    head = context.frozen[token]
    paths = {stage: root / stage / token for stage in ("dev", "refit", "outer")}
    for stage, files in (("dev", inner.FILES), ("refit", {"head.npz"}), ("outer", {"predictions.npz"})):
        directory = paths[stage]
        need(directory.is_dir() and not directory.is_symlink(), "missing cell directory")
        need(
            {p.name for p in directory.iterdir()} == files | {"done.json"}, f"wrong {stage} cell membership"
        )

    dev = inner.signed_json(paths["dev"] / "done.json", head["origin"])
    expected = dict(
        id=token,
        stage="develop",
        protocol=context.binding["protocol_sha256"],
        params=inner.PARAMS[task[0]],
        n_pre=2919,
        n_fit=50,
        n_val=15,
        updates=368,
    )
    need(set(dev) == set(expected) | {"elapsed", "artifacts"}, "invalid development receipt")
    for k, v in expected.items():
        same(dev[k], v, "development identity differs")
    need(type(dev["elapsed"]) in (int, float) and 0 <= dev["elapsed"] < math.inf, "bad telemetry")
    need(set(dev["artifacts"]) == inner.FILES, "incorrect development artifacts")
    selected = f"pre{head['pre_epoch']:02d}.pt"
    same(dev["artifacts"][selected], head["pre_sha256"], "wrong selected checkpoint digest")
    for name, sha in dev["artifacts"].items():
        if not replay or name != selected:
            audit.signed(paths["dev"] / name, sha)

    fitted = inner.signed_json(paths["refit"] / "done.json", head["done"])
    expected = dict(
        id=token,
        stage="refit",
        protocol=context.binding["protocol_sha256"],
        params=inner.PARAMS[task[0]],
        control=context.control,
        input={k: head[k] for k in ("id", "origin", "pre_sha256", "pre_epoch", "mode")},
        artifacts={"head.npz": head["head"]},
    )
    same(fitted, expected, "incorrect frozen fitting receipt")
    outer_sha = context.forecast_index[token]
    prediction = inner.signed_json(paths["outer"] / "done.json", outer_sha)
    expected = dict(
        freeze=context.binding["freeze_sha256"], id=token, head=head, predictions=prediction["predictions"]
    )
    same(prediction, expected, "incorrect outer forecast receipt")
    evidence = dict(
        origin=head["origin"],
        pre_sha256=head["pre_sha256"],
        done=head["done"],
        head=head["head"],
        outer_done=outer_sha,
        predictions=prediction["predictions"],
    )
    if replay:
        network, evidence["state"] = inner.load_network(
            paths["dev"] / selected, head["pre_sha256"], task[0]
        )
        fit = signed_arrays(paths["refit"] / "head.npz", head["head"], HEAD)
        val = signed_arrays(paths["outer"] / "predictions.npz", prediction["predictions"], FORECAST)
        return evidence, network, fit, val
    audit.signed(paths["refit"] / "head.npz", head["head"])
    audit.signed(paths["outer"] / "predictions.npz", prediction["predictions"])
    return evidence


def correction(features, source, truth, mode):
    """Independent penalized least-squares solution using an augmented design."""
    import numpy as np

    center, scale = features.mean(axis=0), features.std(axis=0)
    if mode == "source":
        theta = np.zeros(17, dtype=np.float64)
    else:
        need(mode == "ridge", "unregistered correction mode")
        design = standardized(features, center, scale)
        matrix = np.vstack((design, math.sqrt(70) * np.eye(17)))
        target = np.concatenate((truth - source, np.zeros(17)))
        theta = np.linalg.lstsq(matrix, target, rcond=None)[0]
    return center, scale, theta


def standardized(features, center, scale):
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    z = np.zeros_like(features)
    active = scale > 1e-6
    z[:, active] = (features[:, active] - center[active]) / scale[active]
    return np.column_stack((z, np.ones(len(features))))


def corrected(source, features, adj):
    center, scale, theta = adj
    return source + standardized(features, center, scale) @ theta


def projected_residual(xfit, yfit, xval, yval):
    """Fit each block with an SVD ridge filter; unsupported blocks need no solve."""
    import numpy as np

    need(
        xfit.shape == yfit.shape
        and xval.shape == yval.shape
        and xfit.shape[0] == 70
        and xval.shape[0] == 23
        and xfit.shape[1:] == xval.shape[1:]
        and xfit.ndim == 4
        and xfit.shape[1] == 3
        and xfit.shape[-1] == 4,
        "bad projection dimensions",
    )
    blocks = xfit.shape[2]

    def matrix(values):
        return values.transpose(2, 0, 1, 3).reshape(blocks, len(values), 12).astype(np.float64)

    x, y, v, target = (matrix(q) for q in (xfit, yfit, xval, yval))
    xmean, ymean = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    scale = x.std(axis=1, keepdims=True)
    varying = scale > 1e-6
    xscaled = np.divide(x - xmean, scale, out=np.zeros_like(x), where=varying)
    vscaled = np.divide(v - xmean, scale, out=np.zeros_like(v), where=varying)
    training_target = y - ymean
    predicted = np.broadcast_to(ymean, target.shape).copy()
    active = varying.any(axis=(1, 2)) & (training_target != 0).any(axis=(1, 2))
    if active.any():
        left, singular, right = np.linalg.svd(xscaled[active], full_matrices=False)
        # The ridge acts on the sample-mean loss, with the intercept unpenalized.
        filter_ = singular / (singular**2 + 70 * 0.1)
        weight = (right.transpose(0, 2, 1) * filter_[:, None, :]) @ (
            left.transpose(0, 2, 1) @ training_target[active]
        )
        predicted[active] += vscaled[active] @ weight
    residual = target - predicted
    sums = np.array([np.sum(residual**2), np.sum((target - ymean) ** 2)], dtype=np.float64)
    return residual.reshape(blocks, 23, 3, 4).transpose(1, 2, 0, 3).copy(), sums


def geographic_proxies(source):
    """Construct coarse persistence, uniform heat and area-balanced tilt independently."""
    import numpy as np

    lat = source.lat.astype(np.float64)
    lon = source.lon.astype(np.float64) % 360
    eq = np.abs(lat[:, None]) <= 5
    area = np.cos(np.deg2rad(lat))[:, None]
    s0 = eq & (lon >= 190) & (lon <= 240) & source.wet[0, 0]
    heat_box = eq & (lon >= 120) & (lon <= 280) & source.wet[0, 1]
    west = heat_box & (lon < 200)
    east = heat_box & ~west
    need(s0.any() and west.any() and east.any(), "empty thermal or persistence support")
    s0_weight = area * s0
    s0_weight /= s0_weight.sum()
    h_weight = area * heat_box
    h_weight /= h_weight.sum()
    heat = heat_box.astype(np.float64)
    tilt = west.astype(np.float64) - east
    tilt = (tilt - np.sum(tilt * h_weight)) * heat_box
    tilt /= np.sqrt(np.sum(tilt**2 * h_weight))
    need(
        abs(np.sum(tilt * h_weight)) < 1e-14 and abs(np.sum(tilt**2 * h_weight) - 1) < 1e-14,
        "invalid area-balanced tilt",
    )
    return s0_weight, (heat, tilt)


def changed_pair(pair, residuals, index, shift):
    import numpy as np
    import torch

    branch = 0 if index in (0, 2, 3, 6) else 1
    values = pair[branch].numpy()
    donor = (np.arange(len(values)) - shift) % len(values)
    if index >= 6:
        res = residuals[branch]
        changed = (values.astype(np.float64) - res + res[donor]).astype(np.float32)
    elif index in (0, 1):
        changed = values[donor]
    else:
        channels = slice(0, 2) if index in (2, 4) else slice(2, 4)
        changed = values.copy()
        changed[..., channels] = values[donor, ..., channels]
    result = list(pair)
    result[branch] = torch.from_numpy(np.ascontiguousarray(changed))
    return tuple(result)


def predict_features(net, pair, g):
    import numpy as np
    import torch

    z = net.features(*pair, g)
    f = net.readout(z).squeeze(-1)
    need(
        z.shape == (len(pair[0]), 16)
        and f.shape == (len(pair[0]),)
        and bool(torch.isfinite(z).all() and torch.isfinite(f).all()),
        "invalid network output",
    )
    return f.numpy().astype(np.float64), z.numpy().astype(np.float64)


def masks_for(geom, n, cache):
    import torch

    if n not in cache:
        cache[n] = geom.take(torch.zeros(n, dtype=torch.long))
    return cache[n]


def pair_batches(net, x, geom, batches, cache):
    import torch

    parts = [net.branches(torch.from_numpy(x[s]), masks_for(geom, len(x[s]), cache)) for s in batches]
    return tuple(torch.cat(values) for values in zip(*parts))


def replay_cell(net, xfit, yfit, xval, yval, geom, proxies, mode):
    """Replay fit, all normal outputs, 32 branch shifts and the four thermal signs."""
    import numpy as np
    import torch

    cache = {}

    def geom_for(n):
        return masks_for(geom, n, cache)

    with torch.no_grad():
        subs = np.array_split(np.arange(70), 3)
        fit_rows = [
            predict_features(
                net, net.branches(torch.from_numpy(xfit[s]), geom_for(len(s))), geom_for(len(s))
            )
            for s in subs
        ]
        fit_source, fit_features = (np.concatenate(v) for v in zip(*fit_rows))
        adj = correction(fit_features, fit_source, yfit, mode)
        fit = dict(
            truth=yfit,
            source=fit_source,
            features=fit_features,
            center=adj[0],
            scale=adj[1],
            theta=adj[2],
            fit_pred=corrected(fit_source, fit_features, adj),
        )

        fit_pair = pair_batches(net, xfit, geom, (slice(0, 32), slice(32, 64), slice(64, 70)), cache)
        val_pair = net.branches(torch.from_numpy(xval), geom_for(23))
        val_source, val_features = predict_features(net, val_pair, geom_for(23))
        local, second = (v.numpy() for v in fit_pair)
        local_val, second_val = (v.numpy() for v in val_pair)
        local_res, local_q = projected_residual(second, local, second_val, local_val)
        second_res, second_q = projected_residual(local, second, local_val, second_val)
        residuals = (local_res, second_res)
        interventions = np.empty((8, 4, 23), dtype=np.float64)
        for i in range(len(PATHS)):
            for j in (0, 2):
                pair_a = changed_pair(val_pair, residuals, i, SHIFTS[j])
                pair_b = changed_pair(val_pair, residuals, i, SHIFTS[j + 1])
                paired = tuple(torch.cat((p, q)) for p, q in zip(pair_a, pair_b))
                f, z = predict_features(net, paired, geom_for(46))
                interventions[i, j : j + 2] = corrected(f, z, adj).reshape(2, 23)

        weight, patterns = proxies
        thermal = []
        for pattern in patterns:
            fields = np.concatenate((xval, xval), axis=0)
            fields[:23, :, 1] += (0.2 * pattern).astype(np.float32)
            fields[23:, :, 1] -= (0.2 * pattern).astype(np.float32)
            need(
                np.array_equal(fields[:23, :, 0], xval[:, :, 0])
                and np.array_equal(fields[23:, :, 0], xval[:, :, 0]),
                "thermal SST field changed",
            )
            f, z = predict_features(net, net.branches(torch.from_numpy(fields), geom_for(46)), geom_for(46))
            thermal.extend(corrected(f, z, adj).reshape(2, 23))

    val = dict(
        truth=yval,
        source=val_source,
        features=val_features,
        forecast=corrected(val_source, val_features, adj),
        persistence=np.sum(xval[:, -1, 0].astype(np.float64) * weight, axis=(1, 2)),
        interventions=interventions,
        thermal=np.stack(thermal),
        projection_ss=np.stack((local_q, second_q)),
    )
    return fit, val


def compare(fit, val, fit_saved, val_saved, mode):
    import numpy as np

    need(
        np.array_equal(fit["truth"], fit_saved["truth"])
        and np.array_equal(val["truth"], val_saved["truth"]),
        "stored labels differ from authenticated SODA",
    )
    old_adj = correction(fit_saved["features"], fit_saved["source"], fit_saved["truth"], mode)
    for name, value in zip(("center", "scale", "theta"), old_adj):
        inner.near(value, fit_saved[name], 1e-9, f"archived correction {name} differs")
    inner.near(
        corrected(fit_saved["source"], fit_saved["features"], old_adj),
        fit_saved["fit_pred"],
        1e-8,
        "archived fit forecast differs",
    )
    inner.near(
        corrected(val_saved["source"], val_saved["features"], old_adj),
        val_saved["forecast"],
        1e-8,
        "archived outer forecast differs",
    )
    if mode == "source":
        need(
            np.array_equal(val_saved["source"], val_saved["forecast"]) and not np.any(fit_saved["theta"]),
            "source forecast has an unexpected correction",
        )
    errors = {
        f"fit_{name}": inner.near(fit[name], fit_saved[name], TOL, f"fit {name} differs") for name in HEAD
    }
    for name in FORECAST:
        if name != "projection_ss":
            errors[name] = inner.near(val[name], val_saved[name], TOL, f"outer {name} differs")
    for i, path in enumerate(PATHS):
        for j, shift in enumerate(SHIFTS):
            errors[f"interventions.{path}.{shift:+d}"] = float(
                np.max(np.abs(val["interventions"][i, j] - val_saved["interventions"][i, j]))
            )
    for i, name in enumerate(THERMAL):
        errors[f"thermal.{name}"] = float(np.max(np.abs(val["thermal"][i] - val_saved["thermal"][i])))
    need((val_saved["projection_ss"] >= 0).all(), "negative archived projection squares")
    delta = np.abs(val["projection_ss"] - val_saved["projection_ss"])
    relative = float((delta / np.maximum(1.0, val_saved["projection_ss"])).max())
    need(
        math.isfinite(relative) and relative <= PROJECTION_REL_TOL,
        f"projection SSE differs: rel={relative:.9g}",
    )
    errors["projection_ss"] = float(delta.max())
    for i, branch in enumerate(("local", "second")):
        for j, kind in enumerate(("residual", "reference")):
            errors[f"projection_ss.{branch}.{kind}"] = float(delta[i, j])
    return errors, relative


def job_tasks(job):
    seed, season, lead = job
    return tuple((model, lead, season, seed) for model in MODELS)


def job_name(job):
    seed, season, lead = job
    return f"{seed}-S{season:02d}-L{lead:02d}"


def jobs_for(part, parts):
    need(type(part) is int and parts == PARTS and 0 <= part < parts, "invalid review partition")
    return JOBS[part::parts]


def dir_path(directory):
    directory.mkdir(exist_ok=True)
    need(directory.is_dir() and not directory.is_symlink(), "invalid review directory")
    return directory


def publish(destination, content):
    """Publish without overwrite, permitting only identical bytes on a retry."""
    fd, temp_name = tempfile.mkstemp(prefix=".geo-outer-", dir=destination.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            if os.name == "nt":
                temp.rename(destination)
            else:
                os.link(temp, destination)
        except FileExistsError:
            audit.regular(destination)
            need(destination.read_bytes() == content, f"conflicting review output {destination.name}")
    finally:
        temp.unlink(missing_ok=True)


def write_seal(root, name, doc):
    content = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha = hashlib.sha256(content).hexdigest()
    publish(root / f"{name}.json", content)
    publish(root / f"{name}.sha256", (sha + "\n").encode("ascii"))
    need(inner.seal(root, name) == (doc, sha), "review seal readback differs")
    return sha


def complete_seal(directory, name):
    return (directory / f"{name}.json").exists() and (directory / f"{name}.sha256").exists()


def review_members(directory):
    """An interrupted atomic write may have left an uncommitted temporary file."""
    entries = set()
    for path in directory.iterdir():
        if path.name.startswith(".geo-outer-") and path.is_file() and not path.is_symlink():
            continue
        entries.add(path.name)
    return entries


def initialize_worker(root, context, source, directory):
    global _CTX
    import torch
    from ocean_geo.grid import compile_grid

    configure_environment()
    raw.configure_threads()
    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "worker must have one CPU thread")
    geometry = compile_grid(torch.from_numpy(source.wet))
    proxies = geographic_proxies(source)
    for name in ("fit_fields", "fit_labels", "val_fields", "val_labels", "wet", "lat", "lon"):
        getattr(source, name).setflags(write=False)
    _CTX = SimpleNamespace(
        root=root, context=context, source=source, directory=directory, geometry=geometry, proxies=proxies
    )


def replay_job(job):
    d = _CTX
    _, season, lead = job
    xfit, yfit = cell_inputs(d.source, lead, season, "fit")
    xval, yval = cell_inputs(d.source, lead, season, "val")
    cells = {}
    for task in job_tasks(job):
        token = raw.identity(task)
        try:
            evidence, network, head, forecast = receipts(d.root, d.context, task, replay=True)
            mode = d.context.frozen[token]["mode"]
            fit, val = replay_cell(network, xfit, yfit, xval, yval, d.geometry, d.proxies, mode)
            errors, relative = compare(fit, val, head, forecast, mode)
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            raise ValueError(f"{token}: {exc}") from exc
        cells[token] = dict(**evidence, max_abs_by_field=errors, max_projection_rel=relative)
    doc = dict(version=1, binding=d.context.binding, job=list(job), cells=cells)
    sha = write_seal(d.directory, job_name(job), doc)
    print(f"Outer replay {job_name(job)} checked 3 cells", flush=True)
    return job, sha


def nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def checked_group(root, context, directory, job, verify_artifacts):
    doc, sha = inner.seal(directory, job_name(job))
    need(
        set(doc) == {"version", "binding", "job", "cells"} and doc["version"] == 1,
        "incorrect review group fields",
    )
    same(doc["binding"], context.binding, "review group bound to different inputs or code")
    same(doc["job"], list(job), "review group identity differs")
    need(
        set(doc["cells"]) == {raw.identity(task) for task in job_tasks(job)},
        "review group cell coverage differs",
    )
    for task in job_tasks(job):
        token = raw.identity(task)
        cell = doc["cells"][token]
        need(
            set(cell) == set(GROUP_HASHES) | {"max_abs_by_field", "max_projection_rel"},
            "invalid cell evidence",
        )
        need(all(raw.digest_ok(cell[k]) for k in GROUP_HASHES), "invalid cell evidence digest")
        if verify_artifacts:
            expected = receipts(root, context, task, replay=False)
            same(
                {k: cell[k] for k in expected}, expected, "review evidence no longer matches cell artifacts"
            )
        else:
            for name in ("origin", "pre_sha256", "done", "head"):
                same(
                    cell[name],
                    context.frozen[token][name],
                    "review evidence differs from frozen checkpoint",
                )
            same(
                cell["outer_done"],
                context.forecast_index[token],
                "review evidence differs from forecast manifest",
            )
        errors, relative = cell["max_abs_by_field"], cell["max_projection_rel"]
        need(
            set(errors) == set(FIELDS) and all(nonnegative(v) for v in errors.values()),
            "invalid cell errors",
        )
        need(
            all(v <= TOL for k, v in errors.items() if k not in PROJECTION_FIELDS)
            and nonnegative(relative)
            and relative <= PROJECTION_REL_TOL,
            "cell replay tolerance exceeded",
        )
        need(errors["fit_truth"] == errors["truth"] == 0, "review reports incorrect label")
        for name, prefix in (
            ("interventions", "interventions."),
            ("thermal", "thermal."),
            ("projection_ss", "projection_ss."),
        ):
            need(
                errors[name] == max(v for k, v in errors.items() if k.startswith(prefix)),
                "inconsistent detailed maximum",
            )
    return sha, doc["cells"]


def summarize(cells):
    need(bool(cells), "empty review results")
    for field in UNIQUE_HASHES:
        need(len({cell[field] for cell in cells.values()}) == len(cells), f"duplicate replay {field}")
    maxima = {k: max(cell["max_abs_by_field"][k] for cell in cells.values()) for k in FIELDS}
    n = len(cells)
    return dict(
        cells=n,
        states=n,
        fit_predictions=n * 70,
        source_predictions=n * 23,
        forecasts=n * 23,
        persistence=n * 23,
        intervention_predictions=n * 8 * 4 * 23,
        thermal_predictions=n * 4 * 23,
        projection_ss=n * 4,
        max_abs=max(v for k, v in maxima.items() if k not in PROJECTION_FIELDS),
        max_abs_by_field=maxima,
        max_projection_rel=max(cell["max_projection_rel"] for cell in cells.values()),
    )


def collect_part(root, context, part, parts, verify_artifacts):
    directory = root / "review" / f"p{part}"
    all_jobs = jobs_for(part, parts)
    expected_files = {f"{job_name(job)}.{suffix}" for job in all_jobs for suffix in ("json", "sha256")}
    need(review_members(directory) == expected_files, "incomplete or unexpected review groups")
    groups, cells = {}, {}
    for job in all_jobs:
        sha, group = checked_group(root, context, directory, job, verify_artifacts)
        need(not (set(cells) & set(group)), "duplicate review group cell")
        groups[job_name(job)] = sha
        cells.update(group)
    expected = {raw.identity(task) for job in all_jobs for task in job_tasks(job)}
    need(set(cells) == expected, "partition coverage differs")
    doc = dict(
        version=1,
        part=part,
        parts=parts,
        binding=context.binding,
        source=source_evidence(context.protocol),
        groups=groups,
        **summarize(cells),
    )
    return doc, cells


def resource_check(workers):
    env = os.environ
    need(type(workers) is int and 1 <= workers <= 16, "worker count must be between 1 and 16")
    need(
        bool(env.get("SLURM_JOB_ID"))
        and int(env.get("SLURM_NNODES", "1")) == 1
        and int(env.get("SLURM_NTASKS", "1")) == 1,
        "review requires one Slurm node and supervisor",
    )
    need(workers <= int(env.get("SLURM_CPUS_PER_TASK", "1")), "insufficient allocated CPUs")
    if hasattr(os, "sched_getaffinity"):
        need(workers <= len(os.sched_getaffinity(0)), "insufficient CPU affinity")


def run_part(root, data, workers, part, parts, resume=False):
    configure_environment()
    resource_check(workers)
    root, data = Path(root), Path(data)
    p, q = root.resolve(), data.resolve()
    need(p != q and p not in q.parents and q not in p.parents, "run and archive paths overlap")
    expected_jobs = jobs_for(part, parts)
    context = attest(root)
    source = checked_source(data, context.protocol)
    directory = dir_path(root / "review")
    name = f"p{part}"
    partition = dir_path(directory / name)
    if not resume:
        need(
            not any(partition.iterdir())
            and not any((directory / f"{name}.{s}").exists() for s in ("json", "sha256")),
            "review part already exists; use --resume",
        )
    else:
        expected_files = {f"{job_name(job)}.{s}" for job in expected_jobs for s in ("json", "sha256")}
        need(review_members(partition) <= expected_files, "unexpected review group files")

    pending = []
    for job in expected_jobs:
        if resume and complete_seal(partition, job_name(job)):
            checked_group(root, context, partition, job, verify_artifacts=True)
        else:
            pending.append(job)
    if pending:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(root, context, source, partition),
        ) as pool:
            for expected, (completed, sha) in zip(pending, pool.map(replay_job, pending, chunksize=1)):
                need(completed == expected and raw.digest_ok(sha), "incomplete worker result")

    # Verify the code and signed manifests a second time, after all workers have exited.
    end = attest(root)
    same(end.binding, context.binding, "outer replay inputs or code changed during review")
    result, _ = collect_part(root, end, part, parts, verify_artifacts=False)
    sha = write_seal(directory, name, result)
    print(
        f"Outer review part={part} cells={result['cells']} max_abs={result['max_abs']:.9g} "
        f"max_projection_rel={result['max_projection_rel']:.9g} sha256={sha}",
        flush=True,
    )
    return result


def close(root, parts):
    configure_environment()
    root = Path(root)
    need(parts == PARTS, "incorrect number of review partitions")
    context = attest(root)
    directory = root / "review"
    need(directory.is_dir() and not directory.is_symlink(), "missing review directory")
    cells, part_hashes = {}, {}
    expected_entries = {f"p{i}{suffix}" for i in range(parts) for suffix in ("", ".json", ".sha256")}
    need(review_members(directory) == expected_entries, "unexpected review partition files")
    for i in range(parts):
        name = f"p{i}"
        recorded, sha = inner.seal(directory, name)
        need(
            (directory / name).is_dir() and not (directory / name).is_symlink(), "invalid review partition"
        )
        recomputed, part_cells = collect_part(root, context, i, parts, verify_artifacts=True)
        same(recorded, recomputed, "partition summary differs")
        need(not (set(cells) & set(part_cells)), "duplicate cell across review partitions")
        cells.update(part_cells)
        part_hashes[name] = sha
    need(set(cells) == IDENTITIES, "global review coverage differs")
    end = attest(root)
    same(end.binding, context.binding, "outer replay inputs or code changed during closure")
    result = dict(
        version=1,
        **context.binding,
        parts=parts,
        part_sha256=part_hashes,
        source=source_evidence(context.protocol),
        **summarize(cells),
    )
    sha = write_seal(root, "outer_review", result)
    print(
        f"Outer review PASS cells={result['cells']} states={result['states']} "
        f"forecasts={result['forecasts']} interventions={result['intervention_predictions']} "
        f"thermal={result['thermal_predictions']} max_abs={result['max_abs']:.9g} "
        f"max_projection_rel={result['max_projection_rel']:.9g} review_sha256={sha}",
        flush=True,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--root", required=True, type=Path)
    run.add_argument("--data", required=True, type=Path)
    run.add_argument("--workers", required=True, type=int)
    run.add_argument("--part", required=True, type=int)
    run.add_argument("--parts", required=True, type=int)
    run.add_argument("--resume", action="store_true")
    finish = commands.add_parser("close")
    finish.add_argument("--root", required=True, type=Path)
    finish.add_argument("--parts", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run_part(args.root, args.data, args.workers, args.part, args.parts, args.resume)
        else:
            close(args.root, args.parts)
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
        print(f"Outer review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
