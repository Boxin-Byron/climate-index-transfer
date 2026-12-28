"""Independently replay all geographic inner candidates and seal a successful review."""

import argparse
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace

from validation import replay_cell as raw_audit
from validation import replay_memory as audit


REPO = Path(__file__).resolve().parents[1]
MODELS = ("A", "B", "C")
LEADS = tuple(range(2, 24))
SEASONS = tuple(range(1, 13))
SEEDS = (42, 43, 44, 45, 46)
PRE = (1, 4)
MODES = ("source", "ridge")
BANDS = ((2, 6), (7, 12), (13, 23))
PARAMS = {"A": 3057, "B": 2865, "C": 3041}
TASKS = tuple(itertools.product(MODELS, LEADS, SEASONS, SEEDS))
SPLITS = dict(CMIP5=[2, 141], inner_fit=[2, 52], inner_val=[57, 72], outer_fit=[2, 72], outer_val=[77, 100])
CONFIG = dict(
    batch=32,
    lr=0.003,
    weight_decay=0.01,
    clip=1.0,
    dropout=0.1,
    ridge=1.0,
    scale_floor=1e-6,
    draws=10000,
    block_years=3,
    bootstrap_seed=20261228,
)
CORE = {
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/train.py",
    "ocean_cell/__init__.py",
    "ocean_cell/training.py",
    "ocean_cell/contract.py",
    "ocean_cell/DESIGN.md",
    "scripts/cell_batch.py",
    "docs/zenodo-4646653.json",
    "ocean_geo/__init__.py",
    "ocean_geo/grid.py",
    "ocean_geo/models.py",
    "ocean_geo/contract.py",
    "ocean_geo/train.py",
    "ocean_geo/PLAN.md",
}
FILES = {"pre01.pt", "pre04.pt", "inner.npz"}
SHAPES = dict(
    truth=(65,),
    base=(2, 65),
    features=(2, 65, 16),
    fit_pred=(2, 2, 50),
    pred=(2, 2, 15),
    center=(2, 16),
    scale=(2, 16),
    theta=(2, 17),
    epoch_mse=(4,),
)
INNER_FIELDS = (
    "model",
    "band",
    "pre_epoch",
    "mode",
    "rmse",
    "r",
    "mean_fit_rmse",
    "mean_seed_rmse",
    "bias",
    "sd_ratio",
    "n_cells",
    "minimum",
    "delta_rmse",
    "paired_se",
    "eligible",
    "selected",
)
LEARNING_FIELDS = ("model", "pre_epoch", "mean_cmip_mse")
TOL = 1e-4
need, same = audit.need, audit.same


def signed_payload(path, expected):
    audit.regular(path)
    payload = path.read_bytes()
    need(
        raw_audit.digest_ok(expected) and hashlib.sha256(payload).hexdigest() == expected,
        f"digest mismatch {path.name}",
    )
    return payload


def signed_json(path, expected):
    def unique(pairs):
        doc = dict(pairs)
        need(len(doc) == len(pairs), "duplicate JSON field")
        return doc

    doc = json.loads(signed_payload(path, expected), object_pairs_hook=unique)
    need(isinstance(doc, dict), "expected JSON object")
    json.dumps(doc, allow_nan=False)
    return doc


def seal(root, name):
    need(root.is_dir() and not root.is_symlink(), "invalid run directory")
    sidecar = root / f"{name}.sha256"
    audit.regular(sidecar)
    sha = sidecar.read_text(encoding="ascii").strip()
    return signed_json(root / f"{name}.json", sha), sha


def publish_review(root, doc):
    """Publish immutable review artifacts; exact existing bytes allow an interrupted retry."""
    payload = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha = hashlib.sha256(payload).hexdigest()
    for name, content in (
        ("inner_review.json", payload),
        ("inner_review.sha256", (sha + "\n").encode("ascii")),
    ):
        target = root / name
        fd, temp_name = tempfile.mkstemp(prefix=".inner_review-", dir=root)
        temp = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                if os.name == "nt":
                    temp.rename(target)
                else:
                    os.link(temp, target)
            except FileExistsError:
                audit.regular(target)
                need(target.read_bytes() == content, "conflicting existing review")
        finally:
            temp.unlink(missing_ok=True)
    need(seal(root, "inner_review") == (doc, sha), "review seal readback differs")
    return sha


def load_source(data, name):
    """Independently decode the raw NetCDF archive for source authentication."""
    import numpy as np
    from scipy.io import netcdf_file

    members, rows, channels = {"CMIP5": (21, 141, ("sst1", "t300")), "SODA": (1, 100, ("sst", "t300"))}[
        name
    ]
    input_file, label_file = raw_audit.RAW[name]
    fields = np.empty((members, rows * 12 + 24, 2, 24, 72), np.float32)
    labels = np.empty((members, rows, 12), np.float32)

    def coordinate(nc, key, expected):
        actual = np.array(nc.variables[key][:], dtype=np.float64, copy=True)
        need(
            actual.shape == expected.shape and np.allclose(actual, expected, rtol=0, atol=1e-4),
            "raw coordinate differs",
        )
        return actual.astype(np.float32)

    def values(nc, key, shape):
        var = nc.variables[key]
        need(var.shape == shape, "raw NetCDF variable dimensions differ")
        need(
            np.allclose(getattr(var, "scale_factor", 1), 1)
            and np.allclose(getattr(var, "add_offset", 0), 0),
            "packed NetCDF variable",
        )
        return var

    def finite(block):
        need(np.isfinite(block).all() and np.abs(block).max() <= 100, "invalid raw anomaly")

    with netcdf_file(str(data / input_file), "r", mmap=True) as nc:
        coordinate(nc, "lev", np.arange(1, 37))
        lat = coordinate(nc, "lat", np.arange(-55, 65, 5))
        lon = coordinate(nc, "lon", np.arange(0, 360, 5))
        for c, key in enumerate(channels):
            var = values(nc, key, (members * rows, 36, 24, 72))
            for member in range(members):
                block = np.array(var[member * rows : (member + 1) * rows], dtype=np.float32, copy=True)
                finite(block)
                need(np.array_equal(block[1:, :24], block[:-1, 12:]), "raw member overlap differs")
                # The first complete 36-month window is followed by each successive twelve new months.
                fields[member, :36, c] = block[0]
                fields[member, 36:, c] = block[1:, 24:].reshape(-1, 24, 72)
            del var
    with netcdf_file(str(data / label_file), "r", mmap=True) as nc:
        coordinate(nc, "lev", np.arange(1, 13))
        shape = nc.variables["pr"].shape
        need(shape in ((members * rows, 12), (members * rows, 12, 1, 1)), "raw target dimensions differ")
        var = values(nc, "pr", shape)
        target = np.array(var[:], dtype=np.float32, copy=True).reshape(members, rows, 12)
        finite(target)
        labels[:] = target
        del var
    wet = (fields[:, :12] != 0).any(axis=1)
    return SimpleNamespace(name=name, fields=fields, labels=labels, wet=wet, lat=lat, lon=lon)


def protocol(root, data, repo):
    import numpy as np
    import torch

    doc, sha = seal(root, "protocol")
    expected = dict(
        name="independent-ocean-geography-v1",
        models=list(MODELS),
        seeds=list(SEEDS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        pre_epochs=list(PRE),
        modes=list(MODES),
        bands=[list(b) for b in BANDS],
        points_per_member=264,
        months=3,
        threads=1,
        params=PARAMS,
        config=CONFIG,
        splits=SPLITS,
        runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
    )
    need(set(doc) == set(expected) | {"archives", "raw", "code"}, "protocol fields differ")
    for key, value in expected.items():
        same(doc[key], value, f"protocol definition differs: {key}")
    raw_audit.checked_code(doc["code"], CORE, repo)
    sources = raw_audit.verify_sources(data, repo, ("CMIP5", "SODA"))
    same(
        doc["raw"],
        {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in sources.items()},
        "raw checksum receipt differs",
    )
    need(set(doc["archives"]) == {"CMIP5", "SODA"}, "unexpected archives")
    for name in ("CMIP5", "SODA"):
        source = load_source(data, name)
        same(raw_audit.archive_fingerprint(source, name), doc["archives"][name], "archive digest differs")
        if name == "CMIP5":
            del source
    # Whole-archive access ends with authentication. No outer SODA targets or fields enter replay.
    return sha, SimpleNamespace(
        fields=source.fields[:, :888].copy(), labels=source.labels[:, :72].copy(), wet=source.wet.copy()
    )


def calendar(lead, season):
    """Three causal months for each permitted target row; never cross a member."""
    import numpy as np

    need(lead in LEADS and season in SEASONS, "invalid cell calendar")
    rows = np.r_[2:52, 57:72]
    target = 24 + 12 * rows + season - 1
    months = target[:, None] - lead + np.arange(-1, 2)
    need(months.min() >= 0 and months.max() < 888, "input leaves inner archive prefix")
    need(np.array_equal(target + 1 - months[:, -1], np.full(65, lead)), "incorrect lead relative to target")
    return rows, months


def cell_inputs(source, lead, season):
    import numpy as np

    need(
        source.fields.shape == (1, 888, 2, 24, 72) and source.labels.shape == (1, 72, 12),
        "replay must use only the authenticated inner prefix",
    )
    rows, months = calendar(lead, season)
    x = np.ascontiguousarray(source.fields[0, months])
    y = source.labels[0, rows, season - 1].astype(np.float64)
    need(
        x.dtype == np.float32
        and x.shape == (65, 3, 2, 24, 72)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid inner samples",
    )
    return x, y


def receipt(root, task, ph, expected_sha):
    import numpy as np

    identity = raw_audit.identity(task)
    directory = root / "dev" / identity
    need({p.name for p in directory.iterdir()} == FILES | {"done.json"}, "unexpected cell files")
    done = signed_json(directory / "done.json", expected_sha)
    expected = dict(
        id=identity,
        stage="develop",
        protocol=ph,
        params=PARAMS[task[0]],
        n_pre=2919,
        n_fit=50,
        n_val=15,
        updates=368,
    )
    need(set(done) == set(expected) | {"elapsed", "artifacts"}, "receipt fields differ")
    for name, value in expected.items():
        same(done[name], value, "incorrect receipt binding")
    need(type(done["elapsed"]) in (int, float) and 0 <= done["elapsed"] < math.inf, "invalid telemetry")
    need(
        set(done["artifacts"]) == FILES and all(raw_audit.digest_ok(v) for v in done["artifacts"].values()),
        "incorrect receipt artifacts",
    )
    payload = signed_payload(directory / "inner.npz", done["artifacts"]["inner.npz"])
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        need(len(z.files) == len(SHAPES) and set(z.files) == set(SHAPES), "unexpected array set")
        arrays = {name: z[name] for name in SHAPES}
    for name, shape in SHAPES.items():
        value = arrays[name]
        need(
            value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
            f"invalid inner array {name}",
        )
    need((arrays["epoch_mse"] >= 0).all(), "negative training MSE")
    return directory, done["artifacts"], arrays


def load_network(path, expected, name):
    import torch
    from ocean_geo.models import build

    payload = signed_payload(path, expected)
    network = build(name).cpu().eval()
    need(
        sum(p.numel() * (2 if p.is_complex() else 1) for p in network.parameters()) == PARAMS[name],
        "parameter count differs",
    )
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    template = network.state_dict()
    need(isinstance(state, dict) and set(state) == set(template), "state keys differ")
    for key, expected_tensor in template.items():
        value = state[key]
        need(
            isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and value.shape == expected_tensor.shape
            and value.dtype == expected_tensor.dtype
            and value.layout == expected_tensor.layout
            and bool(torch.isfinite(value).all()),
            "invalid network tensor",
        )
    for key, value in network.named_buffers():
        need(torch.equal(state[key], value), "fixed network buffer differs")
    network.load_state_dict(state, strict=True)
    digest = audit.hash_lines(
        f"{key}:{raw_audit.array_hash(value.detach().numpy())}\n"
        for key, value in sorted(network.state_dict().items())
    )
    return network, digest


def predict(network, samples, geometry):
    """Use the common architecture API, but independently run the two branches and head."""
    import numpy as np
    import torch

    pred, features = [], []
    with torch.no_grad():
        # Preserve the temporal boundary and use balanced CPU batches to limit arithmetic drift.
        for positions in np.split(np.arange(65), (25, 50)):
            batch = torch.from_numpy(samples[positions])
            masks = geometry.take(torch.zeros(len(batch), dtype=torch.long))
            first, second = network.branches(batch, masks)
            vectors = network.features(first, second, masks)
            out = network.readout(vectors)[:, 0]
            need(
                vectors.shape == (len(batch), 16)
                and out.shape == (len(batch),)
                and bool(torch.isfinite(vectors).all() and torch.isfinite(out).all()),
                "invalid replay output",
            )
            pred.append(out.numpy().astype(np.float64))
            features.append(vectors.numpy().astype(np.float64))
    return np.concatenate(pred), np.concatenate(features)


def ridge(features, base, truth):
    """Recompute all 17 coefficients via augmented least squares instead of normal equations."""
    import numpy as np

    need(features.shape == (65, 16) and base.shape == truth.shape == (65,), "invalid ridge inputs")
    fitting = features[:50]
    center = fitting.mean(axis=0)
    scale = fitting.std(axis=0)
    standardized = np.zeros_like(features, dtype=np.float64)
    active = scale > 1e-6
    standardized[:, active] = (features[:, active] - center[active]) / scale[active]
    design = np.column_stack((standardized, np.ones(65)))
    system = np.vstack((design[:50], math.sqrt(50) * np.eye(17)))
    residual = np.r_[truth[:50] - base[:50], np.zeros(17)]
    theta = np.linalg.lstsq(system, residual, rcond=None)[0]
    return center, scale, theta, base + design @ theta


def near(a, b, tolerance, message):
    import numpy as np

    need(a.shape == b.shape, message)
    error = float(np.max(np.abs(a - b)))
    need(np.isfinite(error) and error <= tolerance, f"{message}: max_abs={error:.9g}")
    return error


def check_candidate(arrays, checkpoint, pred, features, truth):
    import numpy as np

    stored_base, stored_features = arrays["base"][checkpoint], arrays["features"][checkpoint]
    stored = np.concatenate((arrays["fit_pred"][checkpoint], arrays["pred"][checkpoint]), axis=-1)
    need(np.array_equal(stored_base, stored[0]), "source prediction changed across artifacts")
    center, scale, theta, adjusted = ridge(stored_features, stored_base, truth)
    for name, reconstructed in (("center", center), ("scale", scale), ("theta", theta)):
        near(reconstructed, arrays[name][checkpoint], 1e-9, f"archived ridge {name} differs")
    near(adjusted, stored[1], 1e-8, "archived ridge prediction differs")
    near(features, stored_features, TOL, "checkpoint readout features differ")
    _, _, _, replay_adjusted = ridge(features, pred, truth)
    return max(
        near(pred, stored[0], TOL, "checkpoint source forecast differs"),
        near(replay_adjusted, stored[1], TOL, "checkpoint ridge forecast differs"),
    )


def bootstrap_counts(draws=10000):
    import numpy as np

    starts = np.random.default_rng(20261228).integers(0, 15, (draws, 5))
    rows = ((starts[..., None] + np.arange(3)) % 15).reshape(draws, 15)
    return np.stack([(rows == year).sum(axis=1) for year in range(15)], axis=1).astype(np.float64)


def band_candidates(archived, truth, band, counts):
    """Five equal seeds before the cell metric; each cell has equal band weight."""
    import numpy as np

    first, last = band
    x = archived[:, :, :, :, first - 2 : last - 1, :]
    y = truth.T[:, None, :]
    fit_y, val_y = y[..., :50], y[..., 50:]
    result, scores = {}, {}
    for p, epoch in enumerate(PRE):
        for m, mode in enumerate(MODES):
            members = x[p, m]
            mean = members.mean(axis=0)
            fit_errors = mean[..., :50] - fit_y
            validation = mean[..., 50:]
            errors = validation - val_y
            sq = errors**2
            mean_centered = validation - validation[..., :1]
            truth_centered = val_y - val_y[..., :1]
            mean_centered -= mean_centered.mean(axis=-1, keepdims=True)
            truth_centered -= truth_centered.mean(axis=-1, keepdims=True)
            forecast_norm = np.linalg.norm(mean_centered, axis=-1)
            truth_norm = np.linalg.norm(truth_centered, axis=-1)
            cor = (
                float(
                    np.clip(
                        (mean_centered * truth_centered).sum(axis=-1) / (forecast_norm * truth_norm), -1, 1
                    ).mean()
                )
                if (forecast_norm > 0).all() and (truth_norm > 0).all()
                else ""
            )
            sd = float((forecast_norm / truth_norm).mean()) if (truth_norm > 0).all() else ""
            key = epoch, mode
            result[key] = dict(
                rmse=float(np.sqrt(sq.mean(axis=-1)).mean()),
                r=cor,
                mean_fit_rmse=float(np.sqrt((fit_errors**2).mean(axis=-1)).mean()),
                mean_seed_rmse=float(np.sqrt(((members[..., 50:] - val_y) ** 2).mean(axis=-1)).mean()),
                bias=float(errors.mean()),
                sd_ratio=sd,
                n_cells=12 * (last - first + 1),
            )
            # Convert the common circular-block draw into multiplicities; this is equivalent
            # to selecting each of the fifteen annual errors with its bootstrap frequency.
            by_year = sq.reshape(-1, 15).T
            scores[key] = np.sqrt(counts @ by_year / 15).mean(axis=1)
    priorities = lambda k: (MODES.index(k[1]), PRE.index(k[0]))
    minimum = min(result, key=lambda k: (result[k]["rmse"], *priorities(k)))
    for key, row in result.items():
        delta = row["rmse"] - result[minimum]["rmse"]
        paired_se = float(np.std(scores[key] - scores[minimum], ddof=1))
        row.update(
            minimum=int(key == minimum),
            delta_rmse=delta,
            paired_se=paired_se,
            eligible=int(delta <= paired_se + 1e-12),
        )
    selected = min((k for k, row in result.items() if row["eligible"]), key=priorities)
    for key, row in result.items():
        row["selected"] = int(key == selected)
    return result, dict(pre_epoch=selected[0], mode=selected[1])


def compare_table(payload, fields, expected, key_fields):
    import csv

    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    same(tuple(reader.fieldnames or ()), fields, "CSV fields differ")
    seen = []
    for row in reader:
        need(None not in row and all(v is not None for v in row.values()), "malformed CSV row")
        key = tuple(row[k] for k in key_fields)
        need(key in expected and key not in seen, "unexpected or duplicate CSV row")
        seen.append(key)
        audit.compare_row(row, expected[key])
    same(seen, list(expected), "CSV rows missing or out of order")


def replay(root, data, repo=REPO):
    # Set BLAS limits before loading NumPy from this CLI and independently fix Torch thread counts.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import torch
    from ocean_geo.grid import compile_grid

    raw_audit.configure_threads()
    root, data = map(Path, (root, data))
    a, b = root.resolve(), data.resolve()
    need(a != b and a not in b.parents and b not in a.parents, "run and source overlap")
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    ph, source = protocol(root, data, repo)
    selection, selection_sha = seal(root, "selection")
    expected = {
        "version",
        "protocol_sha256",
        "selector_sha256",
        "inner_sha256",
        "learning_sha256",
        "development",
        "chosen",
        "truth_sha256",
    }
    need(
        set(selection) == expected and selection["version"] == 1 and selection["protocol_sha256"] == ph,
        "selection receipt fields differ",
    )
    audit.signed(repo / "ocean_geo" / "select.py", selection["selector_sha256"])
    inner_csv = signed_payload(root / "inner.csv", selection["inner_sha256"])
    learning_csv = signed_payload(root / "learning.csv", selection["learning_sha256"])
    index = selection["development"]
    need(
        set(index) == set(map(raw_audit.identity, TASKS))
        and all(raw_audit.digest_ok(v) for v in index.values())
        and len(set(index.values())) == len(TASKS),
        "selection cell universe differs",
    )
    raw_audit.check_tree(root, "dev")
    truth = np.concatenate((source.labels[0, 2:52], source.labels[0, 57:72])).astype(np.float64)
    same(
        hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest(),
        selection["truth_sha256"],
        "truth digest differs",
    )
    geometry = compile_grid(torch.from_numpy(source.wet))
    archived = np.empty((3, 2, 2, 5, 12, 22, 65), np.float64)
    history = np.empty((3, 5, 12, 22, 4), np.float64)
    inputs_fit, inputs_val = set(), set()
    states, weight_files = set(), set()
    error = 0.0
    for lead, season in itertools.product(LEADS, SEASONS):
        x, y = cell_inputs(source, lead, season)
        _, months = calendar(lead, season)
        inputs_fit.update(months[:50].ravel())
        inputs_val.update(months[50:].ravel())
        for mi, model in enumerate(MODELS):
            for si, seed in enumerate(SEEDS):
                task = model, lead, season, seed
                identity = raw_audit.identity(task)
                directory, artifacts, arrays = receipt(root, task, ph, index[identity])
                need(np.array_equal(arrays["truth"], y), "cell target differs from SODA")
                for pi, epoch in enumerate(PRE):
                    filename = f"pre{epoch:02d}.pt"
                    network, state = load_network(directory / filename, artifacts[filename], model)
                    need(
                        state not in states and artifacts[filename] not in weight_files,
                        "duplicate checkpoint tensors",
                    )
                    states.add(state)
                    weight_files.add(artifacts[filename])
                    pred, features = predict(network, x, geometry)
                    error = max(error, check_candidate(arrays, pi, pred, features, y))
                position = (si, season - 1, lead - 2)
                archived[(mi, slice(None), slice(None)) + position] = np.concatenate(
                    (arrays["fit_pred"], arrays["pred"]), axis=-1
                )
                history[(mi,) + position] = arrays["epoch_mse"]
    need(len(states) == len(weight_files) == 2 * len(TASKS), "checkpoint replay coverage differs")
    need(
        inputs_fit == set(range(24, 647)) and inputs_val == set(range(684, 887)),
        "inner calendar coverage differs",
    )
    counts = bootstrap_counts()
    expected_rows, learning_rows, chosen = {}, {}, {}
    for mi, model in enumerate(MODELS):
        chosen[model] = {}
        for band in BANDS:
            tag = f"{band[0]}-{band[1]}"
            rows, chosen[model][tag] = band_candidates(archived[mi], truth, band, counts)
            for (epoch, mode), row in rows.items():
                expected_rows[(model, tag, str(epoch), mode)] = row
        for epoch in range(1, 5):
            learning_rows[(model, str(epoch))] = dict(
                mean_cmip_mse=float(history[mi, ..., epoch - 1].mean())
            )
    same(chosen, selection["chosen"], "selection differs")
    compare_table(inner_csv, INNER_FIELDS, expected_rows, ("model", "band", "pre_epoch", "mode"))
    compare_table(learning_csv, LEARNING_FIELDS, learning_rows, ("model", "pre_epoch"))
    final_protocol, final_ph = seal(root, "protocol")
    need(seal(root, "selection")[1] == selection_sha and final_ph == ph, "sealed inputs changed")
    raw_audit.checked_code(final_protocol["code"], CORE, repo)
    audit.signed(repo / "ocean_geo" / "select.py", selection["selector_sha256"])
    audit.signed(root / "inner.csv", selection["inner_sha256"])
    audit.signed(root / "learning.csv", selection["learning_sha256"])
    need(audit.hash_file(checker) == checker_sha, "checker source changed")
    return dict(
        version=1,
        protocol_sha256=ph,
        selection_sha256=selection_sha,
        checker_sha256=checker_sha,
        states=len(states),
        rows=len(expected_rows),
        learning=len(learning_rows),
        max_abs=error,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        doc = replay(args.root, args.data)
        sha = publish_review(args.root, doc)
        print(
            f"inner PASS cells={len(TASKS)} states={doc['states']} forecasts={doc['states'] * 65} "
            f"max_abs={doc['max_abs']:.9g} candidate_rows={doc['rows']} learning_rows={doc['learning']} "
            f"review_sha256={sha}"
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
        print(f"inner FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
