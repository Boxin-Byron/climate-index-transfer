"""Read-only replay of the frozen cell experiment's physical sensitivity probes."""

import argparse
import hashlib
import io
import itertools
import math
from pathlib import Path
import sys

from validation import replay_cell as cells
from validation import replay_memory as audit


DELTA = 0.2
PREDICTION_TOL = 1e-4
STAT_TOL = 1e-7
NAMES = ("observed",) + cells.MODELS + ("Hu", "Ham")
PATTERNS = ("heat", "tilt")
PROXIES = ("S", "H", "Z")
FIELDS = tuple(f"{pattern}_{sign}" for pattern in PATTERNS for sign in ("plus", "minus"))
SLOPES = ("b_sst", "b_heat", "b_tilt")
RESPONSES = tuple(f"{pattern}_{metric}" for pattern in PATTERNS for metric in ("gain", "unanimous"))
CONDITIONAL = tuple(
    f"{metric}_{state}" for metric in ("bias", "heat", "tilt") for state in ("warm", "cold")
)
MEASURES = SLOPES + RESPONSES + CONDITIONAL
BANDS = ((2, 6), (7, 12), (8, 19), (13, 18), (19, 23), (13, 23), (2, 23))
OUTPUTS = ("probes/sensitivity.npz", "physics/cells.csv", "physics/means.csv")
PROBE_CODE = {"ocean/perturb.py", "ocean_cell/physics.py", "ocean_cell/report.py"}
need, same, signed, regular = audit.need, audit.same, audit.signed, audit.regular


def array_specs():
    cube, member_cube = cells.FINAL_SHAPE, (len(cells.SEEDS),) + cells.FINAL_SHAPE
    predictions = {name: (member_cube, "float32") for name in cells.MODELS + ("Hu",)}
    predictions.update(truth=(cube, "float32"), Ham=(cube, "float32"))
    raw = {name: (cube, "float64") for name in PROXIES}
    raw.update({f"{m}_{f}": (member_cube, "float32") for m in cells.MODELS for f in FIELDS})
    return predictions, raw


def signed_arrays(path, digest, specs):
    """Load exactly the authenticated numeric bytes, including their original dtype."""
    import numpy as np

    regular(path)
    payload = path.read_bytes()
    need(
        cells.digest_ok(digest) and hashlib.sha256(payload).hexdigest() == digest,
        "array signature mismatch",
    )
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        need(len(archive.files) == len(specs) and set(archive.files) == set(specs), "array fields differ")
        result = {}
        for name, (shape, dtype) in specs.items():
            arr = archive[name]
            need(
                arr.shape == shape and str(arr.dtype) == dtype and np.isfinite(arr).all(),
                "invalid array " + name,
            )
            result[name] = arr
    return result


def load_inputs(root, repo):
    """Verify the signed run linkage without repeating the prior development or final audit."""
    for name in ("eval", "probes", "physics"):
        sub = root / name
        need(sub.is_dir() and not sub.is_symlink(), "invalid " + name + " directory")
    protocol, protocol_sha = cells.read_seal(root, "protocol")
    selection, selection_sha = cells.read_seal(root, "selection")
    frozen, freeze_sha = cells.read_seal(root, "freeze")
    receipt, receipt_sha = cells.read_seal(root / "probes", "receipt")
    for field, expected in dict(
        models=list(cells.MODELS),
        leads=list(cells.LEADS),
        seasons=list(cells.SEASONS),
        seeds=list(cells.SEEDS),
        params=cells.PARAMS,
        months=3,
        threads=1,
    ).items():
        same(protocol[field], expected, "protocol definition differs")
    same(selection["protocol_sha256"], protocol_sha, "selection protocol differs")
    for field, expected in dict(
        protocol_sha256=protocol_sha,
        selection_sha256=selection_sha,
        primary=selection["primary"],
        chosen=selection["chosen"],
        models=list(cells.MODELS),
        leads=list(cells.LEADS),
        seasons=list(cells.SEASONS),
        seeds=list(cells.SEEDS),
        counts={"refit_models": len(cells.TASKS)},
        threads=1,
    ).items():
        same(frozen[field], expected, "freeze definition differs")
    cells.checked_code(protocol["code_sha256"], cells.CORE, repo)
    cells.checked_code(frozen["code_sha256"], cells.CORE | cells.EVAL_SOURCE, repo)
    same({k: frozen["code_sha256"][k] for k in cells.CORE}, protocol["code_sha256"], "frozen core differs")
    same(
        frozen["code_sha256"]["ocean_cell/select.py"],
        selection["selector_sha256"],
        "frozen selector differs",
    )
    index = frozen["refit"]
    same(sorted(index), sorted(map(cells.identity, cells.TASKS)), "incomplete frozen network index")
    for entry in index.values():
        need(
            set(entry) == {"done_sha256", "model_sha256"}
            and all(cells.digest_ok(x) for x in entry.values()),
            "invalid frozen network entry",
        )
    need(
        len({entry["model_sha256"] for entry in index.values()}) == len(cells.TASKS),
        "duplicate model signature",
    )

    required = dict(
        freeze_sha256=freeze_sha,
        delta=DELTA,
        n_networks=len(cells.TASKS),
        n_responses=len(FIELDS) * len(cells.TASKS) * cells.FINAL_SHAPE[0],
    )
    same(
        sorted(receipt),
        sorted(set(required) | {"summary_sha256", "max_error", "code", "outputs"}),
        "unexpected probe receipt fields",
    )
    for field, expected in required.items():
        same(receipt[field], expected, "probe receipt differs")
    recorded = receipt["max_error"]
    need(
        type(recorded) in (float, int) and math.isfinite(recorded) and 0 <= recorded <= PREDICTION_TOL,
        "probe receipt has invalid base replay error",
    )
    cells.checked_code(receipt["code"], PROBE_CODE, repo)
    same(sorted(receipt["outputs"]), sorted(OUTPUTS), "unexpected probe output list")
    for name in OUTPUTS:
        signed(root / name, receipt["outputs"][name])

    summary_path = root / "eval" / "summary.json"
    signed(summary_path, receipt["summary_sha256"])
    summary = audit.json_file(summary_path)
    prediction_specs, raw_specs = array_specs()
    expected = dict(
        version=1,
        primary=frozen["primary"],
        freeze_sha256=freeze_sha,
        protocol_sha256=protocol_sha,
        selection_sha256=selection_sha,
        baseline_audit_sha256=frozen["baseline"]["audit_sha256"],
        baseline_predictions_sha256=frozen["baseline"]["artifact_digests"]["predictions_sha256"],
        code_sha256=frozen["code_sha256"],
        shapes={k: list(v[0]) for k, v in prediction_specs.items()},
        counts=dict(
            refit_models=len(cells.TASKS),
            unique_windows=429,
            years=34,
            forecast_points=len(cells.TASKS) * 34,
        ),
        threads=1,
        batch_size=32,
    )
    for field, value in expected.items():
        same(summary[field], value, "formal prediction receipt differs")
    predictions = signed_arrays(
        root / "eval" / "predictions.npz", summary["predictions_sha256"], prediction_specs
    )
    raw = signed_arrays(root / OUTPUTS[0], receipt["outputs"][OUTPUTS[0]], raw_specs)
    seals = {
        "protocol": protocol_sha,
        "selection": selection_sha,
        "freeze": freeze_sha,
        "probes/receipt": receipt_sha,
    }
    return frozen, summary, receipt, predictions, raw, seals


def spatial_geometry(lat, lon, wet):
    """Independent grid-center masks and the analytical two-level tilt shape."""
    import numpy as np

    phi, lam = np.asarray(lat, dtype=np.float64), np.mod(np.asarray(lon, dtype=np.float64), 360.0)
    wet = np.asarray(wet)
    need(
        phi.ndim == lam.ndim == 1 and np.isfinite(phi).all() and np.isfinite(lam).all(),
        "invalid coordinates",
    )
    need(wet.shape == (2, len(phi), len(lam)) and wet.dtype == np.bool_, "invalid channel masks")
    area = np.cos(np.radians(phi))[:, None]
    need(np.all(area > 0), "invalid area weights")
    equator = np.abs(phi)[:, None] <= 5
    surface = wet[0] & equator & (lam[None, :] >= 190) & (lam[None, :] <= 240)
    thermal = wet[1] & equator & (lam[None, :] >= 120) & (lam[None, :] <= 280)
    west = thermal & (lam[None, :] < 200)
    east = thermal & ~west
    sw = surface * area
    hw = thermal * area
    w, e = float((west * area).sum()), float((east * area).sum())
    need(sw.sum() > 0 and w > 0 and e > 0, "empty or degenerate physical region")
    # With west/east area W/E, the two values sqrt(E/W), -sqrt(W/E)
    # give exactly zero area mean and one area RMS without using the original algorithm.
    tilt = west * math.sqrt(e / w) - east * math.sqrt(w / e)
    hw /= hw.sum()
    need(
        abs(np.sum(hw * tilt)) < 1e-12 and abs(np.sum(hw * tilt**2) - 1) < 1e-12,
        "tilt physical normalization differs",
    )
    return sw / sw.sum(), hw, {"heat": thermal.astype(np.float64), "tilt": tilt}


def annual_proxies(x, geometry):
    import numpy as np

    s_weight, h_weight, patterns = geometry
    last = x[:, -1].astype(np.float64)
    return dict(
        S=np.einsum("yij,ij->y", last[:, 0], s_weight),
        H=np.einsum("yij,ij->y", last[:, 1], h_weight),
        Z=np.einsum("yij,ij->y", last[:, 1], h_weight * patterns["tilt"]),
    )


def perturbed_inputs(x, patterns):
    import numpy as np

    result = {}
    for pattern, sign in itertools.product(PATTERNS, (1, -1)):
        modified = x.copy()
        domain = patterns[pattern] != 0
        shift = (sign * DELTA * patterns[pattern][domain]).astype(x.dtype)
        modified[:, :, 1][..., domain] += shift
        result[f"{pattern}_{'plus' if sign > 0 else 'minus'}"] = modified
    return result


def maximum_error(actual, expected, tolerance, label):
    import numpy as np

    need(
        actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(),
        "invalid replay array " + label,
    )
    error = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    need(error <= tolerance, "pointwise replay mismatch " + label)
    return error


def replay_probes(root, archive, frozen, raw):
    """Check every proxy point and four perturbations of every frozen network."""
    geometry = spatial_geometry(archive.lat, archive.lon, archive.wet[0])
    max_proxy, max_prediction, networks = 0.0, 0.0, 0
    for lead, season in itertools.product(cells.LEADS, cells.SEASONS):
        x, wet = cells.cell_input(archive, 2, 36, season, lead)
        grid = (slice(None), season - 1, lead - 2)
        for label, vec in annual_proxies(x, geometry).items():
            max_proxy = max(max_proxy, maximum_error(vec, raw[label][grid], STAT_TOL, label))
        variants = perturbed_inputs(x, geometry[2])
        for model, seed in itertools.product(cells.MODELS, cells.SEEDS):
            key = cells.identity((model, lead, season, seed))
            path = root / "refit" / key / "model.pt"
            network = cells.load_network(path, frozen["refit"][key]["model_sha256"], model)
            index = (seed - cells.SEEDS[0],) + grid
            for field, modified in variants.items():
                predicted = cells.predict_network(network, modified, wet)
                max_prediction = max(
                    max_prediction,
                    maximum_error(
                        predicted, raw[f"{model}_{field}"][index], PREDICTION_TOL, key + "/" + field
                    ),
                )
            networks += 1
    same(networks, len(cells.TASKS), "replayed network count differs")
    return networks, max_proxy, max_prediction


def regression(s, h, z, target):
    """Four-parameter least-squares slope from an explicit SVD; rank loss is undefined."""
    import numpy as np

    design = np.stack([np.ones(len(s)), s, h, z], axis=1)
    left, singular, right = np.linalg.svd(design, full_matrices=False)
    cutoff = np.finfo(design.dtype).eps * max(design.shape) * singular[0]
    if np.count_nonzero(singular > cutoff) != 4:
        return dict.fromkeys(SLOPES)
    coefficients = right.T @ ((left.T @ target) / singular)
    need(np.isfinite(coefficients).all(), "invalid regression coefficient")
    return dict(zip(SLOPES, map(float, coefficients[1:])))


def cell_statistics(s, h, z, truth, target, name, shifts=None):
    """Use annual ensemble forecasts, paired warm/cold years and seed-mean signs."""
    import numpy as np

    s, h, z, truth, target = (np.asarray(x, dtype=np.float64) for x in (s, h, z, truth, target))
    need(
        all(x.shape == (34,) and np.isfinite(x).all() for x in (s, h, z, truth, target)),
        "invalid annual cell",
    )
    states = {"warm": np.flatnonzero(s >= 0.5), "cold": np.flatnonzero(s <= -0.5)}
    row = {"n_warm": len(states["warm"]), "n_cold": len(states["cold"])}
    row["paired"] = int(min(row.values()) >= 3)
    row.update(dict.fromkeys(MEASURES))
    row.update(regression(s, h, z, target))
    conditional = {} if name == "observed" else {"bias": target - truth}
    if name in cells.MODELS:
        need(shifts is not None and set(shifts) == set(FIELDS), "missing perturbations for candidate")
        for pattern in PATTERNS:
            positive, negative = (
                np.asarray(shifts[f"{pattern}_{sign}"], dtype=np.float64) for sign in ("plus", "minus")
            )
            need(
                positive.shape == negative.shape == (5, 34)
                and np.isfinite(positive).all()
                and np.isfinite(negative).all(),
                "invalid perturbation cell",
            )
            derivative = (positive - negative) / (2 * DELTA)
            yearly = derivative.mean(axis=0)
            conditional[pattern] = yearly
            row[pattern + "_gain"] = float(yearly.mean())
            directions = np.sign(derivative.mean(axis=1))
            row[pattern + "_unanimous"] = int(abs(directions.sum()) == len(cells.SEEDS))
    else:
        need(shifts is None, "unexpected perturbations for reference or observation")
    if row["paired"]:
        for metric, annual in conditional.items():
            for state, years in states.items():
                row[f"{metric}_{state}"] = float(annual[years].mean())
    return row


def group_statistics(rows):
    """Give equal weight to cells, requiring every eligible cell to define a mean."""
    groups = [("lead", str(l), l, l) for l in cells.LEADS]
    groups += [("band", f"{lo}-{hi}", lo, hi) for lo, hi in BANDS]
    result = {}
    for name in NAMES:
        for scope, label, lo, hi in groups:
            batch = [
                rows[(name, str(lead), str(season))]
                for lead in range(lo, hi + 1)
                for season in cells.SEASONS
            ]
            paired = [row for row in batch if row["paired"]]
            group = dict(
                n_cells=len(batch),
                paired_cells=len(paired),
                paired_warm_years=sum(row["n_warm"] for row in paired),
                paired_cold_years=sum(row["n_cold"] for row in paired),
            )
            for field in MEASURES:
                eligible = paired if field in CONDITIONAL else batch
                defined = [row[field] for row in eligible if row[field] is not None]
                group[field + "_cells"] = len(defined)
                group[field] = (
                    math.fsum(defined) / len(defined) if defined and len(defined) == len(eligible) else None
                )
            result[(name, scope, label)] = group
    return result


def compute_tables(predictions, raw):
    """Statistics use signed arrays, preventing replay roundoff from changing a sample group."""
    import numpy as np

    truth = predictions["truth"].astype(np.float64)
    ensemble = {name: predictions[name].astype(np.float64).mean(axis=0) for name in cells.MODELS + ("Hu",)}
    ensemble.update(Ham=predictions["Ham"].astype(np.float64), observed=truth)
    rows = {}
    for name, lead, season in itertools.product(NAMES, cells.LEADS, cells.SEASONS):
        pos = (slice(None), season - 1, lead - 2)
        factors = [raw[k][pos] for k in PROXIES]
        shifts = (
            {field: raw[f"{name}_{field}"][(slice(None),) + pos] for field in FIELDS}
            if name in cells.MODELS
            else None
        )
        rows[(name, str(lead), str(season))] = cell_statistics(
            *factors, truth[pos], ensemble[name][pos], name, shifts
        )
    return rows, group_statistics(rows)


def verify_table(path, keys, expected):
    actual = audit.rows_by(path, keys)
    same(sorted(actual), sorted(expected), "table row identities differ")
    for identity, desired in expected.items():
        row = actual[identity]
        need(set(row) == set(keys) | set(desired), "table columns differ")
        for field, value in desired.items():
            text = row[field]
            if value is None:
                need(text == "", "undefined statistic must be empty: " + field)
            elif isinstance(value, int):
                need(text == str(value), "count or sign disagreement: " + field)
            else:
                audit.close(text, value, "statistic mismatch: " + field, tol=STAT_TOL)
    return len(actual)


def run(root, data, repo=cells.REPO):
    import numpy as np
    from ocean.data import load_archive

    root, data = Path(root), Path(data)
    a, b = root.resolve(), data.resolve()
    need(a != b and a not in b.parents and b not in a.parents, "run and data directories overlap")
    cells.configure_threads()
    frozen, summary, receipt, predictions, raw, seals = load_inputs(root, repo)
    same(
        summary["godas_source_hashes"],
        cells.verify_sources(data, repo, ("GODAS",)),
        "GODAS source receipt differs",
    )
    archive = load_archive(data, "GODAS")
    same(
        summary["godas_data_sha256"],
        cells.archive_fingerprint(archive, "GODAS")["sha256"],
        "GODAS decoded archive differs",
    )
    target = np.broadcast_to(archive.labels[0, 2:36, :, None], cells.FINAL_SHAPE)
    need(np.array_equal(predictions["truth"], target), "historical truth differs")
    networks, max_proxy, max_prediction = replay_probes(root, archive, frozen, raw)
    cell_rows, group_rows = compute_tables(predictions, raw)
    n_cells = verify_table(root / OUTPUTS[1], ("model", "lead", "season"), cell_rows)
    n_groups = verify_table(root / OUTPUTS[2], ("model", "scope", "group"), group_rows)
    for label, digest in seals.items():
        parent = (root / label).parent
        same(cells.read_seal(parent, (root / label).name)[1], digest, "input seal changed during replay")
    signed(root / "eval" / "summary.json", receipt["summary_sha256"])
    signed(root / "eval" / "predictions.npz", summary["predictions_sha256"])
    for label in OUTPUTS:
        signed(root / label, receipt["outputs"][label])
    cells.checked_code(frozen["code_sha256"], cells.CORE | cells.EVAL_SOURCE, repo)
    cells.checked_code(receipt["code"], PROBE_CODE, repo)
    return networks, max_proxy, max_prediction, n_cells, n_groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        networks, proxy_error, prediction_error, rows, groups = run(args.root, args.data)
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
        print(f"physics FAIL {type(exc).__name__}", file=sys.stderr)
        return 1
    print(
        f"physics PASS networks={networks} responses={networks * 4 * 34} "
        f"max_proxy_abs={proxy_error:.9g} max_response_abs={prediction_error:.9g} cells={rows} groups={groups}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
