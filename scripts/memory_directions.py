"""Descriptive projection of frozen hindcast skill differences onto physical directions.

Each target-start-month/lead cell uses centered, unit-total-norm observations
and forecasts. Directions are residualized against the initial S0/H span.
Individual projections can overlap. Only their joint projection is additive
with the state and final residual. SODA supplies separately estimated observed
loadings as a cross-period reference (SODA was also used for model training).
Deleting consecutive blocks of three GODAS target years measures sensitivity.
"""

import argparse
from pathlib import Path

import numpy as np

from ocean_memory import select
from ocean_memory.evaluate import CUBE
from ocean_memory.signals import write_csv


DIRECTIONS = ("west_minus_east", "t300_central_minus_H", "S0_trend", "H_trend", "H_by_S0")
FEATURES = ("S0", "H") + DIRECTIONS
TOL = 1e-12
IDENTITY_TOL = 1e-10


def groups():
    target = np.arange(1, 13)[:, None]
    lead = np.arange(2, 24)[None, :]
    # o = t - L + 1; month 1..12 is the last input month.
    origin = (target - lead) % 12 + 1
    for low, high in ((8, 19), (13, 23)):
        band = np.broadcast_to((lead >= low) & (lead <= high), (12, 22))
        yield f"{low}-{high}", "ALL", band.ravel()
        yield f"{low}-{high}", "JAS", (band & (origin >= 7) & (origin <= 9)).ravel()


def centered(x):
    offset = x - x[:, :1]
    return offset - offset.mean(axis=1, keepdims=True)


def unit(x):
    """Normalize row vectors without underflow on small nonzero scales."""
    scale = np.max(np.abs(x), axis=1, keepdims=True)
    z = x / np.where(scale > 0, scale, 1.0)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(norm > 0, norm, 1.0), (scale * norm)[:, 0]


def basis(columns):
    """Column space for an array [cell, year, column] of unit or zero columns."""
    u, singular, _ = np.linalg.svd(columns, full_matrices=False)
    active = singular > TOL
    return u * active[:, None, :], active.sum(axis=1)


def dot(x, y):
    return np.sum(x * y, axis=1)


def coordinates(x, q):
    return np.einsum("cy,cyk->ck", x, q)


def residual(x, q):
    return x - np.einsum("ck,cyk->cy", coordinates(x, q), q)


def check_equal(a, b):
    if not np.allclose(a, b, atol=IDENTITY_TOL, rtol=0.0, equal_nan=True):
        raise ArithmeticError("Physical projection identity failed")


def geometry(features):
    """Estimate state and remaining direction geometry on these years only."""
    columns = {k: unit(centered(features[k]))[0] for k in FEATURES}
    state, _ = basis(np.stack([columns[k] for k in FEATURES[:2]], axis=-1))
    # Small singular values amplify roundoff along the constant vector.
    state, state_rank = basis(state - state.mean(axis=1, keepdims=True))
    directions, available = {}, {}
    for name in DIRECTIONS:
        x = residual(residual(columns[name], state), state)
        x = centered(x)
        u, length = unit(x)
        active = length > TOL
        directions[name] = u * active[:, None]
        available[name] = active
    joint, _ = basis(np.stack(list(directions.values()), axis=-1))
    # Near-collinear residual columns may likewise amplify state leakage in
    # the first SVD. Restore the orthogonal complement before the final basis.
    joint = np.stack(
        [residual(residual(centered(x), state), state) for x in joint.transpose(2, 0, 1)], axis=-1
    )
    joint, joint_rank = basis(joint)
    check_equal(np.einsum("cyk,cyl->ckl", state, joint), 0.0)
    return state, state_rank, directions, available, joint, joint_rank


def observed_loading(y, observed_valid, directions, available):
    return {
        name: np.where(observed_valid & available[name], dot(y, u), np.nan)
        for name, u in directions.items()
    }


def soda_reference(features, truth):
    _, _, directions, available, _, _ = geometry(features)
    y, norm = unit(centered(truth))
    return observed_loading(y, norm > 0, directions, available), available


def decompose(features, truth, forecasts, pairs, soda_loadings, soda_available):
    """Return descriptive metrics by cell, with undefined cells retained as NaN."""
    state, state_rank, directions, available, joint, joint_rank = geometry(features)
    y, yn = unit(centered(truth))
    normalized = {k: unit(centered(v)) for k, v in forecasts.items()}
    observed = observed_loading(y, yn > 0, directions, available)
    yp, yr = coordinates(y, state), residual(y, state)
    yj = coordinates(yr, joint)
    results = {}
    for a, b in pairs:
        fa, na = normalized[a]
        fb, nb = normalized[b]
        valid = (yn > 0) & (na > 0) & (nb > 0)
        pred_valid = (na > 0) & (nb > 0)
        d = fa - fb
        dp, dr = coordinates(d, state), residual(d, state)
        diff = np.where(valid, dot(y, d), np.nan)
        state_part = np.where(valid, dot(yp, dp), np.nan)
        remaining = np.where(valid, dot(yr, dr), np.nan)
        check_equal(diff, np.where(valid, dot(y, fa) - dot(y, fb), np.nan))
        check_equal(diff, state_part + remaining)
        dj = coordinates(dr, joint)
        joint_part = np.where(valid, dot(yj, dj), np.nan)
        final = np.where(valid, dot(residual(yr, joint), residual(dr, joint)), np.nan)
        check_equal(remaining, joint_part + final)
        values = {
            ("state", "r_diff"): diff,
            ("state", "r_state"): state_part,
            ("state", "r_residual"): remaining,
            ("state", "rank"): state_rank,
            ("joint", "r_contribution"): joint_part,
            ("joint", "r_remaining"): final,
            ("joint", "rank"): joint_rank,
        }
        for name, u in directions.items():
            pred = np.where(pred_valid & available[name], dot(d, u), np.nan)
            contribution = observed[name] * pred
            after = np.where(
                valid & available[name],
                dot(yr - dot(yr, u)[:, None] * u, dr - dot(dr, u)[:, None] * u),
                np.nan,
            )
            before = np.where(valid & available[name], remaining, np.nan)
            check_equal(before, contribution + after)
            metrics = {
                "godas_obs_loading": observed[name],
                "godas_forecast_loading_diff": pred,
                "godas_contribution": contribution,
                "godas_residual_before_direction": before,
                "godas_residual_after_direction": after,
                "soda_obs_loading": soda_loadings[name],
                "soda_reference_contribution": soda_loadings[name] * pred,
                "godas_direction_active": available[name],
                "soda_direction_active": soda_available[name],
            }
            values.update({(name, key): value for key, value in metrics.items()})
        results[a, b] = values
    return results


def cell_matrix(array, years):
    arr = np.asarray(array, dtype=np.float64)
    select.require(
        arr.shape == (years, 12, 22) and np.isfinite(arr).all(), "Expected complete year/target/lead cube"
    )
    return arr.reshape(years, -1).T


def deletions(years):
    """Non-circular blocks, indexed by target year across all seasons and leads."""
    for start in range(years - 2):
        use = np.ones(years, dtype=bool)
        use[start : start + 3] = False
        yield use


def calculate(features, truth, forecasts, soda_features, soda_truth, primary=None, members=5):
    """Aggregate equal-weight cell means and ranges of delete-three means."""
    years, soda_years = len(truth), len(soda_truth)
    select.require(years >= 4 and soda_years >= 2, "Insufficient target years")
    select.require(members in (5, 40), "Unsupported ensemble size")
    pairs = [("B", "Ham"), ("C", "B")]
    if primary is not None:
        select.require(members == 5 and primary in select.D_MODELS, "Invalid locked primary")
        pairs.append((primary, "B"))
    godas = {k: cell_matrix(features[k], years) for k in FEATURES}
    forecasts = {k: cell_matrix(forecasts[k], years) for k in {k for p in pairs for k in p}}
    truth = cell_matrix(truth, years)
    soda = {k: cell_matrix(soda_features[k], soda_years) for k in FEATURES}
    reference, available = soda_reference(soda, cell_matrix(soda_truth, soda_years))

    def metrics(use):
        return decompose(
            {k: v[:, use] for k, v in godas.items()},
            truth[:, use],
            {k: v[:, use] for k, v in forecasts.items()},
            pairs,
            reference,
            available,
        )

    def aggregate(data):
        output = {}
        for pair, values in data.items():
            for band, quarter, mask in groups():
                for (direction, metric), x in values.items():
                    valid = x[mask & np.isfinite(x)]
                    output[pair, band, quarter, direction, metric] = (
                        float(valid.mean()) if valid.size else np.nan,
                        int(valid.size),
                        int(mask.sum()),
                    )
        return output

    point = aggregate(metrics(np.ones(years, dtype=bool)))
    deleted = [aggregate(metrics(use)) for use in deletions(years)]
    rows = []
    for key, (value, valid_cells, cells) in point.items():
        (a, b), band, quarter, direction, metric = key
        samples = np.asarray([draw[key][0] for draw in deleted])
        valid_draws = samples[np.isfinite(samples)]
        rows.append(
            dict(
                contrast=f"{a}-{b}",
                band=band,
                quarter=quarter,
                ensemble_members=members,
                godas_years=years,
                soda_years=soda_years,
                direction=direction,
                metric=metric,
                value=value,
                cells=cells,
                valid_cells=valid_cells,
                delete3_min=float(valid_draws.min()) if len(valid_draws) else np.nan,
                delete3_max=float(valid_draws.max()) if len(valid_draws) else np.nan,
                delete3_draws=len(deleted),
                delete3_valid_draws=len(valid_draws),
                delete3_draws_with_missing_cells=sum(draw[key][1] < cells for draw in deleted),
            )
        )
    return rows


def extract(archive, first, stop):
    """Compute physical directions from the exact three-frame archive issue windows."""
    import torch
    from ocean import data
    from ocean_memory.models import PhysicalState

    issues = data.make_issues(archive, first, stop, months=3)
    shape = (stop - first, 12, 22)
    origins = data.cube(issues, np.broadcast_to(issues.origin[:, None], issues.y.shape))
    expected = (
        24
        + 12 * np.arange(first, stop)[:, None, None]
        + np.arange(12)[None, :, None]
        - (np.arange(2, 24)[None, None, :] - 1)
    )
    select.require(np.array_equal(origins, expected), "Issue/target calendar mismatch")
    truth = data.cube(issues, issues.y).astype(np.float64)
    raw = np.broadcast_to(archive.labels[0, first:stop, :, None], shape)
    select.require(np.array_equal(truth, raw) and np.isfinite(truth).all(), "Invalid source truth cube")
    state = PhysicalState().eval()
    # Required physical regions cannot use the all-dry fallback of PhysicalState.
    for area, channel in (
        (state.base_sst_area, 0),
        (state.base_heat_area, 1),
        (state.spatial_heat_area[:1], 1),
    ):
        select.require(
            bool((torch.as_tensor(archive.wet[:, channel, None]) * area).sum((-1, -2)).gt(0).all()),
            "A required physical region has no wet cells",
        )
    features = {k: np.empty(len(issues.origin), dtype=np.float64) for k in FEATURES if k != "H_by_S0"}
    with torch.no_grad():
        for start in range(0, len(issues.origin), 64):
            idx = np.arange(start, min(start + 64, len(issues.origin)))
            x, month, wet, _, _ = data.batch(archive, issues, idx)
            select.require(
                np.array_equal(month, issues.origin[idx] % 12) and np.isfinite(x).all(),
                "Issue input window mismatch or nonfinite input",
            )
            values = state(torch.from_numpy(x), torch.from_numpy(wet), include_spatial=True)
            for k in features:
                features[k][idx] = values[k].numpy()
    features["H_by_S0"] = features["H"] * np.tanh(features["S0"])
    cubes = {k: data.cube(issues, np.broadcast_to(v[:, None], issues.y.shape)) for k, v in features.items()}
    select.require(
        all(v.shape == shape and np.isfinite(v).all() for v in cubes.values()),
        "Incomplete physical direction cubes",
    )
    return cubes, truth, issues


def read_predictions(root, previous, members):
    """Verify frozen forecast receipts and equality with the historical baselines."""
    from ocean import analogs, train
    from scripts.score_memory_members import SEEDS as MEMBER_SEEDS

    context = select.previous_context(previous, select.REPO)
    audit = select.strict_json(previous / "metadata" / "audit.json")
    old_truth, old_ham, old_models, names, old_sha, _, _ = analogs._load_predictions(previous)
    select.require(
        old_sha
        == select.signed_file(
            previous / "eval" / "predictions.npz", audit["artifact_digests"], "predictions_sha256"
        )
        and list(names) == audit["models"],
        "Previous predictions differ from audit",
    )
    s, h, *_ = analogs._validate_and_load_physical(
        previous, names, old_truth, old_models, analogs.DEFAULT_BASE_TOL
    )
    run = root / "members" if members else root
    summary = select.strict_json(run / "eval" / "summary.json")
    prediction_path = run / "eval" / "predictions.npz"
    select.signed_file(prediction_path, summary, "predictions_sha256")
    freeze_path = run / "freeze.json"
    select.signed_file(freeze_path, summary, "freeze_sha256")
    frozen = select.strict_json(freeze_path)
    select.require(summary["previous_predictions_sha256"] == old_sha, "Previous prediction receipt differs")
    primary = None
    if members:
        count = len(MEMBER_SEEDS)
        select.require(
            summary["seeds"] == frozen["seeds"] == list(MEMBER_SEEDS)
            and summary["models"] == frozen["models"] == ["B", "C"]
            and summary["previous_audit_sha256"] == context["audit_sha256"]
            and summary["weights"] == frozen["weights"],
            "Member forecast identity differs",
        )
        old_freeze = select.signed_file(
            previous / "freeze.json", audit["artifact_digests"], "freeze_sha256"
        )
        select.require(
            frozen["previous"]
            == {"freeze_sha256": old_freeze, "selection_sha256": context["selection_sha256"]},
            "Member historical freeze differs",
        )
        weights = frozen["weights"]
        select.require(
            set(weights) == {"B", "C"}
            and all(
                set(w) == set(map(str, MEMBER_SEEDS)) and all(train._is_sha256_hex(x) for x in w.values())
                for w in weights.values()
            ),
            "Invalid member weight digests",
        )
        select.require(
            frozen["data_digest"]["develop"] == context["data"], "Member archive fingerprints differ"
        )
        shapes = {k: (count,) + CUBE for k in ("B", "C")}
    else:
        count = len(select.SEEDS)
        selection_path = root / "selection.json"
        select.signed_file(selection_path, frozen, "selection_sha256")
        selection = select.strict_json(selection_path)
        primary = frozen["primary"]
        select.require(
            primary in select.D_MODELS
            and primary == selection["primary"] == summary["primary"]
            and summary["seeds"] == frozen["seeds"] == selection["seeds"] == list(select.SEEDS)
            and frozen["runs"] == selection["runs"]
            and frozen["previous_audit_sha256"] == context["audit_sha256"]
            and frozen["previous_selection_sha256"] == context["selection_sha256"]
            and selection["data_digest"] == context["data"]
            and summary["predictions_path"] == "eval/predictions.npz",
            "Locked evaluation identity differs",
        )
        select.signed_file(
            select.REPO / "ocean_memory" / "models.py", frozen["code_sha256"], "ocean_memory/models.py"
        )
        shapes = {k: (count,) + CUBE for k in ("B", "C", "Hu", *select.EVAL_LABELS)}
    shapes.update({"Ham": CUBE, "truth": CUBE})
    select.require(
        summary["shapes"] == {k: list(v) for k, v in shapes.items()}, "Prediction shape receipt differs"
    )
    arrays = select.load_arrays(prediction_path, shapes)
    for key in ("truth", "Ham"):
        reference = old_truth if key == "truth" else old_ham
        select.require(np.array_equal(arrays[key], reference), f"Historical forecast mismatch: {key}")
    for key in ("B", "C") if members else ("B", "C", "Hu"):
        select.require(
            np.array_equal(arrays[key][: len(select.SEEDS)], old_models[key]),
            f"Historical ensemble mismatch: {key}",
        )
    forecasts = {k: arrays[k].mean(axis=0, dtype=np.float64) for k in ("B", "C")}
    forecasts["Ham"] = arrays["Ham"]
    if primary is not None:
        forecasts[primary] = arrays[primary].mean(axis=0, dtype=np.float64)
    return forecasts, old_truth, primary, count, s, h, context["data"]["archives"]["SODA"], summary


def run(root, previous, data_dir, out, members=False):
    from ocean import data, train
    from ocean_memory import evaluate
    from scripts.memory_retention import verify_soda_files

    evaluate.ensure_absent(out)
    select.require(
        root.resolve() != previous.resolve()
        and previous.resolve() not in (out.resolve(), *out.resolve().parents),
        "Output cannot be inside previous run",
    )
    train.configure_cpu(1)
    forecasts, old_truth, primary, count, s, h, soda_digest, summary = read_predictions(
        root, previous, members
    )
    select.require(
        evaluate.verify_godas_sources(data_dir) == summary["godas_source_hashes"],
        "GODAS source fingerprint differs",
    )
    godas = data.load_archive(data_dir, "GODAS")
    select.require(
        train.archive_digest(godas)["sha256"] == summary["godas_data_sha256"],
        "GODAS archive fingerprint differs",
    )
    features, truth, issues = extract(godas, 2, 36)
    select.require(
        np.array_equal(truth, evaluate.check_truth(godas, issues, old_truth)), "GODAS truth differs"
    )
    for name, stored in (("S0", s), ("H", h)):
        select.require(
            float(np.max(np.abs(features[name] - stored))) <= 1e-4,
            f"Archived physical proxy differs: {name}",
        )
    del godas
    verify_soda_files(data_dir, data)
    soda = data.load_archive(data_dir, "SODA")
    select.require(train.archive_digest(soda) == soda_digest, "SODA archive fingerprint differs")
    soda_features, soda_truth, soda_issues = extract(soda, 2, 100)
    select.require(len(soda_issues.origin) == 1197, "Unexpected SODA issue count")
    rows = calculate(features, truth, forecasts, soda_features, soda_truth, primary, count)
    out.mkdir(exist_ok=False)
    write_csv(out / "directions.csv", rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--members", action="store_true")
    args = parser.parse_args(argv)
    run(args.root, args.previous, args.data, args.out, args.members)


if __name__ == "__main__":
    main()
