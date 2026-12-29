"""Authenticate and independently recompute the fifth-round paired rank score tables."""

import argparse
from itertools import combinations
from pathlib import Path
import sys

from validation import check_geo_scores as geo
from validation import replay_rank_outer as outer

import numpy as np


need, same = geo.need, geo.same
inner, audit, old = outer.inner, outer.audit, outer.old
REPO = outer.REPO
WIDTHS, MODELS, SEEDS = outer.RANKS, geo.MODELS, geo.SEEDS
SEASONS, LEADS, BANDS = geo.SEASONS, geo.LEADS, geo.BANDS
SOURCE_FILES = ("ocean_rank/report.py", *geo.SOURCE_FILES)
DEPENDENCIES = ("validation/check_geo_scores.py",)
SHAPES = dict(
    truth=(23, 12, 22),
    fit_truth=(70, 12, 22),
    persistence=(23, 12, 22),
    **{name: (3, 3, 5, *shape, 12, 22) for name, shape in outer.SHAPES.items()},
)
ROWS = dict(
    cells=4488,
    axes=578,
    bands=119,
    comparisons=231,
    branch_shifts=1152,
    branch_effects=288,
    thermal=783,
    projection=72,
    directions=63,
    extremes=72,
)


def checked_review(root, context):
    review, sha = inner.seal(root, "outer_review")
    limits = dict(max_abs=old.TOL, max_projection_rel=old.PROJECTION_REL_TOL)
    same(
        {k: v for k, v in review.items() if k not in (*limits, "max_checks")},
        dict(
            version=1,
            forecasts=context.binding["forecasts"],
            checker=context.binding["checker_code"]["validation/replay_rank_outer.py"],
            checker_code=context.binding["checker_code"],
            cells=3960,
            states=11880,
        ),
        "outer review binding differs",
    )
    for name, limit in limits.items():
        need(type(review[name]) in (int, float) and 0 <= review[name] <= limit, f"invalid review {name}")
    checks = review["max_checks"]
    need(
        isinstance(checks, list)
        and len(checks) == 3
        and all(type(v) in (int, float) and 0 <= v <= t for v, t in zip(checks, outer.CHECK_TOLS)),
        "invalid outer review checks",
    )
    return review, sha


def collect(root, previous, data):
    roots = [p.resolve() for p in (root, previous, data)]
    need(all(p.is_dir() and not p.is_symlink() for p in (root, previous, data)), "invalid input directory")
    need(
        roots[0].parent == roots[1].parent
        and all(p != q and p not in q.parents and q not in p.parents for p, q in combinations(roots, 2)),
        "overlapping run or source paths",
    )
    context = outer.attest(root, previous, REPO)
    review, rh = checked_review(root, context)
    outer.raw.configure_threads()
    outer.check_calendar()
    source = old.checked_source(data, context.protocol, REPO)
    arrays = {name: np.full(shape, np.nan) for name, shape in SHAPES.items()}
    weights = set()
    for s, season in enumerate(SEASONS):
        for l, lead in enumerate(LEADS):
            truth, persistence = geo.source_series(source, lead, season)
            arrays["truth"][:, s, l] = truth
            arrays["fit_truth"][:, s, l] = source.fit_labels[:, s]
            for i, model in enumerate(MODELS):
                for j, seed in enumerate(SEEDS):
                    task = (model, lead, season, seed)
                    folder, _, rec = outer.receipt(root, context, task)
                    tag = rec["id"]
                    need(
                        len(set(rec["weights"])) == 3 and not weights.intersection(rec["weights"]),
                        "duplicate checkpoint digest",
                    )
                    weights.update(rec["weights"])
                    for w, rank in enumerate(WIDTHS[1:], 1):
                        sha = context.selection["development"][f"r{rank}/{tag}"]
                        path, dev, _ = outer.rank_inner.read_fit(
                            root, context.control["protocol"], rank, task, sha
                        )
                        filename = f"pre{rec['epoch']:02d}.pt"
                        same(dev["artifacts"][filename], rec["weights"][w], "forecast checkpoint differs")
                        audit.signed(path / filename, rec["weights"][w])
                    values = old.signed_arrays(folder / "predictions.npz", rec["predictions"], outer.ARRAYS)
                    need(np.array_equal(values["truth"], truth), "forecast truth differs from raw SODA")
                    need(
                        np.allclose(values["persistence"], persistence, rtol=1e-10, atol=1e-10),
                        "forecast persistence differs from raw SODA",
                    )
                    if i == j == 0:
                        arrays["persistence"][:, s, l] = values["persistence"]
                    need(
                        np.array_equal(arrays["persistence"][:, s, l], values["persistence"]),
                        "persistence differs by seed or model",
                    )
                    for name in outer.SHAPES:
                        arrays[name][:, i, j, ..., s, l] = values[name]
    need(len(weights) == review["states"], "incomplete checkpoint coverage")
    validate_arrays(arrays)
    need(
        np.all(arrays["checks"].max(axis=(0, 1, 2, 4, 5)) <= review["max_checks"]),
        "archived checks exceed signed outer review",
    )
    inputs = {k: context.control[k] for k in ("protocol", "selection", "inner_review")}
    inputs.update(forecasts=context.binding["forecasts"], outer_review=rh)
    return arrays, inputs


def validate_arrays(arrays):
    need(set(arrays) == set(SHAPES), "unexpected score arrays")
    for name, shape in SHAPES.items():
        a = arrays[name]
        need(
            a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all(),
            f"invalid score array {name}",
        )
    for name in ("truth", "fit_truth"):
        value = arrays[name]
        need(np.all(value == value[..., :1]), f"{name} differs across leads")
    need((arrays["projection_ss"] >= 0).all(), "negative projection squares")
    s = arrays["singular"]
    need(
        (s >= 0).all() and (np.diff(s, axis=3) <= 0).all() and (s[:, :, :, 0] > 0).all(),
        "invalid singular values",
    )
    for i, width in enumerate(WIDTHS):
        leading = np.maximum(1.0, s[i, :, :, :1])
        need((s[i, :, :, width:] <= 1e-12 * leading).all(), "singular values exceed registered rank")
    checks = arrays["checks"]
    need(
        (checks >= 0).all()
        and (checks <= np.asarray(outer.CHECK_TOLS)[None, None, None, :, None, None]).all(),
        "invalid reconstruction or null-space checks",
    )
    for normal, truncated in (("forecast", "truncated"), ("thermal", "thermal_cut")):
        need(
            np.max(np.abs(arrays[normal][0] - arrays[truncated][0])) <= outer.CHECK_TOLS[0],
            "rank-two truncation differs",
        )


def skill_tables(arrays, indices):
    truth = arrays["truth"]
    members = {}
    for i, model in enumerate(MODELS):
        for width, j, key in (
            ("2", 0, "forecast"),
            ("4", 1, "forecast"),
            ("8", 2, "forecast"),
            ("4cut", 1, "truncated"),
            ("8cut", 2, "truncated"),
        ):
            members[model + width] = arrays[key][j, i]
    forecasts = {m: x.mean(axis=0) for m, x in members.items()}
    forecasts.update(persistence=arrays["persistence"], zero=np.zeros_like(truth))
    leaves = {
        m: np.stack([np.delete(v, j, axis=0).mean(axis=0) for j in range(5)]) for m, v in members.items()
    }
    scores, boot, leave_rmse = {}, {}, {}
    cells, axes, bands, comparisons = [], [], [], []
    for model, x in forecasts.items():
        metrics = scores[model] = geo.points(x, truth)
        boot[model] = geo.bootstrap_bands(x, truth, indices, BANDS)
        leave_rmse[model] = geo.rmse(leaves[model] if model in leaves else x[None], truth, axis=1)
        for s, season in enumerate(SEASONS):
            for l, lead in enumerate(LEADS):
                cells.append(
                    dict(model=model, season=season, lead=lead, **geo.point_group(metrics, (s, l)))
                )
        for l, lead in enumerate(LEADS):
            axes.append(
                dict(model=model, axis="lead", value=lead, **geo.point_group(metrics, (slice(None), l)))
            )
        for s, season in enumerate(SEASONS):
            axes.append(
                dict(model=model, axis="season", value=season, **geo.point_group(metrics, (s, slice(None))))
            )
        for band in BANDS:
            bands.append(
                dict(
                    model=model,
                    band=geo.band_name(band),
                    **geo.point_group(metrics, (slice(None), geo.band_slice(band))),
                )
            )
    for model in MODELS:
        ranks = [model + name for name in ("2", "4", "8", "4cut", "8cut")]
        pairs = [(ranks[a], ranks[b]) for a, b in ((1, 0), (2, 0), (2, 1), (3, 1), (4, 2))]
        pairs.extend((a, b) for a in ranks[:3] for b in ("persistence", "zero"))
        for j, (name, ref) in enumerate(pairs):
            a, b = scores[name], scores[ref]
            change = geo.rmse(forecasts[name], forecasts[ref])
            leave = leave_rmse[name] - leave_rmse[ref]
            for band in BANDS:
                ar, br = boot[name][band], boot[ref][band]
                sl = geo.band_slice(band)
                rlo, rhi, missing = geo.interval(ar["r"] - br["r"])
                delta = ar["rmse"] - br["rmse"]
                elo, ehi, me = geo.interval(delta)
                need(me == 0, "undefined bootstrap RMSE difference")
                flo, fhi = (
                    geo.interval(delta, 0.025 / 6)[:2] if j < 2 and band == (13, 23) else (np.nan, np.nan)
                )
                omitted = leave[:, :, sl].mean(axis=(1, 2))
                comparisons.append(
                    dict(
                        model=name,
                        reference=ref,
                        band=geo.band_name(band),
                        delta_r=float(a["r"][:, sl].mean() - b["r"][:, sl].mean()),
                        delta_rmse=float(a["rmse"][:, sl].mean() - b["rmse"][:, sl].mean()),
                        delta_r_lo=rlo,
                        delta_r_hi=rhi,
                        delta_rmse_lo=elo,
                        delta_rmse_hi=ehi,
                        n_boot=len(indices),
                        n_undefined_r_draws=missing,
                        **geo.wins(a, b, band),
                        family_lo=flo,
                        family_hi=fhi,
                        leave_one_min=float(omitted.min()),
                        leave_one_max=float(omitted.max()),
                        change_rms=float(change[:, sl].mean()),
                    )
                )
    return dict(cells=cells, axes=axes, bands=bands, comparisons=comparisons), boot


def thermal_rows(arrays, width):
    rows = []
    for i, model in enumerate(MODELS):
        for j, pattern in enumerate(("heat", "tilt", "west")):
            normal, cut = (
                (arrays[name][i, :, 2 * j] - arrays[name][i, :, 2 * j + 1]) / 0.4
                for name in ("thermal", "thermal_cut")
            )
            response, low = normal.mean(axis=0), cut.mean(axis=0)
            member_mean = normal.mean(axis=1)
            consistent = (member_mean.min(axis=0) > 0) | (member_mean.max(axis=0) < 0)
            scopes = [("lead", str(lead), (lead, lead)) for lead in LEADS]
            scopes.extend(("band", geo.band_name(band), band) for band in BANDS)
            for scope, group, band in scopes:
                sl = geo.band_slice(band)
                annual, cut_annual = response[..., sl], low[..., sl]
                mean = annual.mean(axis=0)
                rows.append(
                    dict(
                        width=width,
                        model=model,
                        pattern=pattern,
                        scope=scope,
                        group=group,
                        n_cells=mean.size,
                        gain=float(mean.mean()),
                        rms_gain=float(np.sqrt(np.mean(annual**2, axis=0)).mean()),
                        cut_gain=float(cut_annual.mean()),
                        cut_rms_gain=float(np.sqrt(np.mean(cut_annual**2, axis=0)).mean()),
                        positive_cells=int((mean > 0).sum()),
                        unanimous_cells=int(consistent[:, sl].sum()),
                    )
                )
    return rows


def direction_rows(arrays, width):
    rows = []
    truth = arrays["truth"]
    for i, model in enumerate(MODELS):
        normal, cut = (arrays[name][i].mean(axis=0) for name in ("forecast", "truncated"))
        s = arrays["singular"][i]
        s2 = s**2
        tail = (s2[:, 2:].sum(axis=1) / s2.sum(axis=1)).mean(axis=0)
        q = normal - cut
        increment_ms = np.mean(q**2, axis=0)
        alignment = 2 * np.mean(q * (truth - cut), axis=0)
        e, ec = normal - truth, cut - truth
        delta_mse = np.mean(e**2 - ec**2, axis=0)
        delta_bias2 = e.mean(axis=0) ** 2 - ec.mean(axis=0) ** 2
        need(
            np.allclose(delta_mse, increment_ms - alignment, rtol=1e-10, atol=1e-12),
            "rank increment identity failed",
        )
        metrics = dict(
            tail_fraction=tail,
            change_rms=np.sqrt(increment_ms),
            increment_mean=q.mean(axis=0),
            increment_ms=increment_ms,
            alignment=alignment,
            delta_mse=delta_mse,
            delta_bias2=delta_bias2,
            delta_centered_mse=delta_mse - delta_bias2,
        )
        for band in BANDS:
            sl = geo.band_slice(band)
            rows.append(
                dict(
                    width=width,
                    model=model,
                    band=geo.band_name(band),
                    n_cells=12 * (band[1] - band[0] + 1),
                    **{f"s{j + 1}": float(s[:, j, :, sl].mean()) for j in range(8)},
                    **{name: float(value[:, sl].mean()) for name, value in metrics.items()},
                )
            )
    return rows


def calculate(arrays, draws=10000):
    validate_arrays(arrays)
    indices = geo.bootstrap_indices(draws)
    tables, boot = skill_tables(arrays, indices)
    tables.update(
        {
            name: []
            for name in (
                "branch_shifts",
                "branch_effects",
                "thermal",
                "projection",
                "directions",
                "extremes",
            )
        }
    )
    for j, width in enumerate(WIDTHS):
        a = {name: arrays[name][j] for name in outer.SHAPES}
        a.update(truth=arrays["truth"], fit_truth=arrays["fit_truth"], previous=a["forecast"])
        branch = geo.branch_tables(a, indices, {m: boot[m + str(width)] for m in MODELS})
        for name in ("branch_shifts", "branch_effects"):
            tables[name].extend(dict(width=width, **row) for row in branch[name])
        tables["projection"].extend(
            dict(width=width, **row) for row in geo.physical_tables(a)["projection"]
        )
        tables["extremes"].extend(
            dict(width=width, **row) for row in geo.extreme_tables(a) if row["model"] in MODELS
        )
        tables["thermal"].extend(thermal_rows(a, width))
        tables["directions"].extend(direction_rows(a, width))
    same({name: len(rows) for name, rows in tables.items()}, ROWS, "independent table coverage differs")
    return tables


def read_report(root):
    report, sha = inner.seal(root, "report")
    need(set(report) == {"version", "inputs", "sources", "rows", "files"}, "incorrect score report fields")
    same(report["version"], 1, "incorrect score report version")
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
    checker_path = Path(__file__).resolve()
    checker = audit.hash_file(checker_path)
    dependencies = {name: audit.hash_file(REPO / name) for name in DEPENDENCIES}
    report, sha, payloads = read_report(root)
    arrays, inputs = collect(root, previous, data)
    same(report["inputs"], inputs, "report inputs differ from independently authenticated artifacts")
    print("rank score artifacts authenticated; recomputing 10000 synchronized year resamples", flush=True)
    tables = calculate(arrays)
    for name, rows in tables.items():
        geo.check_table(payloads[name], rows, name)
    need(read_report(root) == (report, sha, payloads), "report changed during verification")
    context = outer.attest(root, previous, REPO)
    _, rh = checked_review(root, context)
    end = {k: context.control[k] for k in ("protocol", "selection", "inner_review")}
    end.update(forecasts=context.binding["forecasts"], outer_review=rh)
    same(end, inputs, "score inputs changed during verification")
    audit.signed(checker_path, checker)
    for name, digest in dependencies.items():
        audit.signed(REPO / name, digest)
    review = dict(version=1, report=sha, checker=checker, dependencies=dependencies, rows=ROWS, draws=10000)
    review_sha = old.write_seal(root, "score_review", review)
    print(
        f"rank score PASS report_sha256={sha} review_sha256={review_sha} draws=10000 rows={sum(ROWS.values())}",
        flush=True,
    )
    return review_sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run(args.root, args.previous, args.data)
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
        print(f"rank score FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
