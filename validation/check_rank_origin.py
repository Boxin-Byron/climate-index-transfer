"""Independently verify the exploratory input-end-month rank comparison."""

import argparse
import csv
from datetime import date
import io
from pathlib import Path
import sys

from validation import check_geo_scores as geo
from validation import check_rank_learning as learning
from validation import check_rank_scores as rank

import numpy as np


REPO = rank.REPO
need, same, audit, inner = geo.need, geo.same, rank.audit, rank.inner
WIDTHS, MODELS, LEADS = rank.WIDTHS, rank.MODELS, rank.LEADS
PERIODS = ("1875-1924", "1930-1944", "1950-1972")
BANDS = ((2, 23), (2, 13), (12, 23), (13, 23))
ROWS = 864
CALENDAR = "results/ocean_cell/data_audit/calendar.csv"
SOURCES = ("ocean_rank/origin.py", "ocean_rank/learning.py", *rank.SOURCE_FILES)
DEPENDENCIES = (
    "validation/check_rank_learning.py",
    "validation/check_rank_scores.py",
    "validation/check_geo_scores.py",
    "validation/replay_rank_inner.py",
    "validation/replay_geo_inner.py",
    "validation/replay_geo_outer.py",
    "validation/replay_rank_outer.py",
    "validation/replay_memory.py",
    "validation/replay_cell.py",
    CALENDAR,
)


def distance(a, b):
    return 12 * (a.year - b.year) + a.month - b.month


def calendar_months(payload):
    """Recover month from the independently audited SODA boundary dates, not a forecast formula."""
    maps = {split: np.zeros((12, 22), dtype=int) for split in ("SODA_fit", "SODA_validation")}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8"))):
        split = row["split"]
        if split not in maps:
            continue
        season, lead = int(row["season"]), int(row["lead"])
        need(1 <= season <= 12 and lead in LEADS, "invalid audited calendar cell")
        s, l = season - 1, lead - 2
        grid = maps[split]
        need(grid[s, l] == 0, "duplicate audited calendar cell")
        first, last = (1875, 1944) if split == "SODA_fit" else (1950, 1972)
        years = last - first + 1
        need(
            int(row["passed"]) == 1
            and int(row["years"]) == years
            and int(row["members"]) == 1
            and int(row["samples"]) == years
            and int(row["raw_boundary_checks"]) == 2,
            "invalid audited calendar receipt",
        )
        bounds = []
        for prefix, year in (("first", first), ("last", last)):
            start, end, target, target_end = (
                date.fromisoformat(row[prefix + "_" + k] + "-01")
                for k in ("input_start", "input_end", "target_start", "target_end")
            )
            need(
                target.year == year
                and target.month == season
                and distance(end, start) == 2
                and distance(target_end, target) == 2
                and distance(target, end) == lead - 1
                and int(row["end_input_to_target_start_months"]) == lead - 1
                and int(row["end_input_to_target_center_months"]) == lead,
                "audited input/target dates differ",
            )
            bounds.append(end)
        need(
            distance(bounds[1], bounds[0]) == 12 * (years - 1) and bounds[0].month == bounds[1].month,
            "audited input month changes across years",
        )
        grid[s, l] = bounds[0].month
    fit, val = maps.values()
    need(
        np.array_equal(fit, val) and np.all(np.sort(fit, axis=0) == np.arange(1, 13)[:, None]),
        "incomplete or inconsistent calendar month coverage",
    )
    return fit


def prior_reviews(root, previous):
    ph, sh, selection, _, ref = learning.rank.attest(root, previous, REPO)
    ih = learning.review(root, ph, sh, REPO)
    lh, _ = learning.learning(root, ih, REPO)
    ldoc, lrh = inner.seal(root, "learning_review")
    dependency = "validation/check_geo_scores.py"
    same(
        ldoc,
        dict(
            version=1,
            learning=lh,
            checker=audit.hash_file(REPO / "validation/check_rank_learning.py"),
            rows=learning.ROWS,
            max_initial_error=ldoc["max_initial_error"],
            dependencies={dependency: audit.hash_file(REPO / dependency)},
        ),
        "learning review differs",
    )
    need(
        type(ldoc["max_initial_error"]) in (float, int) and 0 <= ldoc["max_initial_error"] <= 1e-5,
        "invalid learning review maximum",
    )
    report, rh, _ = rank.read_report(root)
    score, srh = inner.seal(root, "score_review")
    same(
        score,
        dict(
            version=1,
            report=rh,
            checker=audit.hash_file(REPO / "validation/check_rank_scores.py"),
            dependencies={name: audit.hash_file(REPO / name) for name in rank.DEPENDENCIES},
            rows=rank.ROWS,
            draws=10000,
        ),
        "score review differs",
    )
    same(
        {k: report["inputs"][k] for k in ("protocol", "selection", "inner_review")},
        dict(protocol=ph, selection=sh, inner_review=ih),
        "score input binding differs",
    )
    tickets = dict(report=rh, score_review=srh, learning=lh, learning_review=lrh)
    return ph, selection, ref, report["inputs"], ldoc["max_initial_error"], tickets


def read_origin(root, tickets):
    doc, digest = inner.seal(root, "origin")
    same(
        doc,
        dict(
            version=1,
            **tickets,
            code={name: audit.hash_file(REPO / name) for name in SOURCES},
            rows=ROWS,
            csv=doc["csv"],
        ),
        "origin manifest differs",
    )
    return digest, inner.signed_payload(root / "origin.csv", doc["csv"])


def period_arrays(early, truth, chosen, outer):
    """Choose the signed epoch for each cell before pooling its five initializations."""
    need(early.shape == (3, 3, 2, 5, 65, 12, 22) and truth.shape == (65, 12), "invalid inner cube")
    need(np.isfinite(early).all() and np.isfinite(truth).all(), "nonfinite inner cube")
    observed = np.broadcast_to(truth[..., None], (65, 12, 22))
    fit = outer["fit_truth"]
    need(
        np.array_equal(observed, np.concatenate((fit[:50], fit[55:70]))),
        "inner truth differs from raw SODA",
    )
    selected = np.full((3, 3, 65, 12, 22), np.nan)
    for m, model in enumerate(MODELS):
        for band in learning.inner.BANDS:
            epoch = chosen[model][geo.band_name(band)]
            need(
                epoch["mode"] == "source" and epoch["pre_epoch"] in learning.inner.PRE,
                "invalid locked epoch",
            )
            pi = learning.inner.PRE.index(epoch["pre_epoch"])
            sl = geo.band_slice(band)
            selected[:, m, ..., sl] = early[m, :, pi, ..., sl].mean(axis=1)
    need(np.isfinite(selected).all(), "missing selected forecasts")
    return (
        (observed[:50], selected[:, :, :50]),
        (observed[50:], selected[:, :, 50:]),
        (outer["truth"], outer["forecast"].mean(axis=2)),
    )


def bootstrap_indices(years, draws):
    need(years in (15, 23, 50) and type(draws) is int and draws > 0, "invalid origin bootstrap dimensions")
    starts = np.random.default_rng(20261228).integers(0, years, size=(draws, (years + 2) // 3))
    return ((starts[..., None] + np.arange(3)) % years).reshape(draws, -1)[:, :years]


def bootstrap_difference(x, reference, truth, indices):
    """Resample actual years synchronously and recompute every cell's RMSE."""
    e, base = ((v - truth) ** 2 for v in (x, reference))
    result = np.empty((len(indices), 12, 22))
    for start in range(0, len(indices), 128):
        sl = slice(start, start + 128)
        take = indices[sl]
        result[sl] = np.sqrt(e[take].mean(axis=1)) - np.sqrt(base[take].mean(axis=1))
    return result


def tables(truth, forecasts, period, months, draws=10000):
    years = dict(zip(PERIODS, (50, 15, 23)))[period]
    need(
        truth.shape == (years, 12, 22)
        and forecasts.shape == (3, 3, years, 12, 22)
        and np.isfinite(truth).all()
        and np.isfinite(forecasts).all(),
        "invalid origin period arrays",
    )
    indices = bootstrap_indices(years, draws)
    rows = []
    for m, model in enumerate(MODELS):
        reference = forecasts[0, m]
        ref = geo.points(reference, truth)
        for w, width in enumerate(WIDTHS[1:], 1):
            x = forecasts[w, m]
            score = geo.points(x, truth)
            delta = score["rmse"] - ref["rmse"]
            delta_r = score["r"] - ref["r"]
            centered = np.mean(geo.centered(x - truth, 0) ** 2, axis=0) - np.mean(
                geo.centered(reference - truth, 0) ** 2, axis=0
            )
            boot = bootstrap_difference(x, reference, truth, indices)
            for band in BANDS:
                leads = np.arange(LEADS[0], LEADS[-1] + 1)
                within = (leads >= band[0]) & (leads <= band[1])
                for month in range(1, 13):
                    cells = (months == month) & within[None, :]
                    n = int(cells.sum())
                    need(n == band[1] - band[0] + 1, "wrong input-end-month cell coverage")
                    values = delta[cells]
                    lo, hi = np.quantile(boot[:, cells].mean(axis=1), (0.025, 0.975))
                    omitted = [float(delta[cells & (leads[None, :] != l)].mean()) for l in leads[within]]
                    rows.append(
                        dict(
                            period=period,
                            model=model,
                            width=width,
                            band=geo.band_name(band),
                            month=month,
                            years=years,
                            n_cells=n,
                            rmse=float(score["rmse"][cells].mean()),
                            ref_rmse=float(ref["rmse"][cells].mean()),
                            delta_rmse=float(values.mean()),
                            lo=float(lo),
                            hi=float(hi),
                            delta_r=float(delta_r[cells].mean()),
                            delta_mse=float((score["mse"] - ref["mse"])[cells].mean()),
                            delta_bias2=float((score["bias2"] - ref["bias2"])[cells].mean()),
                            delta_centered=float(centered[cells].mean()),
                            median_delta=float(np.median(values)),
                            leave_lead_min=min(omitted),
                            leave_lead_max=max(omitted),
                            rmse_wins=int((values < 0).sum()),
                        )
                    )
    return rows


def run(root, previous, data):
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    dependencies = {name: audit.hash_file(REPO / name) for name in DEPENDENCIES}
    months = calendar_months(inner.signed_payload(REPO / CALENDAR, dependencies[CALENDAR]))
    ph, selection, ref, report_inputs, max_initial, tickets = prior_reviews(root, previous)
    sha, payload = read_origin(root, tickets)
    early, losses, truth, maximum = learning.collect(root, previous, ph, selection, ref)
    same(maximum, max_initial, "initialization maximum differs from learning review")
    outer, inputs = rank.collect(root, previous, data)
    same(inputs, report_inputs, "authenticated score inputs differ from origin reference")
    rows = []
    for period, (target, forecast) in zip(PERIODS, period_arrays(early, truth, selection["chosen"], outer)):
        rows.extend(tables(target, forecast, period, months))
    need(len(rows) == ROWS, "origin row count differs")
    geo.check_table(payload, rows, "origin")
    need(
        prior_reviews(root, previous)[-1] == tickets and read_origin(root, tickets) == (sha, payload),
        "origin or reviewed inputs changed during verification",
    )
    audit.signed(checker, checker_sha)
    for name, digest in dependencies.items():
        audit.signed(REPO / name, digest)
    review = dict(
        version=1, origin=sha, checker=checker_sha, rows=ROWS, draws=10000, dependencies=dependencies
    )
    digest = rank.old.write_seal(root, "origin_review", review)
    print(f"origin PASS rows={ROWS} draws=10000 review_sha256={digest}", flush=True)
    return digest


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
        TypeError,
        ImportError,
        IndexError,
        EOFError,
    ) as exc:
        print(f"origin review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
