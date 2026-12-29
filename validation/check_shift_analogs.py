"""Independently replay the 18-member network transfer to SODA and score year windows."""

import argparse
from pathlib import Path
import sys

from validation import check_shift_scores as scores

import numpy as np


replay, geo = scores.replay, scores.geo
fit, inner, old, audit = scores.fit, scores.inner, scores.old, scores.audit
need, same = scores.need, scores.same
MODELS, ARMS, SEEDS, SEASONS = scores.MODELS, scores.ARMS, scores.SEEDS, scores.SEASONS
LEADS = (13, 18, 23)
MEMBERS = (6, 13, 20)
METRICS = ("forecast", "target", "bias", "rms_bias")
SHAPES = dict(forecast=(3, 4, 5, 38, 12, 3))
WINDOWS, ROWS, STATES = 97, 144, 2160
SOURCE_FILES = (
    "ocean_shift/analogs.py",
    "ocean_shift/SENSITIVITY.md",
    "ocean_shift/uncertainty.py",
    *scores.SOURCE_FILES,
)
DEPENDENCIES = ("validation/check_shift_scores.py", *scores.DEPENDENCIES)


def score_binding(root):
    report, report_sha, _ = scores.read_report(root)
    review, sha = inner.seal(root, "score_review")
    same(
        review,
        dict(
            version=1,
            report=report_sha,
            checker=audit.hash_file(scores.REPO / "validation/check_shift_scores.py"),
            dependencies=replay.hashes(scores.DEPENDENCIES),
            draws=10000,
            rows=scores.ROWS,
        ),
        "score review binding differs",
    )
    return report, sha


def read_analogs(root, score_sha):
    doc, sha = inner.seal(root, "analogs")
    same(
        doc,
        dict(
            version=1,
            score_review=score_sha,
            code=replay.hashes(SOURCE_FILES),
            archive=doc["archive"],
            files={"analogs.csv": doc["files"]["analogs.csv"]},
            rows=ROWS,
            states=STATES,
        ),
        "analog archive binding differs",
    )
    forecast = old.signed_arrays(root / "analogs.npz", doc["archive"], SHAPES)["forecast"]
    table = inner.signed_payload(root / "analogs.csv", doc["files"]["analogs.csv"])
    return sha, forecast, table


def period_changes(forecast, truth, early, late):
    """Take the paired yearly changes at each of the 36 cells before aggregating."""

    def difference(values):
        return values[late].mean(axis=0) - values[early].mean(axis=0)

    pred, target, bias = [difference(v) for v in (forecast, truth, forecast - truth)]
    return np.array([pred.mean(), target.mean(), bias.mean(), np.sqrt(np.mean(bias**2))])


def rows(arrays, forecast):
    main_leads = [scores.LEADS.index(lead) for lead in LEADS]
    probe_leads = [fit.PROBE.index(lead) for lead in LEADS]
    truth = np.take(arrays["truth"][50:], main_leads, axis=-1)
    answer = []
    for i, model in enumerate(MODELS):
        for a, arm in enumerate(ARMS):
            soda = period_changes(forecast[i, a].mean(axis=0), truth, slice(0, 15), slice(15, 38))
            for member in MEMBERS:
                y = np.take(arrays["member_truth"][member], probe_leads, axis=-1)
                p = np.take(arrays["member_pred"][i, a, :, 0, member].mean(axis=0), probe_leads, axis=-1)
                values = np.stack(
                    [
                        period_changes(p, y, slice(start, start + 15), slice(start + 20, start + 43))
                        for start in range(WINDOWS)
                    ]
                )
                limits = np.quantile(values, (0, 0.05, 0.5, 0.95, 1), axis=0)
                for j, metric in enumerate(METRICS):
                    minimum, q05, median, q95, maximum = limits[:, j]
                    answer.append(
                        dict(
                            model=model,
                            arm=arm,
                            member=member + 1,
                            metric=metric,
                            n_windows=WINDOWS,
                            minimum=minimum,
                            q05=q05,
                            median=median,
                            q95=q95,
                            maximum=maximum,
                            soda=soda[j],
                        )
                    )
    need(len(answer) == ROWS, "analog table coverage differs")
    return answer


def replay_soda(root, reference, data, context, evidence, arrays):
    import torch
    from ocean_geo.grid import compile_grid

    need(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "thread count differs")
    same(fit.HELD, MEMBERS, "member holdout differs")
    need(len(fit.member_ids("members")) == 18, "training fold differs")
    soda = old.checked_source(data, context.protocol)
    geometry = compile_grid(torch.from_numpy(soda.wet.copy()))
    forecast = np.full(SHAPES["forecast"], np.nan)
    seen_files, seen_states = set(), set()
    for l, lead in enumerate(LEADS):
        for s, season in enumerate(SEASONS):
            x, y, _ = replay.main_inputs(soda, lead, season)
            same_lead = scores.LEADS.index(lead)
            need(np.array_equal(y, arrays["truth"][:, s, same_lead]), "SODA truth changed")
            for i, model in enumerate(MODELS):
                for j, seed in enumerate(SEEDS):
                    task = (model, lead, season, seed)
                    ident = "members/" + replay.raw.identity(task)
                    files, initial, _ = replay.weight_files(root, reference, context, "members", task)
                    for a, arm in enumerate(ARMS):
                        net = fit.initial_network(task)
                        same(replay.rank_inner.initial_digest(net), initial[arm], "initialization differs")
                        path, file_sha = files[arm, 1]
                        state_sha = replay.rank_inner.checkpoint(net, path, file_sha)
                        pair = [file_sha, state_sha]
                        index = a * len(replay.PRE) + replay.PRE.index(1)
                        same(pair, evidence[ident]["states"][index], "reviewed member checkpoint differs")
                        need(
                            file_sha not in seen_files and state_sha not in seen_states,
                            "duplicate checkpoint",
                        )
                        seen_files.add(file_sha)
                        seen_states.add(state_sha)
                        forecast[i, a, j, :, s, l] = replay.predict(net, x[50:], geometry, "S" in arm)
    need(len(seen_states) == STATES and np.isfinite(forecast).all(), "analog replay coverage differs")
    return forecast


def run(root, previous, reference, data):
    root, previous, reference, data = map(Path, (root, previous, reference, data))
    replay.check_paths((root, previous, reference, data))
    checker_path = Path(__file__).resolve()
    checker, dependencies = audit.hash_file(checker_path), replay.hashes(DEPENDENCIES)
    report, score_sha = score_binding(root)
    analog_sha, forecast, table = read_analogs(root, score_sha)
    arrays, inputs = scores.collect(root, previous, reference, data)
    same(report["inputs"], inputs, "score inputs differ from signed report")
    context = replay.attest(root, previous, reference)
    evidence, forecast_sha = scores.checked_forecast_review(root, reference, context)
    same(forecast_sha, inputs["forecast_review"], "forecast review changed")
    observed = replay_soda(root, reference, data, context, evidence, arrays)
    maximum = inner.near(forecast, observed, replay.TOL, "SODA analog predictions differ")
    geo.check_table(table, rows(arrays, forecast), "analogs")
    end_sha, end_forecast, end_table = read_analogs(root, score_sha)
    need(
        end_sha == analog_sha and np.array_equal(end_forecast, forecast) and end_table == table,
        "analog archive changed during verification",
    )
    same(score_binding(root), (report, score_sha), "score review changed during verification")
    _, end_inputs = scores.input_seals(root, replay.attest(root, previous, reference), reference)
    same(end_inputs, inputs, "score inputs changed during verification")
    audit.signed(checker_path, checker)
    same(replay.hashes(DEPENDENCIES), dependencies, "verification dependencies changed")
    result = dict(
        version=1,
        analogs=analog_sha,
        checker=checker,
        dependencies=dependencies,
        rows=ROWS,
        states=STATES,
        max_abs=maximum,
    )
    review = old.write_seal(root, "analogs_review", result)
    print(
        f"Analogs PASS review_sha256={review} rows={ROWS} states={STATES} max_abs={maximum:.9g}", flush=True
    )
    return review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run(args.root, args.previous, args.reference, args.data)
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
        print(f"Analogs FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
