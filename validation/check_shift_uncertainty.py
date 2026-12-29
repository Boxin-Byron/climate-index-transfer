"""Independently resample the two held SODA periods and the fixed-map R4 worlds."""

import argparse
from pathlib import Path
import sys

from validation import replay_shift_drift as drift


DRIFT_TICKET = "353756ae45c5b2e124162b33fe7cf710f269239e6b9dd9d14bb841a95194d4ce"
DRAWS, ROWS = 10000, 225
BLOCKS = (2, 3, 5)
METRICS = ("forecast", "target", "bias", "rms_bias", "vs_R")
DRIFT_METRICS = drift.FACTORS
CHECKER = "validation/check_shift_uncertainty.py"
need, same = drift.need, drift.same
REPO, audit, inner = drift.REPO, drift.audit, drift.inner


def dependencies(scores):
    files = {
        "validation/check_shift_scores.py",
        "validation/replay_shift_drift.py",
        *scores.DEPENDENCIES,
        *drift.DEPENDENCIES,
    }
    return scores.replay.hashes(sorted(files))


def sources(scores):
    return ("ocean_shift/SENSITIVITY.md", "ocean_shift/uncertainty.py", *scores.SOURCE_FILES)


def score_evidence(root, scores):
    report, sha, _ = scores.read_report(root)
    review, ticket = inner.seal(root, "score_review")
    same(
        review,
        dict(
            version=1,
            report=sha,
            checker=audit.hash_file(REPO / "validation/check_shift_scores.py"),
            dependencies=scores.replay.hashes(scores.DEPENDENCIES),
            draws=DRAWS,
            rows=scores.ROWS,
        ),
        "score review binding differs",
    )
    return report["inputs"], ticket


def drift_evidence(root, scores):
    doc, sha, arrays, _ = drift.read_drift(root, drift.attest_profile(root))
    review, ticket = inner.seal(root, "drift_review")
    same(ticket, DRIFT_TICKET, "different locked drift review")
    same(
        review,
        dict(
            version=1,
            drift=sha,
            checker=audit.hash_file(REPO / "validation/replay_shift_drift.py"),
            states=3960,
            rows=drift.ROWS,
            max_abs=review["max_abs"],
            dependencies=scores.replay.hashes(drift.DEPENDENCIES),
        ),
        "drift review binding differs",
    )
    need(
        type(review["max_abs"]) in (int, float) and 0 <= review["max_abs"] <= drift.TOL,
        "failed drift review",
    )
    return doc, sha, ticket, arrays


def read_uncertainty(root, scores, drift_ticket, score_ticket):
    doc, sha = inner.seal(root, "uncertainty")
    same(
        doc,
        dict(
            version=1,
            drift_review=drift_ticket,
            score_review=score_ticket,
            code=scores.replay.hashes(sources(scores)),
            files={"uncertainty.csv": doc["files"]["uncertainty.csv"]},
            rows=ROWS,
            draws=DRAWS,
        ),
        "uncertainty manifest differs",
    )
    return doc, sha, inner.signed_payload(root / "uncertainty.csv", doc["files"]["uncertainty.csv"])


def annual_fields(arrays, worlds):
    """Keep 132-cell forecasts for RMS and annual world means for linear allocations."""
    import numpy as np

    truth, predicted = arrays["truth"], arrays["forecast"]
    need(
        truth.shape == drift.SHAPES["truth"] and predicted.shape == (3, 4, 5, 88, 12, 22),
        "incorrect four-arm forecast shape",
    )
    need(all(np.isfinite(v).all() for v in (truth, predicted)), "nonfinite forecast or truth")
    need(
        set(worlds) == set(drift.SHAPES)
        and all(
            worlds[k].shape == shape and worlds[k].dtype == np.float64 and np.isfinite(worlds[k]).all()
            for k, shape in drift.SHAPES.items()
        ),
        "invalid drift archive",
    )
    need(np.array_equal(truth[50:], worlds["truth"][50:]), "drift truth differs from four-arm truth")
    forecast = predicted[:, :, :, 50:, :, 11:].mean(axis=2)
    target = truth[50:, :, 11:]
    # A linear permutation allocation can commute with averaging across seeds and cells.
    counterfactual = worlds["pred"][:, :, :, 65:, :, 11:].mean(axis=(1, 4, 5))
    return (
        forecast.transpose(2, 0, 1, 3, 4).reshape(38, 3, 4, 132),
        target.reshape(38, 132),
        counterfactual.transpose(2, 0, 1),
    )


def measure(fields, middle, late):
    """One vectorized batch of paired draws with independent period samples."""
    import numpy as np

    forecast, target, worlds = fields

    def change(years):
        return years[15:][late].mean(axis=1) - years[:15][middle].mean(axis=1)

    fc, obs = change(forecast), change(target)
    bias = fc - obs[:, None, None]
    signed = bias.mean(axis=-1)
    stats = np.stack(
        (
            fc.mean(axis=-1),
            np.broadcast_to(obs.mean(axis=-1)[:, None, None], signed.shape),
            signed,
            np.sqrt(np.mean(bias**2, axis=-1)),
            signed - signed[:, :, :1],
        ),
        axis=-1,
    )

    before = worlds[:15][middle].mean(axis=1)
    after = worlds[15:][late].mean(axis=1)
    game = np.concatenate((before, after), axis=-1).transpose(2, 0, 1)
    allocation = drift.allocation(game).transpose(1, 2, 0)
    need(
        np.max(np.abs(allocation.sum(axis=-1) - stats[:, :, 0, 0])) <= drift.TOL,
        "fixed-map allocation does not close against R forecast change",
    )
    return np.concatenate((stats.reshape(len(middle), 3, 20), allocation), axis=-1)


def tables(arrays, worlds, draws=DRAWS):
    import numpy as np
    from validation import check_shift_scores as scores

    fields = annual_fields(arrays, worlds)
    point = measure(fields, np.arange(15)[None], np.arange(23)[None])[0]
    intervals = {}
    for block in BLOCKS:
        middle = scores.block_indices(draws, block, 15, 20261230)
        late = scores.block_indices(draws, block, 23, 20261228)
        samples = np.empty((draws, 3, 25), dtype=np.float64)
        for start in range(0, draws, 128):
            batch = slice(start, start + 128)
            samples[batch] = measure(fields, middle[batch], late[batch])
        need(np.isfinite(samples).all(), "nonfinite uncertainty sample")
        intervals[block] = np.quantile(samples, (0.025, 0.975), axis=0)

    rows = []
    for m, model in enumerate(scores.MODELS):
        for a, arm in enumerate(scores.ARMS):
            fields = [(name, a * len(METRICS) + i) for i, name in enumerate(METRICS)]
            if arm == "R":
                fields.extend((name, 20 + i) for i, name in enumerate(DRIFT_METRICS))
            for block in BLOCKS:
                for name, i in fields:
                    lo, hi = intervals[block][:, m, i]
                    rows.append(
                        dict(
                            model=model,
                            arm=arm,
                            block=block,
                            metric=name,
                            value=float(point[m, i]),
                            lo=float(lo),
                            hi=float(hi),
                        )
                    )
    need(len(rows) == ROWS, "uncertainty row coverage differs")
    return rows


def run(root, previous, reference, data):
    drift.old.configure_environment()
    from validation import check_shift_scores as scores

    root, previous, reference, data = map(Path, (root, previous, reference, data))
    scores.replay.check_paths((root, previous, reference, data))
    checker = audit.hash_file(Path(__file__).resolve())
    deps = dependencies(scores)
    report_inputs, score_ticket = score_evidence(root, scores)
    drift_doc, drift_sha, drift_ticket, worlds = drift_evidence(root, scores)
    doc, sha, payload = read_uncertainty(root, scores, drift_ticket, score_ticket)
    arrays, inputs = scores.collect(root, previous, reference, data)
    same(inputs, report_inputs, "signed score report input chain differs")
    scores.geo.check_table(payload, tables(arrays, worlds), "uncertainty")

    need(
        read_uncertainty(root, scores, drift_ticket, score_ticket) == (doc, sha, payload),
        "uncertainty evidence changed during review",
    )
    same(score_evidence(root, scores), (inputs, score_ticket), "score evidence changed during review")
    same(inner.seal(root, "drift")[1], drift_sha, "drift seal changed during review")
    same(inner.seal(root, "drift_review")[1], drift_ticket, "drift review changed during review")
    audit.signed(root / "drift.npz", drift_doc["archive"])
    audit.signed(root / "drift.csv", drift_doc["table"])
    context = scores.replay.attest(root, previous, reference)
    _, end = scores.input_seals(root, context, reference)
    same(end, inputs, "forecast evidence changed during review")
    same(dependencies(scores), deps, "verification dependencies changed")
    audit.signed(Path(__file__).resolve(), checker)
    result = dict(version=1, uncertainty=sha, checker=checker, dependencies=deps, rows=ROWS, draws=DRAWS)
    review = drift.old.write_seal(root, "uncertainty_review", result)
    print(f"Uncertainty PASS rows={ROWS} draws={DRAWS} review_sha256={review}", flush=True)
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
        TypeError,
        ImportError,
        IndexError,
        EOFError,
    ) as exc:
        print(f"Uncertainty review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
