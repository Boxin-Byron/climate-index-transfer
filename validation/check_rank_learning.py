"""Independently recompute the fifth-round inner learning diagnostics from signed arrays."""

import argparse
import hashlib
import os
from pathlib import Path
import sys

from validation import replay_rank_inner as rank
from validation import replay_geo_inner as inner
from validation import replay_cell as raw
from validation import replay_memory as audit


REPO = rank.REPO
WIDTHS = (2, 4, 8)
SOURCE_FILES = {
    "ocean_rank/learning.py",
    "ocean_geo/skill.py",
    "ocean_geo/branch_stats.py",
    "ocean_geo/report.py",
}
ROWS = 54
METRICS = ("rmse", "r", "bias", "sd_ratio")
need, same = audit.need, audit.same


def review(root, ph, sh, repo):
    doc, ih = inner.seal(root, "inner_review")
    expected = dict(
        version=1,
        protocol=ph,
        selection=sh,
        checker=audit.hash_file(repo / "validation/replay_rank_inner.py"),
        models=7920,
        states=15840,
        predictions=1029600,
    )
    same({k: v for k, v in doc.items() if k != "max_abs"}, expected, "inner review fields differ")
    need(type(doc["max_abs"]) in (int, float) and 0 <= doc["max_abs"] <= inner.TOL, "inner review failed")
    return ih


def learning(root, ih, repo):
    doc, lh = inner.seal(root, "learning")
    expected = dict(
        version=1,
        inner_review=ih,
        rows=ROWS,
        code={name: audit.hash_file(repo / name) for name in SOURCE_FILES},
    )
    same({k: v for k, v in doc.items() if k != "csv"}, expected, "learning seal differs")
    return lh, inner.signed_payload(root / "learning.csv", doc["csv"])


def collect(root, previous, ph, selection, ref):
    import numpy as np

    m, w, n, s, l = map(len, (inner.MODELS, WIDTHS, inner.SEEDS, inner.SEASONS, inner.LEADS))
    forecasts = np.full((m, w, len(inner.PRE), n, 65, s, l), np.nan)
    losses = np.full((m, w, n, 4, s, l), np.nan)
    truth = np.full((65, s), np.nan)
    maximum = 0.0
    for mi, model in enumerate(inner.MODELS):
        for li, lead in enumerate(inner.LEADS):
            for si, season in enumerate(inner.SEASONS):
                for ni, seed in enumerate(inner.SEEDS):
                    task = (model, lead, season, seed)
                    tag = raw.identity(task)
                    _, _, old = inner.receipt(
                        previous, task, rank.BASELINE["protocol"], ref["development"][tag]
                    )
                    if mi == li == ni == 0:
                        truth[:, si] = old["truth"]
                    need(
                        np.array_equal(old["truth"], truth[:, si]), "reference target differs across cells"
                    )
                    forecasts[mi, 0, :, ni, :, si, li] = old["base"]
                    losses[mi, 0, ni, :, si, li] = old["epoch_mse"]
                    for wi, width in enumerate(WIDTHS[1:], 1):
                        _, rec, arrays = rank.read_fit(
                            root, ph, width, task, selection["development"][f"r{width}/{tag}"]
                        )
                        need(
                            np.array_equal(arrays["truth"], truth[:, si]),
                            "rank target differs from reference",
                        )
                        maximum = max(maximum, rec["initial_error"])
                        forecasts[mi, wi, :, ni, :, si, li] = arrays["forecast"]
                        losses[mi, wi, ni, :, si, li] = arrays["epoch_mse"]
    need(
        all(np.isfinite(a).all() for a in (truth, forecasts, losses)) and (losses >= 0).all(),
        "incomplete or invalid learning arrays",
    )
    same(
        hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest(),
        ref["truth_sha256"],
        "reference truth digest differs",
    )
    return forecasts, losses, truth, maximum


def calculate(forecasts, losses, truth, chosen):
    from validation.check_geo_scores import points, band_slice, band_name

    rows = []
    ensemble = forecasts.mean(axis=3)
    for mi, model in enumerate(inner.MODELS):
        for wi, width in enumerate(WIDTHS):
            for band in inner.BANDS:
                span, tag = band_slice(band), band_name(band)
                for pi, epoch in enumerate(inner.PRE):
                    x = ensemble[mi, wi, pi, :, :, span]
                    row = dict(
                        model=model,
                        width=width,
                        band=tag,
                        epoch=epoch,
                        locked=int(chosen[model][tag]["pre_epoch"] == epoch),
                        n_cells=x.shape[1] * x.shape[2],
                        cmip_mse=float(losses[mi, wi, :, epoch - 1, :, span].mean()),
                    )
                    for label, years in (("early", slice(0, 50)), ("late", slice(50, 65))):
                        metrics = points(x[years], truth[years, :, None])
                        row.update({f"{label}_{key}": float(metrics[key].mean()) for key in METRICS})
                    rows.append(row)
    need(len(rows) == ROWS, "learning row coverage differs")
    return rows


def run(root, previous, repo=REPO):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    dependency = "validation/check_geo_scores.py"
    dependencies = {dependency: audit.hash_file(repo / dependency)}
    from validation.check_geo_scores import check_table

    root, previous = map(Path, (root, previous))
    need(
        root.resolve() != previous.resolve() and root.resolve().parent == previous.resolve().parent,
        "overlapping or misplaced run directories",
    )
    checker = Path(__file__).resolve()
    checker_sha = audit.hash_file(checker)
    ph, sh, selection, _, ref = rank.attest(root, previous, repo)
    ih = review(root, ph, sh, repo)
    lh, payload = learning(root, ih, repo)
    raw.check_tree(previous, "dev")
    for width in WIDTHS[1:]:
        top = root / f"r{width}"
        need(top.is_dir() and not top.is_symlink(), "invalid rank directory")
        raw.check_tree(top, "dev")
    forecasts, losses, truth, maximum = collect(root, previous, ph, selection, ref)
    rows = calculate(forecasts, losses, truth, selection["chosen"])
    check_table(payload, rows, "learning")
    same(rank.attest(root, previous, repo)[:2], (ph, sh), "input seals changed")
    same(review(root, ph, sh, repo), ih, "inner review changed")
    need(
        learning(root, ih, repo) == (lh, payload) and audit.hash_file(checker) == checker_sha,
        "learning artifacts or checker changed",
    )
    audit.signed(repo / dependency, dependencies[dependency])
    return dict(
        version=1,
        learning=lh,
        checker=checker_sha,
        rows=len(rows),
        max_initial_error=maximum,
        dependencies=dependencies,
    )


def main(argv=None):
    from ocean_cell import contract as base

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        doc = run(args.root, args.previous)
        sha = base.seal(args.root, "learning_review", doc)
        same(inner.seal(args.root, "learning_review"), (doc, sha), "learning review seal differs")
        print(
            f"learning PASS rows={doc['rows']} max_initial_error={doc['max_initial_error']:.9g} review_sha256={sha}"
        )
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
        print(f"learning FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
