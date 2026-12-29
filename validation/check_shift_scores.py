"""Independently authenticate and rescore the four-arm source-transfer experiment."""

import argparse
from itertools import product
from pathlib import Path
import sys

from validation import check_geo_scores as geo
from validation import replay_shift_forecasts as replay

import numpy as np


fit, old, inner, raw, audit = replay.fit, replay.old, replay.inner, replay.raw, replay.audit
need, same = geo.need, geo.same
REPO = replay.REPO
MODELS, SEASONS, LEADS, SEEDS, BANDS = geo.MODELS, geo.SEASONS, geo.LEADS, geo.SEEDS, geo.BANDS
ARMS, PROBE = replay.ARMS, fit.PROBE
MAIN = ("truth", "fit_truth", "persistence")
SHAPES = {
    name: shape + (12, 22) if name in MAIN else (3, 4, 5, *shape[1:], 12, 22)
    for name, shape in replay.SHAPES["main"].items()
}
SHAPES.update(member_pred=(3, 4, 5, 2, 21, 139, 12, 6), member_truth=(21, 139, 12, 6))
ROWS = dict(
    cells=3696,
    axes=476,
    bands=98,
    comparisons=189,
    robustness=9,
    factorial=63,
    transfer=324,
    learning=144,
    members=336,
    transition=2808,
    reliance=96,
    thermal=624,
    extremes=96,
)
SOURCE_FILES = (
    "ocean_shift/report.py",
    "ocean_shift/scores.py",
    "ocean_shift/mechanism.py",
    "ocean_shift/repeat.py",
    *geo.SOURCE_FILES,
)
DEPENDENCIES = (
    "validation/check_geo_scores.py",
    "validation/replay_shift_forecasts.py",
    "validation/check_shift_fit.py",
    "validation/check_shift_mechanism.py",
    "validation/replay_cell.py",
    "validation/replay_memory.py",
    "validation/replay_geo_inner.py",
    "validation/replay_geo_outer.py",
    "validation/replay_rank_inner.py",
    "validation/replay_rank_outer.py",
)
PAIRS = (
    ("SP", "R"),
    ("S", "R"),
    ("P", "R"),
    ("SP", "S"),
    ("SP", "P"),
    ("R", "persistence"),
    ("R", "zero"),
    ("SP", "persistence"),
    ("SP", "zero"),
)
EFFECTS = (
    ("separate", (-0.5, 0.5, -0.5, 0.5)),
    ("perturb", (-0.5, -0.5, 0.5, 0.5)),
    ("interaction", (1, -1, -1, 1)),
)
LONG = (13, 23)


def checked_repeat(root, context):
    """Authenticate both training traces and compare every repeated checkpoint tensor."""
    review, sha = inner.seal(root, "repeat_review")
    dh, sh = context.control["design"], context.control["selection"]
    directory = root / "repeat"
    raw.exact_children(directory, fit.ARMS)
    copies, receipts = {}, {}
    for group in fit.ARMS:
        raw.exact_children(directory / group, ("dev",))
        top = directory / group / "dev"
        raw.exact_children(top, MODELS)
        for model in MODELS:
            band = top / model
            raw.exact_children(band, ("L13",))
            raw.exact_children(band / "L13", ("S12",))
            raw.exact_children(band / "L13" / "S12", ("42",), workers=True)
            task = (model, 13, 12, 42)
            ident = group + "/" + raw.identity(task)
            original_sha = context.selection["index"][ident]
            copied_sha = review["copies"][ident]
            original, a, summary_a = fit.read_fit(root, group, task, dh, original_sha)
            copied, b, summary_b = fit.read_fit(directory, group, task, dh, copied_sha)
            same(
                {k: v for k, v in a.items() if k != "files"},
                {k: v for k, v in b.items() if k != "files"},
                "repeat receipt differs",
            )
            need(all(np.array_equal(v, summary_b[k]) for k, v in summary_a.items()), "repeat traces differ")
            for arm, epoch in product(fit.ARMS[group], fit.PRE):
                name = f"{arm}{epoch}.pt"
                states = [
                    replay.rank_inner.checkpoint(fit.initial_network(task), path / name, rec["files"][name])
                    for path, rec in ((original, a), (copied, b))
                ]
                same(states[0], states[1], "repeat checkpoint tensors differ")
            copies[ident], receipts[ident] = copied_sha, original_sha
    same(
        review,
        dict(
            version=1,
            design=dh,
            selection=sh,
            code=replay.hashes(("ocean_shift/repeat.py",)),
            fits=21,
            states=42,
            receipts=receipts,
            copies=copies,
        ),
        "repeat review binding differs",
    )
    return sha


def checked_forecast_review(root, reference, context):
    """Cross-check the closed replay against the exact four partitions and all job receipts."""
    review, sha = inner.seal(root, "forecast_review")
    directory = root / "forecast_parts"
    need(directory.is_dir() and not directory.is_symlink(), "forecast review directory missing")
    expected = {f"p{i}{suffix}" for i in range(replay.PARTS) for suffix in ("", ".json", ".sha256")}
    need(old.review_members(directory) == expected, "unexpected forecast review partitions")
    parts, cells = {}, {}
    for i in range(replay.PARTS):
        recorded, ph = inner.seal(directory, f"p{i}")
        found, chunk = replay.collect_part(root, reference, context, i, False)
        same(recorded, found, "forecast partition summary differs")
        need(not (set(cells) & set(chunk)), "overlapping forecast review partitions")
        cells.update(chunk)
        parts[f"p{i}"] = ph
    need(set(cells) == fit.index_keys(), "forecast replay coverage differs")
    summary = replay.summarize(cells)
    need(summary["main"] == 3960 and summary["members"] == 1080, "forecast replay count differs")
    need(
        sum(len(receipt["states"]) for receipt in cells.values()) == 40320,
        "forecast state coverage differs",
    )
    same(
        review,
        dict(version=1, **context.binding, parts=parts, **summary),
        "forecast review binding differs",
    )
    return cells, sha


def input_seals(root, context, reference):
    repeat_sha = checked_repeat(root, context)
    evidence, forecast_sha = checked_forecast_review(root, reference, context)
    inputs = {k: context.control[k] for k in ("design", "selection", "fit_review")}
    inputs.update(
        repeat_review=repeat_sha, forecasts=context.binding["forecasts"], forecast_review=forecast_sha
    )
    return evidence, inputs


def collect(root, previous, reference, data):
    replay.check_paths((root, previous, reference, data))
    raw.configure_threads()
    replay.outer.check_calendar()
    context = replay.attest(root, previous, reference)
    evidence, inputs = input_seals(root, context, reference)
    soda = old.checked_source(data, context.protocol)
    cmip = fit.source_archive(data, context.protocol)
    need(cmip.labels.shape == (21, 141, 12), "CMIP5 source member calendar differs")
    weights = old.geographic_proxies(soda)[0]
    arrays = {name: np.full(shape, np.nan) for name, shape in SHAPES.items()}
    for s, season in enumerate(SEASONS):
        for l, lead in enumerate(LEADS):
            x, truth, fitted = replay.main_inputs(soda, lead, season)
            persistence = np.sum(x[65:, -1, 0].astype(np.float64) * weights, axis=(1, 2))
            arrays["truth"][:, s, l], arrays["fit_truth"][:, s, l] = truth, fitted
            if lead in PROBE:
                p = PROBE.index(lead)
                fit.calendar(lead, season)
                members = cmip.labels[:, 2:141, s].astype(np.float64)
                arrays["member_truth"][:, :, s, p] = members
            for i, model in enumerate(MODELS):
                for j, seed in enumerate(SEEDS):
                    task = (model, lead, season, seed)
                    tag = raw.identity(task)
                    rec, v = replay.read_forecast(root, "main", task, context)
                    same(
                        rec["pred"], evidence["main/" + tag]["pred"], "main forecasts changed since replay"
                    )
                    need(
                        np.array_equal(v["truth"], truth) and np.array_equal(v["fit_truth"], fitted),
                        "SODA target differs from authenticated source",
                    )
                    need(
                        np.allclose(v["persistence"], persistence, rtol=1e-10, atol=1e-10),
                        "SODA persistence differs from authenticated source",
                    )
                    if i == j == 0:
                        arrays["persistence"][:, s, l] = v["persistence"]
                    need(
                        np.array_equal(arrays["persistence"][:, s, l], v["persistence"]),
                        "persistence differs across runs",
                    )
                    epoch = fit.PRE.index(replay.frozen_epoch(task))
                    need(
                        np.array_equal(v["forecast"][:, :65], v["inner"][:, epoch]),
                        "selected SODA epoch differs",
                    )
                    need(
                        abs((v["forecast"] - v["rest"] - v["level"] + v["null"][:, None])[[1, 3]]).max()
                        <= replay.TOL,
                        "separate forecasts differ from additive components",
                    )
                    for name, value in v.items():
                        if name not in MAIN:
                            arrays[name][i, :, j, ..., s, l] = value
                    if lead in PROBE:
                        rec, v = replay.read_forecast(root, "members", task, context)
                        same(
                            rec["pred"],
                            evidence["members/" + tag]["pred"],
                            "member forecasts changed since replay",
                        )
                        need(
                            np.array_equal(v["truth"], members),
                            "CMIP5 target differs from authenticated member",
                        )
                        arrays["member_pred"][i, :, j, ..., s, p] = v["forecast"]
    validate_arrays(arrays)
    return arrays, inputs


def validate_arrays(arrays):
    need(set(arrays) == set(SHAPES), "unexpected score arrays")
    for name, shape in SHAPES.items():
        v = arrays[name]
        need(
            v.shape == shape and v.dtype == np.float64 and np.isfinite(v).all(),
            f"invalid score array {name}",
        )
    for name in ("truth", "fit_truth", "member_truth"):
        v = arrays[name]
        need(np.all(v == v[..., :1]), f"{name} differs across leads")
    need(
        np.array_equal(arrays["truth"][:65], arrays["fit_truth"][np.r_[:50, 55:70]]),
        "SODA period truth differs",
    )


def block_indices(draws, block, years=23, seed=20261228):
    need(type(draws) is int and draws > 0 and block in (2, 3, 5), "invalid block resampling")
    if block == 3 and years == 23 and seed == 20261228:
        return geo.bootstrap_indices(draws)
    starts = np.random.default_rng(seed).integers(0, years, size=(draws, (years + block - 1) // block))
    return ((starts[..., None] + np.arange(block)) % years).reshape(draws, -1)[:, :years]


def error_measures(late, middle, axis):
    bias = late.mean(axis=axis)
    mse = (late**2).mean(axis=axis)
    gap = bias - middle.mean(axis=axis)
    return np.sqrt(mse), bias**2, mse - bias**2, gap**2


def robustness_rows(arrays, forecasts, truth, draws):
    rows = []
    sl = geo.band_slice(LONG)
    indices = {
        block: (block_indices(draws, block), block_indices(draws, block, 15, 20261230))
        for block in (2, 3, 5)
    }
    for i, model in enumerate(MODELS):
        a, b = (model + "_" + arm for arm in ("SP", "R"))
        ae, be = ((forecasts[k] - truth)[..., sl] for k in (a, b))
        am, bm = (
            (arrays["forecast"][i, arm, :, 50:65].mean(axis=0) - arrays["truth"][50:65])[..., sl]
            for arm in (3, 0)
        )
        observed = [(x - y).mean() for x, y in zip(error_measures(ae, am, 0), error_measures(be, bm, 0))]
        for block in (2, 3, 5):
            # Pair both arms on the same sampled years; resample the middle period independently.
            late, middle = indices[block]
            delta = np.empty((draws, 4))
            for start in range(0, draws, 128):
                chunk = slice(start, start + 128)
                av = error_measures(ae[late[chunk]], am[middle[chunk]], 1)
                bv = error_measures(be[late[chunk]], bm[middle[chunk]], 1)
                delta[chunk] = np.stack([(x - y).mean(axis=(1, 2)) for x, y in zip(av, bv)], axis=1)
            limits = [geo.interval(values) for values in delta.T]
            need(all(missing == 0 for _, _, missing in limits), "undefined robustness difference")
            (lo, hi, _), (blo, bhi, _), (clo, chi, _), (glo, ghi, _) = limits
            flo, fhi, missing = geo.interval(delta[:, 0], 0.025 / 3)
            need(missing == 0, "undefined robustness difference")
            rows.append(
                dict(
                    model=model,
                    block=block,
                    delta_rmse=float(observed[0]),
                    lo=lo,
                    hi=hi,
                    family_lo=flo,
                    family_hi=fhi,
                    delta_bias2=float(observed[1]),
                    bias2_lo=blo,
                    bias2_hi=bhi,
                    delta_centered=float(observed[2]),
                    centered_lo=clo,
                    centered_hi=chi,
                    delta_gap_ms=float(observed[3]),
                    gap_ms_lo=glo,
                    gap_ms_hi=ghi,
                )
            )
    return rows


def factorial_rows(scores, boot):
    rows = []
    for model in MODELS:
        names = [model + "_" + arm for arm in ARMS]
        for effect, weights in EFFECTS:
            for band in BANDS:
                sl = geo.band_slice(band)

                def contrast(metric):
                    return sum(w * scores[n][metric][:, sl].mean() for w, n in zip(weights, names))

                delta = sum(w * boot[n][band]["rmse"] for w, n in zip(weights, names))
                lo, hi, missing = geo.interval(delta)
                need(missing == 0, "undefined factorial bootstrap")
                bias2 = contrast("bias2")
                rows.append(
                    dict(
                        model=model,
                        effect=effect,
                        band=geo.band_name(band),
                        delta_rmse=float(contrast("rmse")),
                        lo=lo,
                        hi=hi,
                        delta_r=float(contrast("r")),
                        delta_bias2=float(bias2),
                        delta_centered=float(contrast("mse") - bias2),
                    )
                )
    return rows


def tables(arrays, draws=10000):
    truth = arrays["truth"][65:]
    members = {
        m + "_" + a: arrays["forecast"][i, k, :, 65:]
        for i, m in enumerate(MODELS)
        for k, a in enumerate(ARMS)
    }
    forecasts = {m: x.mean(axis=0) for m, x in members.items()}
    forecasts.update(persistence=arrays["persistence"], zero=np.zeros_like(truth))
    indices = block_indices(draws, 3)
    scores, boot, leave_rmse = {}, {}, {}
    cells, axes, bands, comparisons = [], [], [], []
    for model, x in forecasts.items():
        metrics = scores[model] = geo.points(x, truth)
        boot[model] = geo.bootstrap_bands(x, truth, indices, BANDS)
        omitted = (
            np.stack([np.delete(members[model], j, axis=0).mean(axis=0) for j in range(5)])
            if model in members
            else x[None]
        )
        leave_rmse[model] = geo.rmse(omitted, truth, axis=1)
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
        for arm, control in PAIRS:
            a = model + "_" + arm
            b = model + "_" + control if control in ARMS else control
            change = geo.rmse(forecasts[a], forecasts[b])
            leave = leave_rmse[a] - leave_rmse[b]
            for band in BANDS:
                ma, mb = scores[a], scores[b]
                ar, br = boot[a][band], boot[b][band]
                sl = geo.band_slice(band)
                rlo, rhi, mr = geo.interval(ar["r"] - br["r"])
                delta = ar["rmse"] - br["rmse"]
                elo, ehi, me = geo.interval(delta)
                need(me == 0, "undefined comparison bootstrap")
                flo, fhi = (
                    geo.interval(delta, 0.025 / 3)[:2]
                    if arm == "SP" and control == "R" and band == LONG
                    else (np.nan, np.nan)
                )
                omitted = leave[:, :, sl].mean(axis=(1, 2))
                comparisons.append(
                    dict(
                        model=a,
                        reference=b,
                        band=geo.band_name(band),
                        delta_r=float(ma["r"][:, sl].mean() - mb["r"][:, sl].mean()),
                        delta_rmse=float(ma["rmse"][:, sl].mean() - mb["rmse"][:, sl].mean()),
                        delta_r_lo=rlo,
                        delta_r_hi=rhi,
                        delta_rmse_lo=elo,
                        delta_rmse_hi=ehi,
                        n_boot=len(indices),
                        n_undefined_r_draws=mr,
                        **geo.wins(ma, mb, band),
                        family_lo=flo,
                        family_hi=fhi,
                        leave_one_min=float(omitted.min()),
                        leave_one_max=float(omitted.max()),
                        change_rms=float(change[:, sl].mean()),
                    )
                )
    return dict(
        cells=cells,
        axes=axes,
        bands=bands,
        comparisons=comparisons,
        robustness=robustness_rows(arrays, forecasts, truth, draws),
        factorial=factorial_rows(scores, boot),
    )


def calculate(arrays, draws=10000):
    from validation import check_shift_mechanism

    result = tables(arrays, draws)
    result.update(check_shift_mechanism.tables(arrays, draws))
    same({k: len(v) for k, v in result.items()}, ROWS, "independent score rows differ")
    return result


def read_report(root):
    report, sha = inner.seal(root, "report")
    need(
        set(report) == {"version", "inputs", "sources", "rows", "files"}
        and type(report["version"]) is int
        and report["version"] == 1,
        "invalid score report fields",
    )
    same(report["rows"], ROWS, "report score rows differ")
    need(set(report["sources"]) == set(SOURCE_FILES), "report source list differs")
    for name, expected in report["sources"].items():
        audit.signed(REPO / name, expected)
    directory = root / "scores"
    expected = {name + ".csv" for name in ROWS}
    need(directory.is_dir() and not directory.is_symlink(), "invalid score directory")
    need({p.name for p in directory.iterdir()} == expected == set(report["files"]), "score files differ")
    payloads = {
        name: inner.signed_payload(directory / (name + ".csv"), report["files"][name + ".csv"])
        for name in ROWS
    }
    return report, sha, payloads


def run(root, previous, reference, data):
    root, previous, reference, data = map(Path, (root, previous, reference, data))
    checker_path = Path(__file__).resolve()
    checker = audit.hash_file(checker_path)
    dependencies = replay.hashes(DEPENDENCIES)
    report, sha, payloads = read_report(root)
    arrays, inputs = collect(root, previous, reference, data)
    same(report["inputs"], inputs, "score input seals differ")
    print("Four-arm forecasts authenticated; independently resampling 10000 target years", flush=True)
    for name, rows in calculate(arrays).items():
        geo.check_table(payloads[name], rows, name)
    need(read_report(root) == (report, sha, payloads), "report changed during verification")
    context = replay.attest(root, previous, reference)
    _, end = input_seals(root, context, reference)
    same(end, inputs, "score inputs changed during verification")
    audit.signed(checker_path, checker)
    same(replay.hashes(DEPENDENCIES), dependencies, "verification dependencies changed")
    result = dict(version=1, report=sha, checker=checker, dependencies=dependencies, draws=10000, rows=ROWS)
    review_sha = old.write_seal(root, "score_review", result)
    print(
        f"Shift score PASS report_sha256={sha} review_sha256={review_sha} rows={sum(ROWS.values())}",
        flush=True,
    )
    return review_sha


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
        print(f"Shift score FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
