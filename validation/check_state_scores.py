"""Independently authenticate and rescore the seventh-round physical-state forecasts."""

import argparse
from itertools import product
from pathlib import Path
import sys

from validation import check_geo_scores as geo
from validation import check_shift_scores as shift
from validation import replay_state_forecasts as replay

import numpy as np


need, same = geo.need, geo.same
MODELS, SEASONS, LEADS, BANDS = geo.MODELS, geo.SEASONS, geo.LEADS, geo.BANDS
PROBE = (2, 7, 10, 13, 18, 23)
FITTED = ("R", "U", "UG", "V", "VG")
ARMS = (*FITTED, "W", "UGcut", "VGcut", "Wcut")
TRANSFER = ("R", "p", "U", "UG", "V", "VG", "W")
EPOCHS = ("1", "4", "locked")
PERIODS = (("1884-1924", slice(0, 41)), ("1930-1944", slice(41, 56)), ("1950-1972", slice(56, 79)))
PAIRS = (
    ("W", "R"),
    ("W", "p"),
    ("W", "VG"),
    ("VG", "V"),
    ("UG", "U"),
    ("V", "U"),
    ("VG", "UG"),
    ("U", "R"),
    ("VG", "R"),
    ("W", "Wcut"),
    ("VG", "VGcut"),
    ("UG", "UGcut"),
    ("V", "p"),
    ("UG", "R"),
    ("W", "zero"),
    ("R", "zero"),
    ("W", "persistence"),
)
LONG = (13, 23)
HELD = (6, 13, 20)
TRAIN = tuple(m for m in range(21) if m not in HELD)
SAMPLES = (
    ("train", TRAIN, slice(0, 88)),
    ("held", HELD, slice(0, 88)),
    ("future", TRAIN, slice(88, 115)),
    ("both", HELD, slice(88, 115)),
)
SHAPES = {name: shape + (12, 22) for name, shape in replay.SHAPES.items()}
SHAPES.update({name: shape + (12, 6) for name, shape in replay.MEMBER_SHAPES.items()})
SHAPES["theta"] = (7, 12, 22)
CORE_ROWS = dict(
    calibration=1584,
    cells=7920,
    axes=1020,
    bands=210,
    comparisons=357,
    robustness=9,
    transfer=756,
    members=1764,
    individual=882,
)
MECHANISM_ROWS = dict(drift=168, components=180, physics=72, extremes=168, signals=252, seeds=84)
ROWS = {**CORE_ROWS, **MECHANISM_ROWS}
SOURCE_FILES = (
    "ocean_state/report.py",
    "ocean_state/scores.py",
    "ocean_state/mechanism.py",
    "ocean_state/predict.py",
    "ocean_shift/scores.py",
    "ocean_geo/skill.py",
    "ocean_geo/report.py",
    "ocean_geo/branch_stats.py",
)
DEPENDENCIES = tuple(
    sorted(
        set(
            (
                *replay.DEPENDENCIES,
                "validation/replay_state_forecasts.py",
                "validation/check_geo_scores.py",
                "validation/check_shift_scores.py",
                "validation/check_state_mechanism.py",
            )
        )
    )
)
REPO = replay.REPO
fit, raw, inner, outer, audit = replay.fit, replay.raw, replay.inner, replay.outer, replay.audit


def calibration(a):
    n = a["cal"].mean(axis=1)
    t = a["cal_y"] - a["cal_p"]
    numerator = (n * t).sum(axis=(2, 3))
    denominator = (n * n).sum(axis=(2, 3))
    weight = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)
    np.clip(weight, 0, 1, out=weight)
    p_mse = (t * t).mean(axis=(0, 1))
    unscaled_mse = ((t - n) ** 2).mean(axis=(2, 3))
    weighted_mse = ((t - n * weight[:, :, None, None]) ** 2).mean(axis=(2, 3))
    eligible = denominator > 1e-12
    need(
        np.all(weighted_mse[eligible] <= np.minimum(p_mse, unscaled_mse)[eligible] + 1e-10),
        "calibration worsens squared error",
    )
    need(
        np.array_equal(weighted_mse[~eligible], np.broadcast_to(p_mse, weighted_mse.shape)[~eligible]),
        "degenerate calibration does not reproduce the physical score",
    )
    rows = []
    for mi, ei, si, li in product(range(3), range(2), range(12), range(22)):
        k = (mi, ei, si, li)
        rows.append(
            dict(
                model=MODELS[mi],
                epoch=(1, 4)[ei],
                season=SEASONS[si],
                lead=LEADS[li],
                numerator=float(numerator[k]),
                denominator=float(denominator[k]),
                weight=float(weight[k]),
                p_mse=float(p_mse[si, li]),
                unscaled_mse=float(unscaled_mse[k]),
                weighted_mse=float(weighted_mse[k]),
            )
        )
    return weight, rows


def locked(epochs, model, leads):
    """Select the preregistered checkpoint from arrays whose first axis is epoch."""
    use_four = (model in ("B", "C")) & (np.asarray(leads) <= 6)
    return np.where(use_four, epochs[1], epochs[0])


def build(a):
    w, _ = calibration(a)
    bare = a["components"].sum(axis=4)
    p = a["p"]
    allpred = {}
    for mi, m in enumerate(MODELS):
        for ai, arm in enumerate(FITTED):
            allpred[m, arm] = bare[mi, ai] if arm == "R" else p + bare[mi, ai]
        scale = w[mi][None, :, None]
        allpred[m, "W"] = p + scale * bare[mi, 4]
        for ai, arm in ((2, "UGcut"), (4, "VGcut")):
            allpred[m, arm] = p + a["components"][mi, ai, :, :, 0]
        allpred[m, "Wcut"] = p + scale * a["components"][mi, 4, :, :, 0]
    forecasts = {
        m + "_" + arm: locked(allpred[m, arm].mean(axis=0), m, LEADS) for m in MODELS for arm in ARMS
    }
    for mi, m in enumerate(MODELS):
        scale = locked(w[mi], m, LEADS)
        for arm, original in (("W", "VG"), ("Wcut", "VGcut")):
            key = m + "_" + arm
            forecasts[key] = np.where(
                scale == 0, p, np.where(scale == 1, forecasts[m + "_" + original], forecasts[key])
            )
    forecasts.update(p=p, persistence=a["persistence"], zero=np.zeros_like(a["truth"][-23:]))
    return w, allpred, forecasts


def skill_tables(forecasts, truth, draws):
    indices = geo.bootstrap_indices(draws)
    scores, boot = {}, {}
    cells, axes, bands, comparisons = [], [], [], []
    for model, forecast in forecasts.items():
        x = forecast[-23:]
        metrics = scores[model] = geo.points(x, truth)
        boot[model] = geo.bootstrap_bands(x, truth, indices, BANDS)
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
            sl = (slice(None), geo.band_slice(band))
            bands.append(dict(model=model, band=geo.band_name(band), **geo.point_group(metrics, sl)))
    for model in MODELS:
        for arm, control in PAIRS:
            a = model + "_" + arm
            b = model + "_" + control if control in ARMS else control
            ma, mb = scores[a], scores[b]
            for band in BANDS:
                ar, br = boot[a][band], boot[b][band]
                sl = geo.band_slice(band)
                rlo, rhi, mr = geo.interval(ar["r"] - br["r"])
                delta = ar["rmse"] - br["rmse"]
                elo, ehi, me = geo.interval(delta)
                need(me == 0, "undefined comparison bootstrap")
                flo, fhi = (
                    geo.interval(delta, 0.025 / 3)[:2]
                    if (arm, control, band) == ("W", "R", LONG)
                    else (np.nan, np.nan)
                )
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
                    )
                )
    return dict(cells=cells, axes=axes, bands=bands, comparisons=comparisons)


def robustness_rows(forecasts, truth, draws):
    rows = []
    sl = geo.band_slice(LONG)
    indices = {
        block: (shift.block_indices(draws, block), shift.block_indices(draws, block, 15, 20261230))
        for block in (2, 3, 5)
    }
    for model in MODELS:
        ae, be = ((forecasts[model + "_" + arm] - truth)[..., sl] for arm in ("W", "R"))
        late_a, middle_a = ae[-23:], ae[-38:-23]
        late_b, middle_b = be[-23:], be[-38:-23]
        av = shift.error_measures(late_a, middle_a, 0)
        bv = shift.error_measures(late_b, middle_b, 0)
        observed = [(x - y).mean() for x, y in zip(av, bv)]
        for block in (2, 3, 5):
            late, middle = indices[block]
            delta = np.empty((draws, 4))
            for start in range(0, draws, 128):
                chunk = slice(start, start + 128)
                av = shift.error_measures(late_a[late[chunk]], middle_a[middle[chunk]], 1)
                bv = shift.error_measures(late_b[late[chunk]], middle_b[middle[chunk]], 1)
                delta[chunk] = np.stack([(x - y).mean(axis=(1, 2)) for x, y in zip(av, bv)], axis=1)
            limits = [geo.interval(values) for values in delta.T]
            need(all(missing == 0 for _, _, missing in limits), "undefined robustness difference")
            (lo, hi, _), (blo, bhi, _), (clo, chi, _), (glo, ghi, _) = limits
            flo, fhi, missing = geo.interval(delta[:, 0], 0.025 / 3)
            need(missing == 0, "undefined robustness family difference")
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


def fields(x, y):
    points = geo.points(x, y)
    centered = points["mse"] - points["bias2"]
    return {
        **{k: points[k] for k in ("r", "rmse", "bias", "sd_ratio", "mse", "bias2")},
        "centered": centered,
        "amplitude": points["amplitude"],
        "unexplained": points["unexplained"],
    }


def average(values, selection):
    return {name: float(value[selection].mean()) for name, value in values.items()}


def transfer_rows(a, allpred, forecasts):
    rows = []
    for m, arm in product(MODELS, TRANSFER):
        if arm == "p":
            epochs = (a["p"],) * 3
        else:
            epochs = (*allpred[m, arm].mean(axis=0), forecasts[m + "_" + arm])
        for ep, pred in zip(EPOCHS, epochs):
            for period, time in PERIODS:
                x, y = pred[time], a["truth"][time]
                values = dict(forecast_mean=x.mean(axis=0), target_mean=y.mean(axis=0), **fields(x, y))
                for band in BANDS[:4]:
                    sl = (slice(None), geo.band_slice(band))
                    rows.append(
                        dict(
                            model=m,
                            arm=arm,
                            epoch=ep,
                            period=period,
                            band=geo.band_name(band),
                            n_cells=values["r"][sl].size,
                            **average(values, sl),
                        )
                    )
    return rows


def member_rows(a, w):
    members, individual = [], []
    probe_cols = [lead - 2 for lead in PROBE]
    truth = a["src_y"]
    p = a["src_p"]
    for mi, m in enumerate(MODELS):
        for arm in TRANSFER:
            if arm == "p":
                epochs = (p,) * 3
            else:
                if arm == "W":
                    scale = w[mi][..., probe_cols][None, :, None, None]
                    seeded = p + scale * (a["src"][mi, 4] - p)
                else:
                    seeded = a["src"][mi, FITTED.index(arm)]
                mean = seeded.mean(axis=0)
                epochs = (*mean, locked(mean, m, PROBE))
            for ep, pred in zip(EPOCHS, epochs):
                for sample, ids, years in SAMPLES:
                    x = pred[list(ids), years].swapaxes(0, 1)
                    y = truth[list(ids), years].swapaxes(0, 1)
                    values = fields(x, y)
                    for li, lead in enumerate((*PROBE, 0)):
                        sl = (slice(None), slice(None), slice(None) if lead == 0 else li)
                        members.append(
                            dict(
                                model=m,
                                arm=arm,
                                epoch=ep,
                                sample=sample,
                                lead=lead,
                                n_members=len(ids),
                                n_cells=72 if lead == 0 else 12,
                                **average(values, sl),
                            )
                        )
                    if ep == "locked":
                        for i, mid in enumerate(ids):
                            individual.append(
                                dict(
                                    model=m,
                                    arm=arm,
                                    sample=sample,
                                    member=mid + 1,
                                    **average(values, (i, slice(None), slice(None))),
                                )
                            )
    return members, individual


def tables(arrays, draws=10000, built=None):
    w, allpred, forecasts = build(arrays) if built is None else built
    _, cal = calibration(arrays)
    result = dict(
        calibration=cal,
        **skill_tables(forecasts, arrays["truth"][-23:], draws),
        robustness=robustness_rows(forecasts, arrays["truth"], draws),
        transfer=transfer_rows(arrays, allpred, forecasts),
    )
    result["members"], result["individual"] = member_rows(arrays, w)
    same({k: len(v) for k, v in result.items()}, CORE_ROWS, "independent core rows differ")
    return result


def calculate(arrays, draws=10000):
    from validation import check_state_mechanism as mechanism

    built = build(arrays)
    result = tables(arrays, draws, built)
    result.update(mechanism.tables(arrays, *built))
    same(mechanism.ROWS, MECHANISM_ROWS, "independent mechanism specification differs")
    same({k: len(v) for k, v in result.items()}, ROWS, "independent score rows differ")
    return result


def validate_arrays(arrays):
    need(set(arrays) == set(SHAPES), "unexpected score arrays")
    for name, shape in SHAPES.items():
        value = arrays[name]
        need(
            value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
            f"invalid score array {name}",
        )
    for name in ("truth", "fit_truth", "cal_y", "src_y"):
        value = arrays[name]
        need(np.all(value == value[..., :1]), f"{name} differs across leads")
    need(
        np.array_equal(arrays["truth"][:56], arrays["fit_truth"][np.r_[9:50, 55:70]]),
        "development period truth differs",
    )
    theta = arrays["theta"]
    expected = theta[0] + np.einsum("ycsl,csl->ysl", arrays["coords"], theta[1:])
    inner.near(arrays["p"], expected, 1e-5, "physical anchor and authenticated theta differ")
    need(np.all(arrays["reference"][1] > 0), "nonpositive source anchor scale")


def checked_sources(data, protocol):
    records = raw.verify_sources(data, REPO, ("CMIP5", "SODA"))
    expected = {name: protocol["raw"][name] for name in records}
    same(
        {name: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for name, v in records.items()},
        expected,
        "score raw source receipts differ",
    )
    return records


def collect(root, previous, data):
    replay.check_paths(root, previous, data)
    control, index, forecasts, review = replay.read_all(root, previous)
    context = fit.attest(root, previous)
    same((context.dh, context.sh), (control["design"], control["selection"]), "fit binding differs")
    checked_sources(data, context.protocol)
    arrays = {name: np.full(shape, np.nan, dtype=np.float64) for name, shape in SHAPES.items()}
    for lead, season in product(LEADS, SEASONS):
        s, l = season - 1, lead - 2
        values = replay.read_result(root, control, index, lead, season)
        _, _, summary = fit.read_fit(root, context, "main", ("A", lead, season, 42))
        inner.near(values["reference"], summary["reference"], 1e-5, "main anchor reference differs")
        arrays["theta"][:, s, l] = summary["theta"]
        for name, value in values.items():
            column = PROBE.index(lead) if name in replay.MEMBER_SHAPES else l
            arrays[name][..., s, column] = value
    validate_arrays(arrays)
    return arrays, dict(forecasts=forecasts, forecast_review=review)


def read_report(root):
    report, sha = inner.seal(root, "report")
    need(
        set(report) == {"version", "forecasts", "forecast_review", "code", "rows", "files", "draws"}
        and type(report["version"]) is int
        and report["version"] == 1
        and type(report["draws"]) is int
        and report["draws"] == 10000,
        "invalid score report fields",
    )
    same(report["rows"], ROWS, "score report rows differ")
    need(
        all(raw.digest_ok(report[name]) for name in ("forecasts", "forecast_review")),
        "invalid score input digests",
    )
    same(report["code"], fit.hashes(SOURCE_FILES), "score production source digests differ")
    directory = root / "scores"
    names = {name + ".csv" for name in ROWS}
    need(directory.is_dir() and not directory.is_symlink(), "invalid score directory")
    need({p.name for p in directory.iterdir()} == names == set(report["files"]), "score files differ")
    payloads = {
        name: inner.signed_payload(directory / (name + ".csv"), report["files"][name + ".csv"])
        for name in ROWS
    }
    return report, sha, payloads


def run(root, previous, data):
    root, previous, data = map(Path, (root, previous, data))
    replay.check_paths(root, previous, data)
    checker_path = Path(__file__).resolve()
    checker = audit.hash_file(checker_path)
    dependencies = fit.hashes(DEPENDENCIES)
    report, sha, payloads = read_report(root)
    arrays, inputs = collect(root, previous, data)
    same({name: report[name] for name in inputs}, inputs, "score input seals differ")
    print("State forecasts authenticated; independently resampling 10000 target years", flush=True)
    for name, rows in calculate(arrays).items():
        geo.check_table(payloads[name], rows, name)
    need(read_report(root) == (report, sha, payloads), "score report changed during verification")
    _, _, end_forecasts, end_review = replay.read_all(root, previous)
    same(
        inputs,
        dict(forecasts=end_forecasts, forecast_review=end_review),
        "score inputs changed during verification",
    )
    context = fit.attest(root, previous)
    checked_sources(data, context.protocol)
    audit.signed(checker_path, checker)
    same(fit.hashes(DEPENDENCIES), dependencies, "score verification dependencies changed")
    result = dict(version=1, report=sha, checker=checker, dependencies=dependencies, draws=10000, rows=ROWS)
    review_sha = outer.write_seal(root, "score_review", result)
    print(
        f"State score PASS report_sha256={sha} review_sha256={review_sha} rows={sum(ROWS.values())}",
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
        print(f"State score FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
