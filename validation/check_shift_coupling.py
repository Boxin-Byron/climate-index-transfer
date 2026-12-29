"""Independent statistics for the frozen same-weight physical interaction probes."""

from validation import check_geo_scores as geo
from validation import check_shift_mechanism as mechanism

import numpy as np


MODELS, ARMS = geo.MODELS, mechanism.ARMS
BANDS, PERIODS = geo.BRANCH_BANDS, mechanism.PERIODS
PROBE, HELD = mechanism.PROBE, mechanism.HELD
PROBE_SHAPES = dict(
    joint=(3, 4, 5, 88, 12, 22),
    k=(3, 4, 5, 88, 12, 22),
    exchange=(3, 4, 5, 38, 12, 22),
    corners=(3, 4, 5, 2, 4, 23, 12, 22),
    held=(3, 4, 5, 3, 139, 12, 6),
)
ROWS = dict(coupling_skill=144, coupling_members=84, coupling_drift=48, coupling_physics=48)


def pair_fields(old, k, y):
    old_error, k_error = old - y, k - y
    old_centered, k_centered = geo.centered(old_error, 0), geo.centered(k_error, 0)
    return dict(
        old_rmse=geo.rmse(old, y),
        k_rmse=geo.rmse(k, y),
        delta_r=geo.pearson(k, y) - geo.pearson(old, y),
        delta_bias2=k_error.mean(axis=0) ** 2 - old_error.mean(axis=0) ** 2,
        delta_centered=(k_centered**2 - old_centered**2).mean(axis=0),
    )


def skill_fields(old, k, y):
    fields = pair_fields(old, k, y)
    sy = np.sqrt((geo.centered(y, 0) ** 2).mean(axis=0))
    old_sd = np.sqrt((geo.centered(old, 0) ** 2).mean(axis=0))
    k_sd = np.sqrt((geo.centered(k, 0) ** 2).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        fields["delta_sd_ratio"] = np.where(sy > 0, (k_sd - old_sd) / sy, np.nan)
    adjustment = geo.centered(old - k, 0)
    fields["adjustment_var"] = (adjustment**2).mean(axis=0)
    fields["twice_cov"] = 2 * (geo.centered(old - y, 0) * adjustment).mean(axis=0)
    geo.need(
        np.allclose(
            fields["delta_centered"], fields["adjustment_var"] - fields["twice_cov"], rtol=1e-10, atol=1e-12
        ),
        "interaction centered-error identity differs",
    )
    return fields


def skill_rows(identity, old, k, truth):
    rows = []
    for label, span in PERIODS:
        fields = skill_fields(old[span], k[span], truth[span])
        for band in BANDS:
            selection = (slice(None), geo.band_slice(band))
            rows.append(
                dict(
                    **identity,
                    period=label,
                    band=geo.band_name(band),
                    **mechanism.average_fields(fields, selection),
                )
            )
    return rows


def member_rows(identity, old, k, truth):
    # Choose the old frozen epoch separately by architecture and lead, then retain held members.
    selected = old[0, HELD].copy()
    if identity["model"] in ("B", "C"):
        selected[..., 0] = old[1, HELD, ..., 0]
    fields = pair_fields(selected.swapaxes(0, 1), k.swapaxes(0, 1), truth[list(HELD)].swapaxes(0, 1))
    rows = []
    for i, lead in enumerate((*PROBE, 0)):
        selection = (slice(None), slice(None), slice(None) if lead == 0 else i)
        rows.append(dict(**identity, lead=lead, **mechanism.average_fields(fields, selection)))
    return rows


def drift_rows(identity, old, add, joint, k, old_exchange, k_exchange, truth, indices):
    def change(v):
        return v[65:].mean(axis=0) - v[50:65].mean(axis=0)

    def response(v, swapped):
        return np.abs(((swapped[:15] - v[50:65]).mean(axis=0) + (v[65:] - swapped[15:]).mean(axis=0)) / 2)

    target_change = change(truth)
    old_gap_ms = (change(old) - target_change) ** 2
    k_gap_ms = (change(k) - target_change) ** 2
    truth = truth[65:]
    fields = dict(
        add_change=change(add),
        inner_change=change(k - add),
        outer_change=change(joint - k),
        joint_change=change(joint),
        k_change=change(k),
        old_response_abs=response(old, old_exchange),
        k_response_abs=response(k, k_exchange),
        delta_rmse=geo.rmse(k[65:], truth) - geo.rmse(old[65:], truth),
    )
    geo.need(
        np.allclose(
            fields["add_change"] + fields["inner_change"] + fields["outer_change"],
            fields["joint_change"],
            rtol=1e-10,
            atol=1e-12,
        ),
        "drift identity differs",
    )
    errors = (k[65:] - truth) ** 2, (old[65:] - truth) ** 2
    samples = np.empty((len(indices), len(BANDS)))
    for start in range(0, len(indices), 128):
        batch = slice(start, start + 128)
        selected = indices[batch]
        difference = np.sqrt(errors[0][selected].mean(axis=1)) - np.sqrt(errors[1][selected].mean(axis=1))
        for j, band in enumerate(BANDS):
            samples[batch, j] = difference[:, :, geo.band_slice(band)].mean(axis=(1, 2))

    rows = []
    for j, band in enumerate(BANDS):
        lo, hi, missing = geo.interval(samples[:, j])
        geo.need(missing == 0, "undefined drift RMSE draw")
        selection = (slice(None), geo.band_slice(band))
        rows.append(
            dict(
                **identity,
                band=geo.band_name(band),
                **mechanism.average_fields(fields, selection),
                lo=lo,
                hi=hi,
                old_gap_ms=float(old_gap_ms[selection].mean()),
                k_gap_ms=float(k_gap_ms[selection].mean()),
            )
        )
    return rows


def physics_rows(identity, corners, old, k, truth, fitted):
    mixed = (corners[:, 0] - corners[:, 1] - corners[:, 2] + corners[:, 3]) / 0.16
    center = fitted[:, :, 0].mean(axis=0)
    scale = np.sqrt((geo.centered(fitted[:, :, 0], 0) ** 2).mean(axis=0))
    observed = truth[65:, :, 0]
    preds = (old[65:], k[65:])
    groups = {
        state: [
            np.flatnonzero(sign * (observed[:, s] - center[s]) >= 1.5 * scale[s])
            if scale[s] > 0
            else np.empty(0, dtype=int)
            for s in range(12)
        ]
        for state, sign in (("warm", 1), ("cold", -1))
    }
    rows = []
    for band in BANDS:
        selection = geo.band_slice(band)
        fields = dict(
            joint_mixed=float(mixed[0, ..., selection].mean()),
            k_mixed=float(mixed[1, ..., selection].mean()),
            joint_abs=float(np.abs(mixed[0, ..., selection]).mean()),
            k_abs=float(np.abs(mixed[1, ..., selection]).mean()),
        )
        for state, sign in (("warm", 1), ("cold", -1)):
            for name, x in zip(("old", "k"), preds):
                means = [
                    sign * (x[events, s, selection].mean() - center[s])
                    for s, events in enumerate(groups[state])
                    if len(events)
                ]
                fields[state + "_" + name] = float(np.mean(means)) if means else np.nan
        rows.append(dict(**identity, band=geo.band_name(band), **fields))
    return rows


def tables(main, probe, draws=10000):
    geo.need(set(probe) == set(PROBE_SHAPES), "incorrect coupling probe keys")
    for name, shape in PROBE_SHAPES.items():
        value = probe[name]
        geo.need(
            value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
            f"invalid coupling probe {name}",
        )
    result = {name: [] for name in ROWS}
    indices = geo.bootstrap_indices(draws)
    for m, model in enumerate(MODELS):
        for a, arm in enumerate(ARMS):
            identity = dict(model=model, arm=arm)
            annual = {
                name: main[name][m, a].mean(axis=0)
                for name in ("forecast", "member_pred", "rest", "level", "null", "exchange")
            }
            auxiliary = {name: value[m, a].mean(axis=0) for name, value in probe.items()}
            old, k = annual["forecast"], auxiliary["k"]
            truth = main["truth"]
            add = annual["rest"] + annual["level"] - annual["null"]
            result["coupling_skill"].extend(skill_rows(identity, old, k, truth))
            result["coupling_members"].extend(
                member_rows(identity, annual["member_pred"], auxiliary["held"], main["member_truth"])
            )
            result["coupling_drift"].extend(
                drift_rows(
                    identity,
                    old,
                    add,
                    auxiliary["joint"],
                    k,
                    annual["exchange"][0],
                    auxiliary["exchange"],
                    truth,
                    indices,
                )
            )
            result["coupling_physics"].extend(
                physics_rows(identity, auxiliary["corners"], old, k, truth, main["fit_truth"])
            )
    geo.same({name: len(rows) for name, rows in result.items()}, ROWS, "coupling row coverage differs")
    return result
