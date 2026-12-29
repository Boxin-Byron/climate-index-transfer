"""Independently authenticate and score the registered western block-contrast experiment."""

import argparse
import os
from pathlib import Path
import sys

from validation import check_rank_scores as rank
from validation import check_geo_scores as geo
from validation import replay_rank_west as replay

import numpy as np


REPO = rank.REPO
need, same = geo.need, geo.same
inner, audit = rank.inner, rank.audit
WIDTHS, MODELS, BANDS = rank.WIDTHS, rank.MODELS, geo.BRANCH_BANDS
VARIANTS = ("basic", "plus", "bias", "bias_z")
PAIRS = (("plus", "basic"), ("bias_z", "bias"), ("basic", "raw"), ("bias", "raw"), ("plus", "raw"))
SOURCES = ("ocean_rank/WEST.md", "ocean_rank/west.py", *rank.SOURCE_FILES)
CHECKERS = tuple(
    f"validation/{name}.py"
    for name in (
        "check_rank_west",
        "replay_rank_west",
        "check_rank_scores",
        "check_geo_scores",
    )
)
TABLES = {"west": 180, "west_design": 36}
BETA_TOL = 1e-6


def shapes(split):
    n = {"fit": 70, "val": 23}[split]
    out = dict(x=(3, 3, 5, n, 3, 12, 22), truth=(n, 12, 22))
    if split == "fit":
        out["beta"] = (3, 3, 6, 4, 4, 12, 22)
    return out


def checked_arrays(path, digest, split):
    return rank.old.signed_arrays(path, digest, shapes(split))


def validate_arrays(arrays, split):
    spec = shapes(split)
    need(set(arrays) == set(spec), "incorrect western archive fields")
    for name, shape in spec.items():
        value = arrays[name]
        need(
            value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
            f"invalid western array {name}",
        )
    truth = arrays["truth"]
    need(np.array_equal(truth, np.broadcast_to(truth[..., :1], truth.shape)), "truth differs across leads")


def input_seals(root, previous, data):
    paths = root, previous, data
    a, b, c = (p.resolve() for p in paths)
    need(
        all(p.is_dir() and not p.is_symlink() for p in paths)
        and a != b
        and a.parent == b.parent
        and all(c != p and c not in p.parents and p not in c.parents for p in (a, b)),
        "invalid run or source paths",
    )
    ctx = rank.outer.attest(root, previous, REPO)
    _, rh = rank.checked_review(root, ctx)
    inputs = {k: ctx.control[k] for k in ("protocol", "selection", "inner_review")}
    return dict(**inputs, forecasts=ctx.binding["forecasts"], outer_review=rh)


def code_hashes():
    return {name: audit.hash_file(REPO / name) for name in CHECKERS}


def read_fit(root, inputs):
    doc, digest = inner.seal(root, "west_fit")
    sources = {name: audit.hash_file(REPO / name) for name in SOURCES}
    same(
        doc, dict(version=1, inputs=inputs, sources=sources, fit=doc["fit"]), "western fit binding differs"
    )
    arrays = checked_arrays(root / "west_fit.npz", doc["fit"], "fit")
    validate_arrays(arrays, "fit")
    return doc, digest, arrays


def read_fit_review(root, fit_sha, code):
    doc, digest = inner.seal(root, "west_fit_review")
    same(
        doc,
        dict(
            version=1,
            west_fit=fit_sha,
            code=code,
            max_abs=doc["max_abs"],
            max_beta_scaled=doc["max_beta_scaled"],
            max_fitted=doc["max_fitted"],
        ),
        "western fit review binding differs",
    )
    for name, limit in (("max_abs", replay.TOL), ("max_beta_scaled", BETA_TOL), ("max_fitted", 1e-5)):
        need(type(doc[name]) in (int, float) and 0 <= doc[name] <= limit, f"invalid western review {name}")
    return digest


def read_score(root, fit_sha, review_sha):
    doc, digest = inner.seal(root, "west")
    same(
        doc,
        dict(
            version=1,
            west_fit=fit_sha,
            west_fit_review=review_sha,
            val=doc["val"],
            table=doc["table"],
            design=doc["design"],
        ),
        "western score binding differs",
    )
    arrays = checked_arrays(root / "west_val.npz", doc["val"], "val")
    validate_arrays(arrays, "val")
    payloads = {
        name: inner.signed_payload(root / (name + ".csv"), doc[key])
        for name, key in (("west", "table"), ("west_design", "design"))
    }
    return doc, digest, arrays, payloads


def ensemble(members):
    return np.concatenate(
        (members.mean(axis=0, keepdims=True), (members.sum(axis=0, keepdims=True) - members) / 4)
    )


def design(standard, columns):
    return np.concatenate((np.ones((*standard.shape[:-1], 1)), standard[..., list(columns)]), axis=-1)


def pseudoinverse(matrix):
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    keep = s > 1e-10 * s[..., :1]
    inverse = np.divide(1.0, s, where=keep, out=np.zeros_like(s))
    pinv = np.swapaxes(vh, -1, -2) @ (inverse[..., None] * np.swapaxes(u, -1, -2))
    condition = s[..., 0] / np.min(np.where(keep, s, np.inf), axis=-1)
    return pinv, keep.sum(axis=-1), condition


def fit_model(members, truth):
    """Compute the five-seed and five paired leave-one fits via an independent stacked SVD."""
    x = ensemble(members).transpose(0, 3, 4, 1, 2)
    y = truth.transpose(1, 2, 0)
    center = x.mean(axis=-2)
    sd = x.std(axis=-2)
    inverse = np.divide(1.0, sd, where=sd > 1e-6, out=np.zeros_like(sd))
    standard = (x - center[..., None, :]) * inverse[..., None, :]
    beta = np.zeros((*x.shape[:-2], 4, 4))
    stats = {}
    for i, columns in enumerate(((0, 1), (0, 1, 2), (), (2,))):
        matrix = design(standard, columns)
        pinv, r, cond = pseudoinverse(matrix)
        target = y if i < 2 else y - x[..., 0]
        coef = np.einsum("...kn,...n->...k", pinv, target)
        raw = coef[..., 1:] * inverse[..., list(columns)]
        beta[..., i, 0] = coef[..., 0] - np.sum(raw * center[..., list(columns)], axis=-1)
        for j, column in enumerate(columns):
            beta[..., i, column + 1] = raw[..., j]
        if i >= 2:
            beta[..., i, 1] = 1.0
        if i < 2:
            label = VARIANTS[i]
            stats[f"rank_{label}"] = r[0]
            stats[f"condition_{label}"] = cond[0]
        if i == 0:
            z = x[0, ..., 2]
            z_residual = z - np.einsum(
                "...nk,...k->...n", matrix[0], np.einsum("...kn,...n->...k", pinv[0], z)
            )
            stats["z_sd"] = sd[0, ..., 2]
            stats["z_residual_sd"] = np.sqrt(np.mean(z_residual**2, axis=-1))
    beta = beta.transpose(0, 3, 4, 1, 2)
    fitted = predictions(members, beta)
    errors = {name: geo.rmse(pred, truth, axis=1) for name, pred in fitted.items()}
    need(
        (errors["plus"] <= errors["basic"] + 1e-9).all()
        and (errors["bias_z"] <= errors["bias"] + 1e-9).all(),
        "nested western fit increased RMSE",
    )
    return beta, stats


def predictions(members, beta):
    x = ensemble(members)
    values = beta[:, :, 0, None] + np.einsum("gvfsj,gyfsj->gvysj", beta[:, :, 1:], x)
    return dict(**{name: values[:, i] for i, name in enumerate(VARIANTS)}, raw=x[:, :, 0])


def fit_coefficients(arrays):
    validate_arrays(arrays, "fit")
    beta = np.empty(shapes("fit")["beta"])
    diagnostics = {}
    for w in range(3):
        for m in range(3):
            beta[w, m], diagnostics[w, m] = fit_model(arrays["x"][w, m], arrays["truth"])
    return beta, diagnostics


def check_beta(arrays, computed):
    maximum = float(np.max(np.abs(arrays["beta"] - computed) / np.maximum(1.0, np.abs(computed))))
    need(maximum <= BETA_TOL, f"western fit coefficients differ: {maximum:.9g}")
    fitted = 0.0
    for w in range(3):
        for m in range(3):
            x = arrays["x"][w, m]
            a, b = (predictions(x, v[w, m]) for v in (arrays["beta"], computed))
            fitted = max(fitted, max(float(np.max(np.abs(a[name] - b[name]))) for name in VARIANTS))
    need(fitted <= 1e-5, f"western fitted forecasts differ: {fitted:.9g}")
    return maximum, fitted


def design_rows(width, model, metrics):
    rows = []
    for band in BANDS:
        sl = geo.band_slice(band)
        basic, plus = (metrics[f"rank_{v}"][:, sl] for v in ("basic", "plus"))
        rows.append(
            dict(
                width=width,
                model=model,
                band=geo.band_name(band),
                n_cells=basic.size,
                rank_basic_min=int(basic.min()),
                rank_plus_min=int(plus.min()),
                rank_gain_cells=int((plus > basic).sum()),
                condition_basic_max=float(metrics["condition_basic"][:, sl].max()),
                condition_plus_max=float(metrics["condition_plus"][:, sl].max()),
                **{k: float(metrics[k][:, sl].mean()) for k in ("z_sd", "z_residual_sd", "z_added_rms")},
            )
        )
    return rows


def added_rms(members, frozen):
    """Evaluate the registered fit increment with the verified archived coefficient difference."""
    x = members.mean(axis=0)
    delta = frozen[0, 1] - frozen[0, 0]
    result = np.empty((12, 22))
    for s, l in np.ndindex(result.shape):
        increment = delta[0, s, l] + x[:, :, s, l] @ delta[1:, s, l]
        result[s, l] = np.sqrt(np.mean(increment**2))
    return result


def score_rows(width, model, fitted, forecast, fit_truth, truth, indices):
    rows = []
    val_scores = {name: geo.points(pred[0], truth) for name, pred in forecast.items()}
    # Strict win counts require the stated population covariance arithmetic at ties.
    y = geo.centered(truth, 0)
    for name, pred in forecast.items():
        x = geo.centered(pred[0], 0)
        den = np.sqrt(np.mean(x * x, axis=0)) * np.sqrt(np.mean(y * y, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            val_scores[name]["r"] = np.clip(np.mean(x * y, axis=0) / den, -1, 1)
    fit_rmse = {name: geo.rmse(pred[0], fit_truth) for name, pred in fitted.items()}
    boot = {name: geo.bootstrap_bands(pred[0], truth, indices, BANDS) for name, pred in forecast.items()}
    omitted = {name: geo.rmse(pred[1:], truth, axis=1) for name, pred in forecast.items()}
    for variant, reference in PAIRS:
        a, b = val_scores[variant], val_scores[reference]
        change = geo.rmse(forecast[variant][0], forecast[reference][0])
        leave = omitted[variant] - omitted[reference]
        for band in BANDS:
            sl = geo.band_slice(band)
            av, bv = boot[variant][band], boot[reference][band]
            errors = av["rmse"] - bv["rmse"]
            elo, ehi, missing = geo.interval(errors)
            need(missing == 0, "undefined western RMSE draw")
            rlo, rhi, _ = geo.interval(av["r"] - bv["r"])
            flo, fhi = (
                geo.interval(errors, 0.025 / 9)[:2]
                if variant == "plus" and reference == "basic" and band == (13, 23)
                else (np.nan, np.nan)
            )
            omitted_delta = leave[:, :, sl].mean(axis=(1, 2))
            ae, be, ar, br = (v[:, sl] for v in (a["rmse"], b["rmse"], a["r"], b["r"]))
            ew, rw = ae < be, ar > br
            rows.append(
                dict(
                    width=width,
                    model=model,
                    variant=variant,
                    reference=reference,
                    band=geo.band_name(band),
                    n_cells=ae.size,
                    fit_rmse=float(fit_rmse[variant][:, sl].mean()),
                    fit_ref_rmse=float(fit_rmse[reference][:, sl].mean()),
                    rmse=float(ae.mean()),
                    ref_rmse=float(be.mean()),
                    r=float(ar.mean()),
                    ref_r=float(br.mean()),
                    delta_rmse=float((ae - be).mean()),
                    delta_rmse_lo=elo,
                    delta_rmse_hi=ehi,
                    delta_r=float((ar - br).mean()),
                    delta_r_lo=rlo,
                    delta_r_hi=rhi,
                    family_lo=flo,
                    family_hi=fhi,
                    change_rms=float(change[:, sl].mean()),
                    leave_one_min=float(omitted_delta.min()),
                    leave_one_max=float(omitted_delta.max()),
                    cell_wins=int((ew & rw).sum()),
                    rmse_cell_wins=int(ew.sum()),
                )
            )
    return rows


def calculate(fit, val, draws=10000):
    validate_arrays(val, "val")
    beta, diagnostics = fit_coefficients(fit)
    check_beta(fit, beta)
    indices = geo.bootstrap_indices(draws)
    out = {name: [] for name in TABLES}
    for w, width in enumerate(WIDTHS):
        for m, model in enumerate(MODELS):
            # Score the archived coefficients after their independent SVD verification.
            fitted, forecast = (predictions(a["x"][w, m], fit["beta"][w, m]) for a in (fit, val))
            diagnostics[w, m]["z_added_rms"] = added_rms(fit["x"][w, m], fit["beta"][w, m])
            out["west"].extend(
                score_rows(width, model, fitted, forecast, fit["truth"], val["truth"], indices)
            )
            out["west_design"].extend(design_rows(width, model, diagnostics[w, m]))
    same({name: len(rows) for name, rows in out.items()}, TABLES, "western table coverage differs")
    return out


def close_inputs(root, previous, data, inputs, fit_sha, code):
    same(input_seals(root, previous, data), inputs, "main experiment seals changed")
    need(inner.seal(root, "west_fit")[1] == fit_sha, "western fit seal changed")
    same(code_hashes(), code, "western checker code changed")


def run_fit(root, previous, data, workers):
    need(
        not any(
            (root / name).exists() or (root / name).is_symlink()
            for name in ("west_val.npz", "west.json", "west.csv", "west_design.csv", "west_review.json")
        ),
        "western assessment already started",
    )
    code, inputs = code_hashes(), input_seals(root, previous, data)
    doc, sha, fit = read_fit(root, inputs)
    maximum = replay.replay(root, previous, data, workers, "fit", {k: fit[k] for k in ("x", "truth")})
    need(
        type(maximum) in (int, float) and 0 <= maximum <= replay.TOL,
        "western fit replay tolerance exceeded",
    )
    beta, _ = fit_coefficients(fit)
    difference, fitted = check_beta(fit, beta)
    close_inputs(root, previous, data, inputs, sha, code)
    for name, digest in doc["sources"].items():
        audit.signed(REPO / name, digest)
    audit.signed(root / "west_fit.npz", doc["fit"])
    review = dict(
        version=1, west_fit=sha, code=code, max_abs=maximum, max_beta_scaled=difference, max_fitted=fitted
    )
    digest = rank.old.write_seal(root, "west_fit_review", review)
    print(
        f"west fit PASS max_abs={maximum:.9g} max_beta_scaled={difference:.9g} "
        f"max_fitted={fitted:.9g} review_sha256={digest}",
        flush=True,
    )
    return digest


def run_score(root, previous, data, workers):
    code, inputs = code_hashes(), input_seals(root, previous, data)
    fdoc, sha, fit = read_fit(root, inputs)
    f_review = read_fit_review(root, sha, code)
    doc, west_sha, val, payloads = read_score(root, sha, f_review)
    maximum = replay.replay(root, previous, data, workers, "val", val)
    need(
        type(maximum) in (int, float) and 0 <= maximum <= replay.TOL,
        "western validation replay tolerance exceeded",
    )
    tables = calculate(fit, val)
    for name, rows in tables.items():
        geo.check_table(payloads[name], rows, name)
    close_inputs(root, previous, data, inputs, sha, code)
    need(read_fit_review(root, sha, code) == f_review, "western fit review changed")
    need(inner.seal(root, "west")[1] == west_sha, "western score seal changed")
    for name, digest in fdoc["sources"].items():
        audit.signed(REPO / name, digest)
    audit.signed(root / "west_fit.npz", fdoc["fit"])
    for name, key in (("west_val.npz", "val"), ("west.csv", "table"), ("west_design.csv", "design")):
        audit.signed(root / name, doc[key])
    review = dict(
        version=1,
        west=west_sha,
        code=code,
        max_abs=maximum,
        rows=TABLES["west"],
        design=TABLES["west_design"],
        draws=10000,
    )
    digest = rank.old.write_seal(root, "west_review", review)
    print(f"west score PASS max_abs={maximum:.9g} review_sha256={digest}", flush=True)
    return digest


def main(argv=None):
    from scripts.cell_batch import resources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    for name in ("root", "previous", "data"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args(argv)
    try:
        resources(args.workers, os.environ)
        (run_fit if args.stage == "fit" else run_score)(args.root, args.previous, args.data, args.workers)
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
        print(f"west review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
