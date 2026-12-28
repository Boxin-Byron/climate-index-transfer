"""Verify the two development archives and publish only aggregate scores."""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

from ocean_cell import contract as base, training as t
from ocean_cell.contract import require
from ocean_geo import assess as a, attribution as p, branch_stats as bs, contract as c, skill

# The reference is the published grid of third-round *development* forecasts.
REFERENCE = "d0db073f8189f6f30c6471e3151cc38f00eb4c8e120cb75c510ccb86802e758c"
CHECKER = "validation/replay_geo_outer.py"
SOURCES = ("ocean_geo/report.py", "ocean_geo/skill.py", "ocean_geo/branch_stats.py")
N = 3960


def verify_review(root, meta, fh):
    closing, oh = base.read_seal(root, "forecasts")
    expected = dict(
        version=1,
        freeze=fh,
        control=meta,
        paths=list(p.PATHS),
        shifts=list(p.SHIFTS),
        thermal=list(p.THERMAL),
        projection_ridge=p.PROJECTION_RIDGE,
        heat=p.HEAT,
    )
    require(
        all(base.encode(closing.get(k)) == base.encode(v) for k, v in expected.items()),
        "Incorrect outer assessment settings",
    )
    index = closing["outer"]
    require(
        set(index) == {base.key(*task) for task in base.tasks()}
        and all(base.valid_hash(x) for x in index.values()),
        "Missing development forecasts",
    )
    review, rh = base.read_seal(root, "outer_review")
    recorded = dict(
        version=1,
        protocol_sha256=meta["protocol"],
        selection_sha256=meta["selection"],
        inner_review_sha256=meta["inner_review"],
        freeze_sha256=fh,
        forecasts_sha256=oh,
        checker_sha256=base.digest(base.REPO / CHECKER),
        checker_code=c.hashes(
            (
                CHECKER,
                "validation/replay_geo_inner.py",
                "validation/replay_cell.py",
                "validation/replay_memory.py",
            )
        ),
        parts=4,
        part_sha256={f"p{j}": base.read_seal(root / "review", f"p{j}")[1] for j in range(4)},
        cells=N,
        states=N,
        fit_predictions=N * 70,
        source_predictions=N * 23,
        forecasts=N * 23,
        persistence=N * 23,
        projection_ss=N * 4,
        intervention_predictions=N * 23 * 32,
        thermal_predictions=N * 23 * 4,
    )
    by_field = review["max_abs_by_field"]
    expected_fields = set(a.FORECAST_SHAPES) | {"fit_" + k for k in a.HEAD_SHAPES}
    expected_fields.update(f"interventions.{k}.{lag:+d}" for k in p.PATHS for lag in p.SHIFTS)
    expected_fields.update(f"thermal.{k}" for k in p.THERMAL)
    expected_fields.update(
        f"projection_ss.{k}.{v}" for k in ("local", "second") for v in ("residual", "reference")
    )
    require(
        set(by_field) == expected_fields
        and by_field["truth"] == by_field["fit_truth"] == 0
        and all(math.isfinite(v) and v >= 0 for v in by_field.values())
        and review["max_abs"] == max(v for k, v in by_field.items() if not k.startswith("projection_ss")),
        "Invalid replay maxima",
    )
    require(
        all(review.get(k) == v for k, v in recorded.items())
        and 0 <= review["max_abs"] <= 1e-4
        and 0 <= review["max_projection_rel"] <= 1e-6,
        "Independent review incomplete",
    )
    return index, oh, rh


def reference(previous):
    doc, ph = base.read_protocol(previous)
    selection, sh = base.read_selection(previous, ph)
    require(
        sh == REFERENCE
        and selection["primary"] == "C"
        and doc["splits"]["fit"] == c.SPLITS["outer_fit"]
        and doc["splits"]["validation"] == c.SPLITS["outer_val"]
        and all(rec == dict(pre_epoch=1, ft_epoch=0) for rec in selection["chosen"].values())
        and doc["config"]["pre_epochs"][0] == 1
        and doc["config"]["ft_epochs"][0] == 0,
        "Not the registered third-round validation forecasts",
    )
    return doc, selection


def old_prediction(previous, orig, selection, key, truth):
    path = base.cell_dir(previous, "develop", key.model, key.lead, key.season, key.seed)
    done, _ = base.read_record(path / "done.json", selection["development"][c.identifier(key)])
    require(
        done["stage"] == "develop"
        and all(done[k] == getattr(key, k) for k in ("model", "lead", "season", "seed")),
        "Reference cell changed",
    )
    block = base.dev_arrays(path / "dev.npz", done["artifacts"]["dev.npz"], orig["config"])
    require(np.array_equal(block["truth"], truth), "Mismatched reference years or seasons")
    return block["pred"][0, 0]


def initialize():
    shape = (3, 5)
    cube = (12, 22)
    data = {
        k: np.full(shape + v + cube, np.nan)
        for k, v in a.FORECAST_SHAPES.items()
        if k not in ("features", "persistence", "truth")
    }
    data.update(
        previous=np.full(shape + (23,) + cube, np.nan),
        fit_pred=np.full(shape + (70,) + cube, np.nan),
        fit_truth=np.full((70,) + cube, np.nan),
        truth=np.full((23,) + cube, np.nan),
        persistence=np.full((23,) + cube, np.nan),
    )
    return data


def collect(root, previous):
    require(not previous.is_symlink() and root.resolve() != previous.resolve(), "Unexpected reference path")
    doc, selection, meta = a.signed_inner(root)
    freeze, fh = a.read_freeze(root, meta)
    index, oh, rh = verify_review(root, meta, fh)
    orig, old = reference(previous)
    require(orig["archives"] == doc["archives"], "Reference source archive differs")
    arrays = initialize()
    for task in base.tasks():
        key = t.CellKey(*task)
        tag = c.identifier(key)
        info = freeze["heads"][tag]
        require(
            info["origin"] == selection["development"][tag]
            and all(info[k] == v for k, v in a.schedule(selection, key).items()),
            "Unregistered setting",
        )
        forecast, _ = a.read_result(root, key, fh, info, index[tag])
        head = c.read_arrays(c.cell(root, "refit", key) / "head.npz", info["head"], a.HEAD_SHAPES)
        ref = old_prediction(previous, orig, old, key, forecast["truth"])
        i, j = c.MODELS.index(key.model), c.SEEDS.index(key.seed)
        coords = (key.season - 1, key.lead - 2)
        for k, v in (
            ("truth", forecast["truth"]),
            ("persistence", forecast["persistence"]),
            ("fit_truth", head["truth"]),
        ):
            slot = arrays[k][(slice(None),) + coords]
            if i == 0 and j == 0:
                slot[:] = v
            require(np.array_equal(slot, v), "Member target or persistence disagreement")
        for k, v in {**forecast, "previous": ref, "fit_pred": head["fit_pred"]}.items():
            if k not in ("truth", "features", "persistence"):
                arrays[k][(i, j, Ellipsis) + coords] = v
    require(all(np.isfinite(z).all() for z in arrays.values()), "Incomplete prediction cube")
    for k in ("truth", "fit_truth"):
        require(
            np.array_equal(arrays[k], np.broadcast_to(arrays[k][:, :, :1], arrays[k].shape)),
            "Truth varies by lead",
        )
    return arrays, dict(
        protocol=meta["protocol"],
        selection=meta["selection"],
        inner_review=meta["inner_review"],
        freeze=fh,
        forecasts=oh,
        outer_review=rh,
        previous_selection=REFERENCE,
    )


def signal_tables(arrays):
    """Physical sensitivities and held-period error of the cross-branch projections."""
    thermal, projection = [], []
    for i, name in enumerate(c.MODELS):
        probes = arrays["thermal"][i]
        for j, pattern in enumerate(("heat", "tilt")):
            raw = (probes[:, 2 * j] - probes[:, 2 * j + 1]) / (2 * p.HEAT)
            # [member,year,season,lead]. Aggregate members before absolute response.
            gain = raw.mean(axis=0)
            mean = gain.mean(axis=0)
            seed = raw.mean(axis=1)
            unanimous = (seed > 0).all(axis=0) | (seed < 0).all(axis=0)
            groups = [("lead", str(l), l, l) for l in c.LEADS]
            groups.extend(("band", f"{lo}-{hi}", lo, hi) for lo, hi in bs.BANDS)
            for axis, band, lo, hi in groups:
                sl = np.s_[:, lo - 2 : hi - 1]
                g = mean[sl]
                thermal.append(
                    dict(
                        model=name,
                        pattern=pattern,
                        scope=axis,
                        group=band,
                        n_cells=g.size,
                        gain=float(g.mean()),
                        mean_abs_gain=float(np.abs(gain[:, :, lo - 2 : hi - 1]).mean()),
                        rms_gain=float(np.sqrt((gain[:, :, lo - 2 : hi - 1] ** 2).mean(axis=0)).mean()),
                        positive_cells=int(np.count_nonzero(g > 0)),
                        unanimous_cells=int(unanimous[sl].sum()),
                    )
                )
        for j, path in enumerate(bs.PATHS[:2]):
            sse, baseline = arrays["projection_ss"][i, :, j].transpose(1, 0, 2, 3)
            quality = 1 - np.divide(sse, baseline, out=np.full_like(sse, np.nan), where=baseline > 0)
            for lo, hi in bs.BANDS:
                sel = np.s_[:, :, lo - 2 : hi - 1]
                q = quality[sel]
                projection.append(
                    dict(
                        model=name,
                        path=path,
                        band=f"{lo}-{hi}",
                        n_cells=q.shape[1] * q.shape[2],
                        n_seeds=len(c.SEEDS),
                        relative_skill=float(np.mean(q)),
                        positive=int(np.count_nonzero(q > 0)),
                        n_undefined=int(np.count_nonzero(~np.isfinite(q))),
                        total=q.size,
                    )
                )
    return dict(thermal=thermal, projection=projection)


def agreement(arrays):
    """Compare forecast patterns and errors without treating cells as independent."""
    from itertools import combinations

    out = []
    for label in ("forecast", "previous"):
        ensemble = arrays[label].mean(axis=1)
        y = arrays["truth"]
        for i, j in combinations(range(3), 2):
            x, z = ensemble[i], ensemble[j]
            stats = dict(
                forecast_r=bs._correlation(x, z),
                error_r=bs._correlation(x - y, z - y),
                difference_rms=np.sqrt(((x - z) ** 2).mean(axis=0)),
            )
            for lo, hi in bs.BANDS:
                sel = np.s_[:, lo - 2 : hi - 1]
                row = dict(
                    period=label,
                    model=c.MODELS[i],
                    reference=c.MODELS[j],
                    band=f"{lo}-{hi}",
                    n_cells=12 * (hi - lo + 1),
                )
                for k, v in stats.items():
                    row[k] = float(v[sel].mean())
                    row[k + "_undefined"] = int(np.count_nonzero(~np.isfinite(v[sel])))
                out.append(row)
    return out


def extremes(arrays):
    """Descriptive amplitude in strong warm and cold targets, without event-based tuning."""
    truth = arrays["truth"]
    fitted = arrays["fit_truth"]
    y0 = truth[:, :, :1]
    mu = fitted[:, :, :1].mean(axis=0, keepdims=True)
    sd = (fitted[:, :, :1] - fitted[0:1, :, :1]).std(axis=0, keepdims=True)
    rows = []
    for state, sign in (("warm", 1), ("cold", -1)):
        keep = (sd > 0) & (sign * (y0 - mu) >= 1.5 * sd)
        counts = keep.sum(axis=0)
        valid = counts[:, 0] > 0
        for lo, hi in bs.BANDS:
            span = slice(lo - 2, hi - 1)
            for label in ("forecast", "previous"):
                for i, name in enumerate(c.MODELS):
                    prediction = arrays[label][i].mean(0)[..., span]

                    def avg(values):
                        total = np.where(keep, values, 0.0).sum(axis=0)
                        return float((total[valid] / counts[valid]).mean()) if valid.any() else float("nan")

                    observed = avg(sign * (y0 - mu))
                    predicted = avg(sign * (prediction - mu))
                    rows.append(
                        dict(
                            model=name if label == "forecast" else name + "_previous",
                            band=f"{lo}-{hi}",
                            state=state,
                            n_target_windows=int(keep.sum()),
                            seasons_present=int(valid.sum()),
                            n_undefined_seasons=int((sd <= 0).sum()),
                            n_cells=int(valid.sum()) * (hi - lo + 1),
                            observed_amplitude=observed,
                            forecast_amplitude=predicted,
                            amplitude_ratio=predicted / observed if observed > 0 else np.nan,
                            signed_bias=avg(prediction - y0),
                            mae=avg(abs(prediction - y0)),
                        )
                    )
    return rows


def csv_bytes(rows):
    require(bool(rows), "Empty score table")
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        require(row.keys() == rows[0].keys(), "Inconsistent fields")
        w.writerow(
            {
                k: "" if isinstance(v, (float, np.floating)) and not math.isfinite(v) else v
                for k, v in row.items()
            }
        )
    result = stream.getvalue().encode("utf-8")
    require(len(result) < 2 * 1024 * 1024, "Oversized public table")
    return result


def calculate(arrays, draws=10000):
    require(
        (bs.PATHS, bs.SHIFTS, bs.MODELS, bs.SEEDS) == (p.PATHS, p.SHIFTS, c.MODELS, c.SEEDS),
        "Misaligned interventions",
    )
    out = skill.tables(arrays, draws)
    out.update(bs.tables(arrays, draws))
    out.update(signal_tables(arrays))
    out["agreement"] = agreement(arrays)
    out["extremes"] = extremes(arrays)
    return out


def run(root, previous):
    target = root / "scores"
    require(not target.is_symlink() and not (root / "report.sha256").exists(), "Output is already signed")
    hashes = c.hashes(SOURCES)
    arrays, inputs = collect(root, previous)
    tables = calculate(arrays)
    current = a.signed_inner(root)[2]
    require(
        c.hashes(SOURCES) == hashes
        and all(current[k] == inputs[k] for k in ("selection", "inner_review", "protocol"))
        and a.read_freeze(root, current)[1] == inputs["freeze"]
        and base.read_seal(root, "forecasts")[1] == inputs["forecasts"]
        and base.read_seal(root, "outer_review")[1] == inputs["outer_review"]
        and base.read_seal(previous, "selection")[1] == REFERENCE,
        "Signed sources changed",
    )
    sizes = {}
    files = {}
    for name, rows in tables.items():
        filename = name + ".csv"
        base.keep_or_publish(target / filename, csv_bytes(rows))
        print(name, len(rows), flush=True)
        sizes[name] = len(rows)
        files[filename] = base.digest(target / filename)
    require(set(z.name for z in target.iterdir()) == set(files), "Extra tables in score directory")
    data = dict(version=1, inputs=inputs, sources=hashes, rows=sizes, files=files)
    return base.seal(root, "report", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    print("Scored", run(args.root, args.previous))


if __name__ == "__main__":
    main()
