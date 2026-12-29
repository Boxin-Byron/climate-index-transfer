"""Use the same held-member networks for two SODA periods and source window pairs."""

import argparse
import io
import itertools
from pathlib import Path
import numpy as np
import torch

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, grid, report as csv
from ocean_shift import experiment as ex, predict, profile, report, uncertainty

LEADS = (13, 18, 23)
SOURCES = ("ocean_shift/analogs.py", *uncertainty.SOURCES)


def forecast(root, previous, reference, data, truth):
    control, index, prior, _ = predict.frozen(root, previous, reference)
    archive = cells.load_verified_archive(data, prior.doc, "SODA")
    mask = grid.compile_grid(torch.from_numpy(archive.wet))
    p = np.full((3, 4, 5, 38, 12, 3), np.nan)
    for s, l in itertools.product(geo.SEASONS, LEADS):
        col = LEADS.index(l)
        key0 = cells.CellKey("A", l, s, 42)
        windows = [cells.extract_cell(archive, tuple(geo.SPLITS[k]), key0) for _, k in profile.PERIODS[1:]]
        x = torch.cat([v.x for v in windows])
        require(
            np.array_equal(torch.cat([v.y for v in windows]).numpy(), truth[50:, s - 1, l - 2]),
            "Mismatched SODA window",
        )
        for m, seed in itertools.product(geo.MODELS, geo.SEEDS):
            key = cells.CellKey(m, l, s, seed)
            rec = ex.receipt(
                root, "members", key, control["design"], index["members/" + geo.identifier(key)]
            )[0]
            net = ex.instantiate(key)
            require(ex.rank.signature(net) == rec["initial"], "Unexpected initialization")
            for j, arm in enumerate(ex.ARMS):
                path = ex.path_for(root, "members", key) / (arm + "1.pt")
                ex.prediction_state(net, path, rec["files"][path.name])
                p[geo.MODELS.index(m), j, geo.SEEDS.index(seed), :, s - 1, col] = predict.batch(
                    net, x, mask, "S" in arm
                )
        if l == 23:
            print("Replayed season", s, flush=True)
    require(np.isfinite(p).all(), "Incomplete 18-member SODA replay")
    return p


def differences(values, source):
    data = values.reshape(len(values), -1)
    if not source:
        require(len(data) == 38, "Expected both SODA periods")
        return data[15:].mean(0) - data[:15].mean(0)
    require(len(data) == 139, "Invalid source member")
    return np.stack([data[t + 20 : t + 43].mean(0) - data[t : t + 15].mean(0) for t in range(97)])


def tables(main, p):
    y = np.take(main["truth"][50:], [l - 2 for l in LEADS], axis=-1)
    require(ex.PROBE[3:] == LEADS and geo.PRE[0] == 1, "Changed probe schedule")
    dy = differences(y, False)
    for i, m in enumerate(geo.MODELS):
        for j, a in enumerate(ex.ARMS):
            target = uncertainty.changes(differences(p[i, j].mean(0), False), dy)
            for member in ex.HELD:
                x = main["member_pred"][i, j, :, 0, member, :, :, 3:].mean(0)
                obs = main["member_truth"][member, :, :, 3:]
                dist = uncertainty.changes(differences(x, True), differences(obs, True))
                for name, v in dist.items():
                    require(np.isfinite(v).all() and np.isfinite(target[name]), "Nonfinite comparison")
                    lo, med, hi = np.quantile(v, [0.05, 0.5, 0.95])
                    yield dict(
                        model=m,
                        arm=a,
                        member=member + 1,
                        metric=name,
                        n_windows=len(v),
                        minimum=v.min(),
                        q05=lo,
                        median=med,
                        q95=hi,
                        maximum=v.max(),
                        soda=target[name],
                    )


def run(root, previous, reference, data):
    ex.rank.original.configure()
    code = geo.hashes(SOURCES)
    ticket = uncertainty.reviewed(root)
    main, inputs = report.collect(root, previous, reference)
    require(inputs == ticket[1], "Member forecasts changed")
    pred = forecast(root, previous, reference, data, main["truth"])
    rows = list(tables(main, pred))
    require(
        len(rows) == 144
        and uncertainty.reviewed(root) == ticket
        and geo.hashes(SOURCES) == code
        and report.verified(root, previous, reference)[3] == inputs,
        "Changed window-pair inputs",
    )
    f = io.BytesIO()
    np.savez(f, forecast=pred)
    archive = root / "analogs.npz"
    path = root / "analogs.csv"
    base.keep_or_publish(archive, f.getvalue())
    base.keep_or_publish(path, csv.csv_bytes(rows))
    return base.seal(
        root,
        "analogs",
        dict(
            version=1,
            score_review=ticket[0],
            code=code,
            archive=base.digest(archive),
            files={path.name: base.digest(path)},
            rows=len(rows),
            states=2160,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print("Member transfer", run(args.root, args.previous, args.reference, args.data))
