"""Summarize audited training inputs once per matched lead, season and seed."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from ocean_cell import contract as base, training as t
from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, contract as g, report, skill
from ocean_shift import experiment as ex, predict


def samples(root, group, dh, index):
    leads = g.LEADS if group == "main" else ex.PROBE
    for lead, season, seed in itertools.product(leads, g.SEASONS, g.SEEDS):
        paired = []
        for model in g.MODELS:
            key = t.CellKey(model, lead, season, seed)
            sha = index[group + "/" + g.identifier(key)]
            rec, _, z = ex.receipt(root, group, key, dh, sha)
            paired.append((rec["draws"], z))
        h, a = paired[0]
        require(
            all(
                h == sig and all(np.array_equal(a[k], z[k]) for k in ("active", "input_rms"))
                for sig, z in paired[1:]
            ),
            "Different perturbations across architectures",
        )
        yield lead, a["active"], a["input_rms"]


def rows(group, records):
    out = []
    for band in bs.BANDS:
        chosen = [(a, r) for l, a, r in records if band[0] <= l <= band[1]]
        require(bool(chosen), "Missing lead band")
        n = len(chosen) * ex.n_examples(group)
        counts = np.sum([z[0] for z in chosen], axis=0)
        rms = np.sqrt(np.mean([z[1] ** 2 for z in chosen], axis=0))
        require(
            not rms[:, :, 0].any() and (counts >= 0).all() and (counts <= n).all(),
            "Invalid protected region",
        )
        for i, number in enumerate(counts):
            out.append(
                dict(
                    group=group,
                    band=skill._band_name(band),
                    epoch=i + 1,
                    tasks=len(chosen),
                    samples=n,
                    active=int(number),
                    fraction=float(number / n),
                    **{
                        c + "_" + name: float(rms[i, j, k])
                        for j, c in enumerate(("sst", "t300"))
                        for k, name in enumerate(("equator", "flanks", "outside"))
                    },
                )
            )
    return out


def run(root, previous, reference):
    path = root / "exposure.csv"
    code = base.digest(Path(__file__))
    control, index, _, _ = predict.frozen(root, previous, reference)
    table = []
    for group in ex.SETS:
        data = list(samples(root, group, control["design"], index))
        require(len(data) * 3 == len(list(ex.runs(group))), "Unexpected number of paired inputs")
        table.extend(rows(group, data))
    require(
        len(table) == 32
        and predict.frozen(root, previous, reference)[0] == control
        and code == base.digest(Path(__file__)),
        "Training inputs changed",
    )
    base.keep_or_publish(path, report.csv_bytes(table))
    return base.seal(
        root,
        "exposure",
        dict(
            version=1, fit_review=control["fit_review"], code=code, rows=len(table), csv=base.digest(path)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    print("Training exposure", run(args.root, args.previous, args.reference))
