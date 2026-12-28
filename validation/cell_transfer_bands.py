"""Paired SODA development transfer effects and lead-band interactions.

All scores use equal cell weights after averaging the five member forecasts.
Short minus long is a difference between the changes of two band means.
Percentile intervals resample the same circular three-year blocks throughout;
an undefined correlation in any constituent cell makes its band undefined.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ocean_cell import contract as c
from validation.cell_dev_errors import encode, signed_table
from validation.replay_memory_members import stats

PAIRS = (((1, 12), (1, 0)), ((4, 24), (4, 0)), ((4, 24), (1, 0)))
BANDS = ((2, 6), (7, 12), (13, 23), (2, 23))
BAND_NAMES = tuple(f"{lo}-{hi}" for lo, hi in BANDS) + ("short-long",)
N_CELLS = (60, 72, 132, 264, 192)
METRICS = ("r", "rmse")
DRAW_COUNT = 10000
BLOCK_YEARS = 3
BOOTSTRAP_SEED = 20261228


def circular_indices(years, draws):
    starts = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, years, size=(draws, (years + BLOCK_YEARS - 1) // BLOCK_YEARS)
    )
    return ((starts[:, :, None] + np.arange(BLOCK_YEARS)) % years).reshape(draws, -1)[:, :years]


def band_means(values):
    means = [values[..., lo - 2 : hi - 1].mean(axis=(-2, -1)) for lo, hi in BANDS]
    return np.stack([*means, means[0] - means[2]], axis=-1)


def band_scores(pred, truth, axis=0):
    """Score cellwise over years, then retain both metrics and all five bands."""
    return np.stack([band_means(values) for values in stats(pred, truth, axis=axis)], axis=-2)


def snapshot_scores(members, truth, indices, batch=128):
    """Compute full, bootstrap, and paired leave-one-member-out scores once."""
    members = np.asarray(members, dtype=np.float64)
    c.require(
        members.shape == (len(c.SEEDS), *truth.shape) and np.isfinite(members).all(),
        "Invalid member forecasts",
    )
    forecast = members.mean(axis=0)
    point = band_scores(forecast, truth)
    resampled = np.empty((len(indices), *point.shape), dtype=np.float64)
    for start in range(0, len(indices), batch):
        idx = indices[start : start + batch]
        resampled[start : start + len(idx)] = band_scores(forecast[idx], truth[idx], axis=1)
    loo = np.stack(
        [band_scores(np.delete(members, i, axis=0).mean(axis=0), truth) for i in range(len(c.SEEDS))]
    )
    return point, resampled, loo


def interval(values):
    finite = values[np.isfinite(values)]
    bounds = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
    return float(bounds[0]), float(bounds[1]), int(len(values) - len(finite))


def loo_range(values):
    finite = values[np.isfinite(values)]
    bounds = (finite.min(), finite.max()) if len(finite) else (np.nan, np.nan)
    return float(bounds[0]), float(bounds[1]), int(len(values) - len(finite))


def effects(settings, truth, draws=DRAW_COUNT):
    truth = np.asarray(truth, dtype=np.float64)
    c.require(truth.shape == (23, 12, 22) and np.isfinite(truth).all(), "Invalid validation targets")
    c.require(type(draws) is int and draws > 0, "Expected positive draw count")
    indices = circular_indices(len(truth), draws)
    rows = []
    checkpoints = sorted({checkpoint for pair in PAIRS for checkpoint in pair})
    for model in c.MODELS:
        # Reuse the cached scores when a checkpoint appears in more than one pair.
        scores = {key: snapshot_scores(settings[(model, *key)][0], truth, indices) for key in checkpoints}
        for finish, start in PAIRS:
            point, sampled, loo = [a - b for a, b in zip(scores[finish], scores[start])]
            for j, band in enumerate(BAND_NAMES):
                row = dict(
                    model=model,
                    pre_epoch=finish[0],
                    ft_epoch=finish[1],
                    ref_pre=start[0],
                    ref_ft=start[1],
                    band=band,
                    n_cells=N_CELLS[j],
                    n_years=len(truth),
                    n_seeds=len(c.SEEDS),
                    draws=draws,
                    block_years=BLOCK_YEARS,
                    bootstrap_seed=BOOTSTRAP_SEED,
                )
                for k, metric in enumerate(METRICS):
                    row["delta_" + metric] = float(point[k, j])
                    lo, hi, undefined = interval(sampled[:, k, j])
                    row[metric + "_lo"], row[metric + "_hi"], row[metric + "_undefined"] = lo, hi, undefined
                    lo, hi, undefined = loo_range(loo[:, k, j])
                    row[metric + "_loo_min"], row[metric + "_loo_max"], row[metric + "_loo_undefined"] = (
                        lo,
                        hi,
                        undefined,
                    )
                rows.append(row)
    return rows


def run(root, out):
    root, out = Path(root), Path(out)
    c.require(out == root / "transfer_audit" and not out.is_symlink(), "Expected transfer_audit directory")
    sources = (
        Path(__file__),
        c.REPO / "validation/cell_dev_errors.py",
        c.REPO / "validation/replay_memory_members.py",
    )
    hashes = [c.digest(p) for p in sources]
    doc, ph = c.read_protocol(root)
    settings, truth, sh = signed_table(root, doc, ph)
    rows = effects(settings, truth)
    c.require(
        c.read_protocol(root)[1] == ph
        and c.read_selection(root, ph)[1] == sh
        and hashes == [c.digest(p) for p in sources],
        "Inputs changed during analysis",
    )
    for row in rows:
        row.update(protocol_sha256=ph, selection_sha256=sh)
    c.keep_or_publish(out / "effects.csv", encode(rows))
    print("Transfer band audit PASS", len(rows), "rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)


if __name__ == "__main__":
    main()
