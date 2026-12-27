"""Descriptive same-cell cold/warm heat-memory sensitivity across GODAS and SODA.

Use the frozen second-round forecasts and only target-first-month/lead cells
with cold and warm pairs in BOTH archives. Rebuild that intersection on each
independent three-year circular block bootstrap of the two target-year series.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from ocean_memory import select
from scripts import ocean_state_pairs as pairs


GODAS_YEARS, SODA_YEARS = 34, 98
GODAS_SEED, SODA_SEED = 20261226, 20261227
N_DRAWS, BATCH_SIZE = 10000, 128
LEAD_SLICE = slice(11, 22)  # L13..23 in the existing L2..23 cubes
N_CELLS = 12 * 11
MODELS = ("Ham", "B", "C", "D2")
STATES = ("cold", "warm", "cold_minus_warm")


def pair_matrix(s0, h, truth, forecasts):
    """Sparse sufficient statistics [cell/state/quantity, unordered year pair]."""
    fields = {"S0": s0, "H": h, "truth": truth, **forecasts}
    years = len(s0)
    select.require(years >= 2, "Insufficient target years")
    shape = (years, 12, 22)
    cubes = [
        pairs._validate_cube(x, shape, key)[:, :, LEAD_SLICE].reshape(years, N_CELLS)
        for key, x in fields.items()
    ]
    values = np.stack(cubes, axis=-1)
    ii, jj = np.triu_indices(years, k=1)
    n_stats = 1 + len(fields)  # count followed by pair differences
    rows, cols, data = [], [], []
    for cell in range(N_CELLS):
        x = values[:, cell, :]
        warm, cold, hi, lo = pairs._qualify_cell_pairs(x[:, 0], x[:, 1], ii, jj)
        for state, mask in enumerate((cold, warm)):
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            delta = x[hi[ids]] - x[lo[ids]]
            select.require(np.isfinite(delta).all(), "Non-finite pair difference")
            stats = np.column_stack((np.ones(len(ids)), delta)).T
            base = (cell * 2 + state) * n_stats
            rows.append(np.repeat(base + np.arange(n_stats), len(ids)))
            cols.append(np.tile(ids, n_stats))
            data.append(stats.ravel())
    matrix_shape = (N_CELLS * 2 * n_stats, len(ii))
    matrix = (
        sparse.csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=matrix_shape
        )
        if rows
        else sparse.csr_matrix(matrix_shape)
    )
    return matrix, ii, jj


def year_weights(years, draws, seed):
    indices = pairs.make_block_bootstrap_indices(years, draws, block_length=3, seed=seed)
    weights = np.zeros((draws + 1, years), dtype=np.int64)
    weights[0] = 1  # point estimate
    np.add.at(weights[1:], (np.arange(draws)[:, None], indices), 1)
    return weights


def cell_means(pair_data, weights):
    matrix, ii, jj = pair_data
    pair_weights = weights[:, ii] * weights[:, jj]
    sums = (matrix @ pair_weights.T).T.reshape(len(weights), N_CELLS, 2, -1)
    select.require(np.isfinite(sums).all(), "Non-finite weighted pair sums")
    counts = sums[..., :1]
    values = sums[..., 1:]
    means = np.full_like(values, np.nan)
    np.divide(values, counts, out=means, where=counts > 0)
    return means, (counts[..., 0] > 0).all(axis=-1)


def aggregate(means, common):
    """Equal weight per cell; normalize within each cell/state before pooling."""
    result = []
    denominator = common.sum(axis=1)[:, None, None]
    mask = common[:, :, None, None]
    heat = means[..., 1:2]
    scaled = np.full_like(means[..., 2:], np.nan)
    np.divide(means[..., 2:], heat, out=scaled, where=heat > 0)
    for cells in (means, scaled):
        sums = np.where(mask, cells, 0.0).sum(axis=1)
        pooled = np.full_like(sums, np.nan)
        np.divide(sums, denominator, out=pooled, where=denominator > 0)
        result.append(pooled)
    return result


def calculate(godas, soda, forecasts, draws=N_DRAWS, batch_size=BATCH_SIZE):
    """Return only summary rows; input archives are (S0, H, truth) cubes."""
    select.require(set(forecasts) == set(MODELS), "Unexpected forecast ensemble keys")
    select.require(draws > 0 and batch_size > 0, "Positive draw and batch sizes required")
    years_g, years_s = len(godas[0]), len(soda[0])
    pdata_g = pair_matrix(*godas, {name: forecasts[name] for name in MODELS})
    pdata_s = pair_matrix(*soda, {})
    weights_g = year_weights(years_g, draws, GODAS_SEED)
    weights_s = year_weights(years_s, draws, SODA_SEED)
    metrics, cell_counts = {}, []
    for start in range(0, draws + 1, batch_size):
        section = slice(start, start + batch_size)
        gm, gvalid = cell_means(pdata_g, weights_g[section])
        sm, svalid = cell_means(pdata_s, weights_s[section])
        common = gvalid & svalid
        cell_counts.extend(common.sum(axis=1))
        ga, sa = aggregate(gm, common), aggregate(sm, common)

        def record(quantity, scale, value):
            metrics.setdefault((quantity, scale), []).append(value)

        for i, name in enumerate(("S0", "H")):
            record(f"GODAS.{name}", "raw", ga[0][..., i])
            record(f"SODA.{name}", "raw", sa[0][..., i])
        for g, s, scale, offset in zip(ga, sa, ("raw", "per_h"), (2, 0)):
            gobs, sobs = g[..., offset], s[..., offset]
            record("GODAS", scale, gobs)
            record("SODA", scale, sobs)
            record("GODAS-SODA", scale, gobs - sobs)
            for i, name in enumerate(MODELS, start=1):
                pred = g[..., offset + i]
                record(name, scale, pred)
                if name in ("B", "D2"):
                    record(f"{name}-GODAS", scale, pred - gobs)

    counts = np.asarray(cell_counts, dtype=int)
    low, median, high = np.percentile(counts[1:], [2.5, 50, 97.5])
    coverage = dict(
        godas_years=years_g,
        soda_years=years_s,
        n_cells_total=N_CELLS,
        point_common_cells=int(counts[0]),
        boot_n_total=draws,
        boot_no_common_cells=int(np.sum(counts[1:] == 0)),
        boot_common_cells_min=int(counts[1:].min()),
        boot_common_cells_p025=float(low),
        boot_common_cells_p50=float(median),
        boot_common_cells_p975=float(high),
        boot_common_cells_max=int(counts[1:].max()),
    )
    rows = []
    for (quantity, scale), parts in metrics.items():
        both = np.concatenate(parts, axis=0)
        for state, series in zip(STATES, (both[:, 0], both[:, 1], both[:, 0] - both[:, 1])):
            select.require(np.array_equal(np.isfinite(series), counts > 0), "Invalid aggregate")
            valid = series[1:][counts[1:] > 0]
            interval = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
            rows.append(
                dict(
                    quantity=quantity,
                    scale=scale,
                    state=state,
                    band="13-23",
                    point=float(series[0]) if counts[0] else None,
                    boot_p025=float(interval[0]) if len(valid) else None,
                    boot_p975=float(interval[1]) if len(valid) else None,
                    boot_n_valid=len(valid),
                    **coverage,
                )
            )
    return rows


def load_soda(data_dir, expected_digest):
    """Use the historical state-pair proxy implementation after SODA verification."""
    from ocean import data, perturb, train
    from scripts.memory_retention import verify_soda_files

    verify_soda_files(data_dir, data)
    archive = data.load_archive(data_dir, "SODA")
    select.require(train.archive_digest(archive) == expected_digest, "SODA archive fingerprint differs")
    issues = data.make_issues(archive, 2, 100, 3)
    select.require(len(issues.origin) == 1197, "Unexpected SODA issue count")
    masks = perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
    s0, h = perturb.compute_hydrographic_proxies(
        archive, issues, data.batch, data.cube, masks["s0_weights"], masks["h_weights"], batch_size=64
    )
    truth = data.cube(issues, issues.y)
    return s0, h, truth


def run(root, previous, data_dir, out):
    from ocean import train
    from ocean_memory import evaluate
    from scripts.memory_directions import read_predictions

    evaluate.ensure_absent(out)
    select.require(
        out.parent.resolve() == root.resolve()
        and out.suffix == ".csv"
        and previous.resolve() not in (out.resolve(), *out.resolve().parents)
        and data_dir.resolve() not in (out.resolve(), *out.resolve().parents),
        "Output must be a new CSV in the second-round run root, outside old runs and data",
    )
    train.configure_cpu(1)
    forecasts, truth, primary, count, s0, h, soda_digest, _ = read_predictions(root, previous, False)
    select.require(
        primary == "D2" and count == 5 and len(truth) == GODAS_YEARS, "Unexpected locked GODAS ensemble"
    )
    soda = load_soda(data_dir, soda_digest)
    select.require(len(soda[2]) == SODA_YEARS, "Unexpected SODA target years")
    rows = calculate((s0, h, truth), soda, forecasts)
    select.publish(out, pairs._render_csv_bytes(tuple(rows[0]), rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.root, args.previous, args.data, args.out)


if __name__ == "__main__":
    main()
