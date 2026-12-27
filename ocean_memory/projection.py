"""Exploratory, frozen-hindcast linear projection on initial S0 and H.

Each target-start-month/lead cell is centered over years. Contributions to r
use the *total* observed and forecast norms; residual-only r uses the residual
norms instead. Orthogonal error components are population MSEs (degrees C^2).
Both orders span the same two-variable space; attribution inside it depends on
order. This is a descriptive sample-space decomposition, not a causal test,
calibration, training procedure or selection criterion.

All models share complete years within each cell. Groups average finite cell
values equally; differences use common finite cells in each synchronous draw.
Missing counts are explicit. The percentile intervals are marginal/exploratory.
"""
import argparse
from pathlib import Path

import numpy as np

from ocean_memory.metrics import BANDS, ORIGIN_SEASONS, DEFAULT_N_BOOT, DEFAULT_SEED
from ocean_memory.signals import bootstrap_weights, load_inputs, write_csv


# Angular tolerance after normalizing each nonconstant predictor. Numerically
# collinear columns share one direction; near-zero residual r is undefined.
TOL = 1e-12


def dot(a, b):
    return np.sum(a * b, axis=1)


def unit(x):
    """Normalize over year axis without spurious underflow in small vectors."""
    scale = np.max(np.abs(x), axis=1)
    z = x / np.where(scale > 0, scale, 1)[:, None, :]
    length = np.sqrt(dot(z, z))
    return z / np.where(length > 0, length, 1)[:, None, :], scale * length


def basis(s, h):
    """Forward and reversed orthonormal bases for one numerical column space."""
    u, _ = unit(s)
    hn, hnorm = unit(h)
    v = hn - dot(hn, u)[:, None, :] * u
    # Reorthogonalize before normalizing a possibly tiny second direction.
    v -= dot(v, u)[:, None, :] * u
    v, length = unit(v)
    v *= (length > TOL)[:, None, :]
    rank = (dot(u, u) > 0).astype(int) + (dot(v, v) > 0)

    # Express the actual H direction in the common orthonormal plane. Rotating
    # avoids a second unstable subtraction when the predictors are collinear.
    c, d = dot(hn, u), dot(hn, v)
    rotation_norm = np.hypot(c, d)
    divisor = np.where(rotation_norm > 0, rotation_norm, 1)
    c, d = (c / divisor)[:, None, :], (d / divisor)[:, None, :]
    hu = c * u + d * v
    su = np.where((hnorm > 0)[:, None, :], -d * u + c * v, u)
    return (u, v), (hu, su), rank


def project(x, directions):
    u, v = directions
    p, q = dot(x, u), dot(x, v)
    return p, q, x - p[:, None, :] * u - q[:, None, :] * v


def parts(x, y, e, directions, first, second, suffix):
    """x and y have unit total norm; e is the centered error in C units."""
    xp, xq, xr = project(x, directions)
    yp, yq, yr = project(y, directions)
    ep, eq, er = project(e, directions)
    xr_unit, xr_norm = unit(xr)
    yr_unit, yr_norm = unit(yr)
    names = (first, second, 'state' + suffix, 'residual' + suffix)
    result = {}
    for label, values in (
        ('r', (xp * yp, xq * yq, dot(xr, yr))),
        ('obs_varfrac', (xp**2, xq**2, dot(xr, xr))),
        ('pred_varfrac', (yp**2, yq**2, dot(yr, yr))),
        ('mse', (ep**2, eq**2, dot(er, er))),
    ):
        p, q, r = values
        result.update({label + '_' + name: val for name, val in zip(names, (p, q, p + q, r))})
    result['r_residual_only' + suffix] = np.where(
        (xr_norm > TOL) & (yr_norm > TOL), dot(xr_unit, yr_unit), np.nan)
    return result


def check_equal(a, b, scale=1.):
    equal = (np.isnan(a) & np.isnan(b)) | (np.abs(a-b) <= 1e-10*scale + np.nextafter(0., 1.))
    if not np.all(equal):
        raise ArithmeticError('Orthogonal projection identity failed')


def decompose(weights, s, h, truth, models):
    """Return per-draw, per-cell metrics from (year, cell) arrays.

    weights are occurrence counts from circular year-block draws, or ones for
    the point estimate. Recenter and reconstruct both directions every draw.
    Weighted vectors have sqrt(population weight) applied before projection.
    """
    common = np.logical_and.reduce([np.isfinite(x) for x in (s, h, truth, *models.values())])
    counts = weights[:, :, None] * common[None, :, :]
    n = counts.sum(axis=1)
    prob = counts / np.where(n > 0, n, 1)[:, None, :]
    root = np.sqrt(prob)
    active = counts > 0
    anchor = active.argmax(axis=1)
    cells = np.arange(truth.shape[1])

    def center(x):
        # Shifting by the first active value makes a constant resample exactly
        # zero and avoids cancellation for large offsets or tiny variations.
        safe = np.where(common, x, 0.)
        origin = safe[anchor, cells]
        offset = np.where(active, safe[None, :, :] - origin[:, None, :], 0.)
        mean_offset = dot(prob, offset)
        return (offset - mean_offset[:, None, :]) * root, origin + mean_offset

    s0, _ = center(s)
    heat, _ = center(h)
    forward, reverse, rank = basis(s0, heat)
    x, obs_sd = unit(center(truth)[0])
    output = {}
    for name, forecast in models.items():
        y, pred_sd = unit(center(forecast)[0])
        error = forecast - truth
        e, bias = center(error)
        mse = dot(prob, np.where(common, error, 0.)[None, :, :] ** 2)
        values = dict(r=dot(x, y), obs_sd=obs_sd, pred_sd=pred_sd,
                      sd_ratio=pred_sd / np.where(obs_sd > 0, obs_sd, np.nan),
                      mse=mse, mse_bias2=bias**2)
        values.update(parts(x, y, e, forward, 's0', 'h_given_s0', ''))
        values.update(parts(x, y, e, reverse, 'h_first', 's0_given_h', '_h_first'))

        r_defined = (obs_sd > 0) & (pred_sd > 0)
        for metric, value in values.items():
            valid = n > 0
            if metric == 'r' or metric.startswith('r_'):
                valid = valid & r_defined
            if metric.startswith('obs_varfrac_'):
                valid = valid & (obs_sd > 0)
            if metric.startswith('pred_varfrac_'):
                valid = valid & (pred_sd > 0)
            values[metric] = np.where(valid, value, np.nan)

        # Both orders reconstruct the same baseline and agree on joint and
        # residual contributions. Individual directions can differ by order.
        for suffix in ('', '_h_first'):
            check_equal(values['r'], values['r_state'+suffix] + values['r_residual'+suffix])
            check_equal(values['mse'], values['mse_bias2'] + values['mse_state'+suffix]
                        + values['mse_residual'+suffix], values['mse'])
        for label in ('r', 'mse', 'obs_varfrac', 'pred_varfrac'):
            for component in ('state', 'residual'):
                key = label + '_' + component
                check_equal(values[key], values[key + '_h_first'], values['mse'] if label == 'mse' else 1.)
        output[name] = values
    return output, n, rank


def groups(quarters=('ALL', *ORIGIN_SEASONS)):
    """Flat cell masks indexed by target start month and lead; issue month o=k+1-L."""
    month, lead = np.meshgrid(np.arange(1, 13), np.arange(2, 24), indexing='ij')
    quarter = ((month - lead) % 12) // 3
    for band, low, high in BANDS:
        for name in quarters:
            mask = (lead >= low) & (lead <= high)
            if name != 'ALL':
                mask &= quarter == ORIGIN_SEASONS.index(name)
            yield band, name, mask.ravel()


def average(values):
    valid = np.isfinite(values)
    count = valid.sum(axis=-1)
    mean = np.where(valid, values, 0.).sum(axis=-1) / np.where(count > 0, count, np.nan)
    return mean, count


def intervals(s, h, truth, models, comparisons, draws, point):
    weights = bootstrap_weights(len(truth), draws, DEFAULT_SEED)
    group_list = list(groups(('ALL', 'JAS')))
    # All metrics except observed amplitude/variance, which are common to all
    # forecasts. Store aggregate draws, never annual or per-cell draw files.
    metrics = [k for k in point[next(iter(models))] if not k.startswith('obs_')]
    series = {(a, b, band, q, m): (np.empty(draws), np.empty(draws, dtype=int))
              for a, b in comparisons for band, q, _ in group_list for m in metrics}
    for start in range(0, draws, 128):
        end = min(start + 128, draws)
        current, _, _ = decompose(weights[start:end], s, h, truth, models)
        for a, b in comparisons:
            for m in metrics:
                diff = current[a][m] - current[b][m]
                for band, q, mask in group_list:
                    val, count = average(diff[:, mask])
                    values, counts = series[(a, b, band, q, m)]
                    values[start:end], counts[start:end] = val, count

    rows = []
    for a, b in comparisons:
        for band, q, mask in group_list:
            cells = int(mask.sum())
            for m in metrics:
                mean, count = average((point[a][m] - point[b][m])[:, mask])
                values, counts = series[(a, b, band, q, m)]
                valid = values[np.isfinite(values)]
                lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                rows.append(dict(band=band, quarter=q, contrast=a+'-'+b, metric=m,
                                 difference=float(mean[0]), cells=cells, valid_cells=int(count[0]),
                                 missing_cells=cells-int(count[0]), draws=draws, seed=DEFAULT_SEED,
                                 valid_draws=len(valid), invalid_draws=draws-len(valid),
                                 draws_with_missing_cells=int((counts < cells).sum()),
                                 lower_95=float(lo), upper_95=float(hi)))
    return rows


def calculate(s, h, truth, models, primary, draws=DEFAULT_N_BOOT):
    if not isinstance(draws, (int, np.integer)) or draws <= 0:
        raise ValueError('Draw count must be a positive integer')
    if truth.ndim != 3 or truth.shape[1:] != (12, 22) or len(truth) == 0:
        raise ValueError('Expected year x 12 target-start months x 22 leads')
    names = tuple(dict.fromkeys(('B', 'C', 'Hu', 'Ham', primary)))
    all_arrays = (s, h, truth, *(models[name] for name in names))
    if any(x.shape != truth.shape for x in all_arrays):
        raise ValueError('Inconsistent cell grid')
    s, h, truth, *forecasts = [np.asarray(x, dtype=float).reshape(len(truth), -1) for x in all_arrays]
    models = dict(zip(names, forecasts))
    point, n, rank = decompose(np.ones((1, len(truth))), s, h, truth, models)
    bands = []
    for band, q, mask in groups():
        for name, data in point.items():
            counts = n[0, mask]
            cells = int(mask.sum())
            samples = int(counts.sum())
            row = dict(model=name, band=band, quarter=q, cells=cells, years=len(truth),
                       samples=samples, missing_samples=cells*len(truth)-samples,
                       complete_cells=int((counts == len(truth)).sum()),
                       empty_cells=int((counts == 0).sum()))
            row.update({'rank%d_cells' % r: int(((rank[0, mask] == r) & (counts > 0)).sum()) for r in range(3)})
            for metric, values in data.items():
                mean, count = average(values[:, mask])
                row[metric] = float(mean[0])
                row[metric + '_cells'] = int(count[0])
            bands.append(row)
    pairs = [('B', 'Ham'), ('C', 'B'), (primary, 'B'), (primary, 'Ham')]
    comparisons = tuple(dict.fromkeys(pair for pair in pairs if pair[0] != pair[1]))
    return bands, intervals(s, h, truth, models, comparisons, draws, point)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', required=True, type=Path)
    parser.add_argument('--pred', required=True, type=Path)
    parser.add_argument('--primary', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        raise ValueError('Output directory must be new')
    if args.previous.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        raise ValueError('Output cannot be inside previous run')
    if args.primary in ('truth', 'Ham'):
        raise ValueError('Primary must be an ensemble model')
    s, h, truth, models = load_inputs(args.previous, args.pred, args.primary)
    bands, differences = calculate(s, h, truth, models, args.primary)
    args.out.mkdir(exist_ok=False)
    write_csv(args.out / 'bands.csv', bands)
    write_csv(args.out / 'differences.csv', differences)


if __name__ == '__main__':
    main()
