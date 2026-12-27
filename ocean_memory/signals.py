"""Fixed-hindcast, same-origin evolution and heat-memory diagnostics.

Changes use target-start month k minus k-6 at leads L and L-6, respectively.
Cells are equally weighted; rates are averaged over cells with a nonzero
respective denominator. Crossings require strictly opposite signs; zero is not
an event. Hit = correctly predicted event / observed event; false alarm =
predicted event without the corresponding observed event / predicted event.
These are descriptive, not causal or independent out-of-sample tests.
"""
import argparse
import csv
import re
from pathlib import Path
import numpy as np
from ocean import analogs

BANDS = ((2, 6), (7, 12), (8, 12), (8, 19), (13, 18), (19, 23), (13, 23), (2, 23))


def mean_valid(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else np.nan


def correlation(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    x = x - x.mean(); y = y - y.mean()
    d = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / d) if d > 0 else np.nan


def residual(x, s):
    x = np.asarray(x, dtype=float); s = np.asarray(s, dtype=float)
    x = x - x.mean(); s = s - s.mean()
    d = np.dot(s, s)
    return x - s * (np.dot(s, x) / d) if d > 0 else np.full_like(x, np.nan)


def memory_cell(s, h, truth, forecast):
    hr, tr, fr = (residual(v, s) for v in (h, truth, forecast))
    hh = np.dot(hr, hr); tt = np.dot(tr, tr)
    return (correlation(hr, tr), correlation(hr, fr),
            np.dot(hr, tr) / hh if hh > 0 else np.nan,
            np.dot(hr, fr) / hh if hh > 0 else np.nan,
            np.sqrt(np.dot(fr, fr) / tt) if tt > 0 else np.nan)


def aligned(cube, season, li):
    """Return later and earlier observations at same issue, indexed by later year."""
    start = 1 if season < 6 else 0
    return cube[start:, season, li], cube[start - (season < 6):cube.shape[0] - (season < 6), (season - 6) % 12, li - 6]


def issue_quarter(season, li):
    return ((season + 1 - (li + 2)) % 12) // 3 + 1


def evolution_cell(tl, te, fl, fe):
    dt, df = tl - te, fl - fe
    so = np.std(dt); sf = np.std(df)
    out = [correlation(dt, df), float(np.sqrt(np.mean((df - dt) ** 2))),
           sf / so if so > 0 else np.nan, float(np.mean(np.sign(dt) == np.sign(df)))]
    # Warming: negative to positive; cooling: positive to negative.
    for ot, pf in (((te < 0) & (tl > 0), (fe < 0) & (fl > 0)),
                   ((te > 0) & (tl < 0), (fe > 0) & (fl < 0)),
                   ((te * tl < 0), (fe * fl < 0))):
        hits = int(np.sum(ot & pf)); no = int(np.sum(ot)); nf = int(np.sum(pf))
        out.extend((hits / no if no else np.nan, (nf - hits) / nf if nf else np.nan, no, nf, hits))
    return out


def cell_selection(lo, hi, quarter='ALL', evolution=False):
    return [(k, li) for k in range(12) for li in range(22)
            if lo <= li + 2 <= hi and (not evolution or li >= 6)
            and (quarter == 'ALL' or issue_quarter(k, li) == quarter)]


def pair_cell(s, h, values):
    i, j = np.triu_indices(len(s), 1)
    good = (np.abs(s[i] - s[j]) <= .25) & (np.abs(h[i] - h[j]) >= .2)
    warm = good & (s[i] >= .5) & (s[j] >= .5)
    cold = good & (s[i] <= -.5) & (s[j] <= -.5)
    hi = np.where(h[i] > h[j], i, j); lo = np.where(h[i] > h[j], j, i)
    return [(int(mask.sum()), [float(np.mean(v[hi[mask]] - v[lo[mask]])) for v in values] if mask.any() else [np.nan] * len(values)) for mask in (good, warm, cold)]


def calculate(s, h, truth, models):
    evolution, memory, pairs = [], [], []
    for low, high in BANDS:
        band = '%d-%d' % (low, high)
        for quarter in ('ALL', 1, 2, 3, 4):
            cells = cell_selection(low, high, quarter)
            for name, forecast in sorted(models.items()):
                e = []
                for k, li in cell_selection(low, high, quarter, True):
                    tl, te = aligned(truth, k, li); fl, fe = aligned(forecast, k, li)
                    e.append(evolution_cell(tl, te, fl, fe))
                a = np.asarray(e).reshape((-1, 19))
                row = dict(band=band, actual_lead_start=max(low, 8) if high >= 8 else np.nan, actual_lead_end=high if high >= 8 else np.nan, quarter=quarter, model=name, cells=len(e), samples=sum(len(aligned(truth,k,l)[0]) for k,l in cell_selection(low, high, quarter, True)))
                for i, key in enumerate(('r', 'rmse', 'amplitude_ratio', 'direction_hit', 'warm_hit', 'warm_false_alarm', 'warm_observed', 'warm_predicted', 'warm_hits', 'cold_hit', 'cold_false_alarm', 'cold_observed', 'cold_predicted', 'cold_hits', 'cross_hit', 'cross_false_alarm', 'cross_observed', 'cross_predicted', 'cross_hits')):
                    row[key] = (int(np.sum(a[:, i])) if i in (6,7,8,11,12,13,16,17,18) else mean_valid(a[:, i])) if len(a) else (0 if i in (6,7,8,11,12,13,16,17,18) else np.nan)
                    if i in (0,2,4,5,9,10,14,15): row[key + '_cells'] = int(np.isfinite(a[:, i]).sum()) if len(a) else 0
                evolution.append(row)
                m = np.array([memory_cell(s[:,k,l], h[:,k,l], truth[:,k,l], forecast[:,k,l]) for k,l in cells])
                row = dict(band=band, quarter=quarter, model=name, cells=len(cells))
                for i, key in enumerate(('truth_partial_r', 'forecast_partial_r', 'truth_h_slope', 'forecast_h_slope', 'residual_amplitude_ratio')):
                    row[key] = mean_valid(m[:, i]); row[key + '_cells'] = int(np.isfinite(m[:, i]).sum())
                bias = m[:, 1] - m[:, 0]
                row['partial_r_bias'] = mean_valid(bias)
                row['partial_r_bias_cells'] = int(np.isfinite(bias).sum())
                memory.append(row)
        cells = cell_selection(low, high)
        for name, forecast in sorted(models.items()):
            data = [pair_cell(s[:, k, l], h[:, k, l], (s[:,k,l], h[:,k,l], truth[:,k,l], forecast[:,k,l])) for k,l in cells]
            common = [x for x in data if x[1][0] and x[2][0]]
            row = dict(band=band, model=name, all_cells=sum(x[0][0] > 0 for x in data), all_pairs=sum(x[0][0] for x in data), common_cells=len(common), warm_pairs=sum(x[1][0] for x in common), cold_pairs=sum(x[2][0] for x in common))
            for i, key in enumerate(('s0', 'h', 'truth', 'forecast')):
                row['all_' + key] = mean_valid([x[0][1][i] for x in data])
                row['warm_' + key] = mean_valid([x[1][1][i] for x in common])
                row['cold_' + key] = mean_valid([x[2][1][i] for x in common])
                row['cold_minus_warm_' + key] = row['cold_' + key] - row['warm_' + key]
            row['cold_minus_warm_forecast_error'] = row['cold_minus_warm_forecast'] - row['cold_minus_warm_truth']
            pairs.append(row)
    return evolution, memory, pairs


def load_inputs(previous, pred, primary):
    oldtruth, oldham, oldmodels, oldnames, _, _, _ = analogs._load_predictions(previous)
    s, h, _, _, _, _ = analogs._validate_and_load_physical(previous, oldnames, oldtruth, oldmodels, analogs.DEFAULT_BASE_TOL)
    with np.load(pred, allow_pickle=False) as f:
        names = list(f.files)
        if len(set(names)) != len(names) or not {'truth','Ham','B','C','Hu',primary}.issubset(names):
            raise ValueError('Missing or duplicate prediction keys')
        if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,31}', n) for n in names):
            raise ValueError('Invalid prediction label')
        arrays = {}
        for name in names:
            x = f[name]
            shape = (34,12,22) if name in ('truth','Ham') else (5,34,12,22)
            if x.shape != shape or x.dtype.kind != 'f' or not np.isfinite(x).all():
                raise ValueError('Invalid prediction array: ' + name)
            arrays[name] = np.asarray(x, dtype=np.float64)
    for name, old in [('truth',oldtruth), ('Ham',oldham)] + [(n,oldmodels[n]) for n in ('B','C','Hu')]:
        if not np.array_equal(arrays[name], old): raise ValueError('Historical forecast mismatch: ' + name)
    # Check that both target representations use the identical initial state.
    for k in range(12):
        for li in range(6,22):
            for x in (s,h):
                a,b = aligned(x,k,li)
                if not np.array_equal(a,b): raise ValueError('Same-origin physical alignment mismatch')
    truth = arrays.pop('truth')
    models = {k: (v if k == 'Ham' else v.mean(axis=0)) for k,v in arrays.items()}
    return s,h,truth,models


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: ('' if isinstance(v, float) and not np.isfinite(v) else v) for k,v in row.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', required=True, type=Path); p.add_argument('--pred', required=True, type=Path)
    p.add_argument('--primary', required=True); p.add_argument('--out', required=True, type=Path)
    args = p.parse_args(argv)
    if args.out.exists() or args.out.is_symlink(): raise ValueError('Output path must be new')
    try:
        args.out.resolve().relative_to(args.previous.resolve())
    except ValueError:
        pass
    else:
        raise ValueError('Output cannot be inside previous run')
    if args.primary in ('truth', 'Ham'): raise ValueError('Primary must be an ensemble model')
    s,h,truth,models = load_inputs(args.previous, args.pred, args.primary)
    tables = calculate(s,h,truth,models)
    intervals = bootstrap(truth,s,h,models,args.primary)
    args.out.mkdir(parents=False, exist_ok=False)
    for name, rows in zip(('evolution.csv','memory.csv','pairs.csv'), tables): write_csv(args.out / name, rows)
    write_csv(args.out / 'intervals.csv', intervals)





def bootstrap_weights(n_years, draws=10000, seed=20261226):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_years, size=(draws, (n_years + 2) // 3))
    indices = ((starts[:, :, None] + np.arange(3)) % n_years).reshape(draws, -1)[:, :n_years]
    weights = np.zeros((draws, n_years), dtype=np.float64)
    np.add.at(weights, (np.arange(draws)[:, None], indices), 1)
    return weights


def weighted_stats(weights, x, y, z=None):
    """Weighted correlation, RMSE, and optional partial correlation by cell."""
    valid = np.isfinite(x) & np.isfinite(y)
    if z is not None: valid &= np.isfinite(z)
    x = np.where(valid, x, 0.); y = np.where(valid, y, 0.)
    n = weights @ valid.astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        mx = (weights @ x) / n; my = (weights @ y) / n
        vx = (weights @ (x*x)) / n - mx*mx
        vy = (weights @ (y*y)) / n - my*my
        cov = (weights @ (x*y)) / n - mx*my
        rmse = np.sqrt(np.maximum(0., (weights @ ((x-y)**2)) / n))
        if z is not None:
            z = np.where(valid, z, 0.)
            mz = (weights @ z) / n
            vz = (weights @ (z*z)) / n - mz*mz
            cxz = (weights @ (x*z)) / n - mx*mz
            cyz = (weights @ (y*z)) / n - my*mz
            vx = vx - cxz*cxz / vz; vy = vy - cyz*cyz / vz
            cov = cov - cxz*cyz / vz
        r = cov / np.sqrt(np.maximum(vx, 0.) * np.maximum(vy, 0.))
        r[(n < 3) | (vx <= 1e-14) | (vy <= 1e-14)] = np.nan
        rmse[n <= 0] = np.nan
    return r, rmse


def paired_average(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    count = valid.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(valid, a-b, 0.).sum(axis=1) / count


def bootstrap(truth, s, h, models, primary, draws=10000):
    weights = bootstrap_weights(truth.shape[0], draws)
    contrasts = list(dict.fromkeys(pair for pair in [('B','Ham'), ('C','B'), (primary,'B'), (primary,'Ham')] if pair[0] != pair[1]))
    names = sorted(set(n for pair in contrasts for n in pair))
    rows = []
    for low, high in BANDS:
        cells = cell_selection(low, high)
        ecells = cell_selection(low, high, evolution=True)
        def matrix(cube, subset):
            return np.column_stack([cube[:, k, l] for k,l in subset])
        def change(cube):
            result = np.full((truth.shape[0], len(ecells)), np.nan)
            for j,(k,l) in enumerate(ecells):
                a,b = aligned(cube,k,l); result[-len(a):,j] = a-b
            return result
        tx, hx, sx = matrix(truth,cells), matrix(h,cells), matrix(s,cells)
        dt = change(truth) if ecells else np.empty((truth.shape[0],0))
        evo = {n: change(models[n]) if ecells else dt for n in names}
        fc = {n: matrix(models[n],cells) for n in names}
        results = {(a,b,metric): [] for a,b in contrasts for metric in ('evolution_r_diff','evolution_rmse_diff','partial_r_bias_diff')}
        for first in range(0, draws, 128):
            w = weights[first:first+128]
            tpr, _ = weighted_stats(w,hx,tx,sx)
            vals = {}
            for n in names:
                er, em = weighted_stats(w,dt,evo[n])
                pr, _ = weighted_stats(w,hx,fc[n],sx)
                vals[n] = (er,em,pr-tpr)
            for a,b in contrasts:
                for j,metric in enumerate(('evolution_r_diff','evolution_rmse_diff','partial_r_bias_diff')):
                    results[(a,b,metric)].extend(paired_average(vals[a][j],vals[b][j]))
        for (a,b,metric), values in results.items():
            values = np.asarray(values); valid = values[np.isfinite(values)]
            row = dict(band='%d-%d' % (low,high), actual_lead_start=(max(low,8) if high >= 8 else np.nan) if metric.startswith('evolution_') else low, actual_lead_end=(high if high >= 8 else np.nan) if metric.startswith('evolution_') else high, quarter='ALL', contrast=a+'-'+b, metric=metric,
                       draws=draws, invalid_draws=int(draws-len(valid)), lower_95=np.nan, upper_95=np.nan)
            if len(valid): row['lower_95'], row['upper_95'] = np.quantile(valid, [.025,.975]).tolist()
            rows.append(row)
    return rows









if __name__ == '__main__': main()
