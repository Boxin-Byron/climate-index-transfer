"""Post-freeze, descriptive component and finite-difference diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ocean import data, perturb, train
from ocean_memory import evaluate, metrics, models, select, signals

NAMES = models.COMPONENTS
LABELS = ('D0', 'D1', 'D2', 'D3', 'Dalt')
DELTA = .2


def components(model, x, month, wet):
    terms = model.forecast_components(x, month, wet)
    select.require(tuple(terms) == NAMES, 'Invalid component names')
    values = torch.stack([terms[n] for n in NAMES])
    select.require(bool(torch.isfinite(values).all()), 'Non-finite component')
    return values


def finite_differences(values):
    """Components first; each value has shape [component, issue, lead]."""
    return {'G_H': (values['hp'] - values['hm']) / .4,
            'G_tilt': (values['tp'] - values['tm']) / .4,
            'mixed': (values['pp'] - values['pm'] - values['mp'] + values['mm']) / .16}


def predict(model, archive, issues, masks, patterns, batch_size, formal, name):
    n = len(issues.origin)
    storage = {k: np.empty((4, n, 22), dtype=np.float32) for k in
               ('base', 'hp', 'hm', 'tp', 'tm', 'pp', 'pm', 'mp', 'mm')}
    max_error = 0.0
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n))
            x, month, wet, _, _ = data.batch(archive, issues, idx)
            select.require(np.array_equal(wet, np.broadcast_to(archive.wet[0], wet.shape)),
                           'Unexpected per-issue wet mask')
            xt = torch.from_numpy(x); mt = torch.from_numpy(month); wt = torch.from_numpy(wet)
            base = components(model, xt, mt, wt)
            official = model(xt, mt, wt)
            err = torch.max(torch.abs(base.sum(0) - official)).item()
            select.require(torch.isfinite(official).all().item() and err <= 1e-4,
                           'Component sum differs from forward')
            max_error = max(max_error, err)
            if name in ('D0', 'D2'):
                select.require(torch.count_nonzero(base[2]).item() == 0, 'Spatial component enabled')
            if name in ('D0', 'D1'):
                select.require(torch.count_nonzero(base[3]).item() == 0, 'Interaction component enabled')
            storage['base'][:, idx] = base.numpy()
            for key, ss, hh, tilt in (('hp',0,1,False),('hm',0,-1,False),
                    ('tp',0,1,True),('tm',0,-1,True),('pp',1,1,False),
                    ('pm',1,-1,False),('mp',-1,1,False),('mm',-1,-1,False)):
                altered = x.copy()
                altered[:, :, 0] += np.float32(ss * DELTA) * masks['s0_wet'][None, None]
                pattern = patterns['tilt_unit' if tilt else 'heat_unit'].astype(np.float32)
                altered[:, :, 1] += np.float32(hh * DELTA) * pattern[None, None]
                changed = components(model, torch.from_numpy(altered), mt, wt)
                if name in ('D0', 'D2'):
                    select.require(torch.count_nonzero(changed[2]).item() == 0, 'Spatial component enabled')
                if name in ('D0', 'D1'):
                    select.require(torch.count_nonzero(changed[3]).item() == 0, 'Interaction component enabled')
                storage[key][:, idx] = changed.numpy()
    base_cube = np.stack([data.cube(issues, a) for a in storage['base']])
    error = np.max(np.abs(base_cube.astype(float).sum(axis=0) - formal.astype(float)))
    select.require(np.isfinite(error) and error <= 1e-4, 'Replayed forecast mismatch')
    response = finite_differences(storage)
    cubes = {k: np.stack([data.cube(issues, a) for a in v]) for k, v in response.items()}
    return base_cube, cubes, max(max_error, float(error))


def cell_scores(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    xc = x - x.mean(axis=0); yc = y - y.mean(axis=0)
    cov = np.mean(xc * yc, axis=0); var = np.mean(yc * yc, axis=0)
    denom = np.sqrt(np.mean(xc * xc, axis=0) * var)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.where(denom > 0, cov / denom, np.nan)
        ratio = np.where(var > 0, cov / var, np.nan)
    return np.sqrt(np.mean(x*x, axis=0)), np.std(x, axis=0), ratio, r, np.sqrt(np.mean((x-y)**2, axis=0))


def safe_mean(a):
    a = np.asarray(a, dtype=float)
    return float(np.mean(a)) if a.size and np.isfinite(a).all() else None


def pair_diagnostics(s, h, values, lo, hi):
    rows = [signals.pair_cell(s[:, k, l], h[:, k, l], values[:, :, k, l])
            for k in range(12) for l in range(lo-2, hi-1)]
    all_rows = [r[0][1] for r in rows if r[0][0]]
    common = [r for r in rows if r[1][0] and r[2][0]]
    all_mean = np.mean(all_rows, axis=0) if all_rows else np.full(values.shape[0], np.nan)
    contrast = (np.mean([r[2][1] for r in common], axis=0) -
                np.mean([r[1][1] for r in common], axis=0)) if common else np.full(values.shape[0], np.nan)
    return all_mean, contrast, len(all_rows), len(common)


def bootstrap_indices(n=34, draws=10000):
    rng = np.random.default_rng(20261226)
    starts = rng.integers(0, n, size=(draws, (n+2)//3))
    return ((starts[:, :, None] + np.arange(3)) % n).reshape(draws, -1)[:, :n]


def run(root, previous, data_dir, out, threads=4, batch_size=32):
    select.require(select.check_int(threads) and select.check_int(batch_size), 'Invalid runtime settings')
    select.require(out.resolve().parent == root.resolve() and out.name == 'response', 'Output must be RUN/response')
    evaluate.ensure_absent(out)
    train.configure_cpu(threads)
    frozen = evaluate.verify_freeze(root, previous)
    old, old_sha = evaluate.load_previous_predictions(previous, frozen)
    receipt = select.strict_json(root / 'eval' / 'summary.json')
    pred_path = root / 'eval' / 'predictions.npz'
    pred_sha = select.signed_file(pred_path, receipt, 'predictions_sha256')
    select.require(receipt.get('freeze_sha256') == select.digest(root / 'freeze.json') and
                   receipt.get('previous_predictions_sha256') == old_sha and
                   receipt.get('primary') == frozen['primary'] and receipt.get('seeds') == list(select.SEEDS),
                   'Evaluation receipt does not match freeze')
    sources = evaluate.verify_godas_sources(data_dir)
    select.require(sources == receipt.get('godas_source_hashes'), 'GODAS source receipt mismatch')
    archive = data.load_archive(data_dir, 'GODAS')
    select.require(train.archive_digest(archive)['sha256'] == receipt.get('godas_data_sha256'), 'GODAS archive mismatch')
    issues = data.make_issues(archive, 2, 36, months=3)
    truth = evaluate.check_truth(archive, issues, old['truth'])
    with np.load(pred_path, allow_pickle=False) as f:
        select.require(np.array_equal(f['truth'], truth), 'Evaluation truth mismatch')
        formal = {}
        for label in LABELS:
            select.exact_array(f, label, (5,) + evaluate.CUBE)
            formal[label] = f[label].copy()
    masks = perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
    patterns = perturb.build_perturbation_patterns(archive.lat, archive.lon, masks['wet_t300'], delta=DELTA)
    s, h = perturb.compute_hydrographic_proxies(archive, issues, data.batch, data.cube,
                                                masks['s0_weights'], masks['h_weights'], batch_size=batch_size)
    draws = bootstrap_indices()
    component_rows, pair_rows, response_rows = [], [], []
    max_err = 0.0
    for label in LABELS:
        entry = frozen['runs'][label]
        select.require(entry['model'] in select.D_MODELS, 'Unexpected architecture')
        bases, responses = [], []
        for j, seed in enumerate(select.SEEDS):
            path = root / 'refit' / label / str(seed) / 'model.pt'
            select.digest(path, frozen['refit'][label][str(seed)]['model_sha256'])
            model = evaluate.checked_model(path, entry['model'], entry['mode'])
            base, resp, err = predict(model, archive, issues, masks, patterns, batch_size, formal[label][j], entry['model'])
            bases.append(base); responses.append(resp); max_err = max(max_err, err)
        base = np.mean(np.stack(bases).astype(float), axis=0)
        total = base.sum(axis=0)
        select.require(np.max(np.abs(total - formal[label].astype(float).mean(axis=0))) <= 1e-4, 'Ensemble sum mismatch')
        resp = {k: np.mean(np.stack([r[k] for r in responses]).astype(float), axis=0) for k in responses[0]}
        for band, lo, hi in metrics.BANDS:
            sl = slice(lo-2, hi-1)
            full_r, full_rmse = cell_scores(total, truth)[3:]
            for i, name in enumerate(NAMES):
                rms, sd, cov, _, _ = cell_scores(base[i], truth)
                _, _, _, rem_r, rem_rmse = cell_scores(total-base[i], truth)
                component_rows.append(dict(label=label, model=entry['model'], band=band, component=name,
                    rms=safe_mean(rms[:, sl]), sd=safe_mean(sd[:, sl]), cov_over_truth_var=safe_mean(cov[:, sl]),
                    delta_r_removed_minus_full=safe_mean((rem_r-full_r)[:, sl]),
                    delta_rmse_removed_minus_full=safe_mean((rem_rmse-full_rmse)[:, sl])))
            values = np.concatenate((base, formal[label].astype(float).mean(axis=0)[None]), axis=0)
            all_diff, contrast, nall, ncommon = pair_diagnostics(s, h, values, lo, hi)
            for diff in (all_diff, contrast):
                if np.isfinite(diff).all():
                    select.require(abs(diff[:4].sum()-diff[4]) <= 2e-4, 'Pair component sum mismatch')
            for i, name in enumerate(NAMES + ('total',)):
                pair_rows.append(dict(label=label, model=entry['model'], band=band, component=name,
                    high_h_minus_low_h=None if not np.isfinite(all_diff[i]) else float(all_diff[i]),
                    cold_minus_warm=None if not np.isfinite(contrast[i]) else float(contrast[i]),
                    all_cells=nall, common_cells=ncommon))
            for kind, array in resp.items():
                combined = np.concatenate((array, array.sum(axis=0)[None]), axis=0)
                for i, name in enumerate(NAMES + ('total',)):
                    years = combined[i, :, :, sl].mean(axis=(1, 2))
                    interval = np.percentile(years[draws].mean(axis=1), [2.5, 97.5]) if name == 'total' else (None, None)
                    response_rows.append(dict(label=label, model=entry['model'], band=band, response=kind,
                        component=name, mean=float(years.mean()), ci_low=interval[0], ci_high=interval[1]))
    out.mkdir(exist_ok=False)
    for filename, rows in (('components.csv', component_rows), ('pairs.csv', pair_rows), ('responses.csv', response_rows)):
        with (out / filename).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = dict(primary=frozen['primary'], models={k: frozen['runs'][k]['model'] for k in LABELS},
        freeze_sha256=select.digest(root/'freeze.json'), predictions_sha256=pred_sha,
        max_component_and_forecast_error=max_err, delta_c=DELTA, bootstrap_draws=10000,
        bootstrap_seed=20261226, bootstrap_block_years=3, threads=threads, batch_size=batch_size,
        pairing='abs(S0 difference)<=0.25; abs(H difference)>=0.2; warm S0>=0.5; cold S0<=-0.5',
        interpretation='Descriptive local intervention, not retraining or ocean causation. Tilt is area-zero-mean unit RMS. Mixed response unit 1/C; other responses dimensionless. Undefined aggregates are blank.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('root', 'previous', 'data', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    a = parser.parse_args()
    run(a.root, a.previous, a.data, a.out, a.threads, a.batch_size)
    print('Response diagnostics complete.')


if __name__ == '__main__':
    main()
