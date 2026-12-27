"""Frozen 40-member hindcasts and exploratory ensemble-size diagnostics."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from ocean_memory import metrics

SEEDS = tuple(range(42, 82))
CUBE = (34, 12, 22)
SIZES = (1, 5, 10, 20, 40)


def masks():
    leads = np.arange(2, 24)[None, :]
    seasons = np.arange(1, 13)[:, None]
    for name, lo, hi in metrics.BANDS:
        yield name, np.broadcast_to((leads >= lo) & (leads <= hi), (12, 22))
    origin = (seasons - leads) % 12 + 1
    for name, lo, hi in (("JAS_8-19", 8, 19), ("JAS_13-18", 13, 18)):
        yield name, (leads >= lo) & (leads <= hi) & (origin >= 7) & (origin <= 9)


def stats(pred, truth):
    s = metrics._cell_stats(pred, truth, np)
    return s['r'], s['rmse']


def aggregate(a, mask):
    x = a[mask]
    return float(np.mean(x)), int(np.count_nonzero(~np.isfinite(x)))


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: ('' if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v) for k, v in row.items()})


def merge_original(replayed, old, tolerance=1e-4):
    """Verify historical replay, then retain the archived five forecasts verbatim."""
    error = float(np.max(np.abs(replayed[:5].astype('float64') - old.astype('float64'))))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError('Historical replay failed')
    return np.concatenate((old, replayed[5:]), axis=0), error


def predict(root, previous, data, threads=4, batch_size=32):
    from ocean import data as ocean_data, train
    from ocean_memory import evaluate, select
    from scripts import memory_members
    out = root / 'members' / 'eval'
    evaluate.ensure_absent(out)
    select.require(select.check_int(threads) and select.check_int(batch_size), 'Invalid threads or batch size')
    train.configure_cpu(threads)
    frozen = memory_members.verify_freeze(root, previous)
    select.require(frozen['seeds'] == list(SEEDS) and frozen['models'] == ['B', 'C'], 'Unexpected freeze')
    audit = select.strict_json(previous / 'metadata' / 'audit.json')
    select.require(audit.get('seeds') == list(range(42, 47)) and {'B', 'C'} <= set(audit['models']), 'Unexpected old audit')
    old_freeze_sha = select.signed_file(previous / 'freeze.json', audit['artifact_digests'], 'freeze_sha256')
    select.require(old_freeze_sha == frozen['previous']['freeze_sha256'], 'Previous audit freeze differs from member freeze')
    old_selection_sha = select.signed_file(previous / 'selection.json', audit['artifact_digests'], 'selection_sha256')
    select.require(old_selection_sha == frozen['previous']['selection_sha256'], 'Previous audit selection differs from freeze')
    old_path = previous / 'eval' / 'predictions.npz'
    old_sha = select.signed_file(old_path, audit['artifact_digests'], 'predictions_sha256')
    with np.load(old_path, allow_pickle=False) as f:
        old = {k: np.array(f[k]) for k in ('B', 'C', 'Ham', 'truth')}
    for k in old:
        expected = (5,) + CUBE if k in ('B', 'C') else CUBE
        select.require(old[k].shape == expected and np.isfinite(old[k]).all(), 'Invalid historical archive')
    source = evaluate.verify_godas_sources(data)
    archive = ocean_data.load_archive(data, 'GODAS')
    issues = ocean_data.make_issues(archive, 2, 36, months=3)
    truth = evaluate.check_truth(archive, issues, old['truth'])
    arrays = {'Ham': old['Ham'], 'truth': truth}
    replay = {}
    for name in ('B', 'C'):
        cubes = []
        for seed in SEEDS:
            path = (previous / 'refit' / name / str(seed) / 'model.pt' if seed <= 46 else
                    root / 'members' / 'fit' / name / str(seed) / 'model.pt')
            select.digest(path, frozen['weights'][name][str(seed)])
            model = evaluate.checked_model(path, name, 'full')
            cubes.append(train.evaluate_cube(model, ocean_data, archive, issues, batch_size))
        arrays[name], error = merge_original(np.stack(cubes), old[name])
        probe = root / 'members' / 'fit' / name / '42' / 'model.pt'
        select.digest(probe, frozen['replay42'][name]['model_sha256'])
        model = evaluate.checked_model(probe, name, 'full')
        probe_cube = train.evaluate_cube(model, ocean_data, archive, issues, batch_size)
        probe_error = float(np.max(np.abs(probe_cube.astype('float64') - old[name][0].astype('float64'))))
        select.require(np.isfinite(probe_error) and probe_error <= 1e-4, 'Seed 42 probe failed')
        replay[name] = {'old_max_abs': error, 'probe_max_abs': probe_error}
    select.require(all(np.isfinite(x).all() for x in arrays.values()), 'Nonfinite predictions')
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    out.mkdir(parents=True, exist_ok=False)
    select.publish(out / 'predictions.npz', payload.getvalue())
    summary = {'seeds': list(SEEDS), 'models': ['B', 'C'], 'weights': frozen['weights'],
               'freeze_sha256': select.digest(root / 'members' / 'freeze.json'),
               'previous_audit_sha256': select.digest(previous / 'metadata' / 'audit.json'),
               'previous_predictions_sha256': old_sha, 'godas_source_hashes': source,
               'godas_data_sha256': train.archive_digest(archive)['sha256'],
               'predictions_sha256': select.digest(out / 'predictions.npz'),
               'code_sha256': {p: select.digest(select.REPO / p) for p in (
                   'scripts/score_memory_members.py', 'scripts/memory_members.py',
                   'ocean_memory/evaluate.py', 'ocean_memory/select.py',
                   'ocean_memory/controls.py', 'ocean/train.py', 'ocean/data.py',
                   'ocean/models.py')},
               'probe_weights': {n: frozen['replay42'][n]['model_sha256'] for n in ('B', 'C')},
               'shapes': {k: list(v.shape) for k, v in arrays.items()}, 'replay': replay,
               'replay_tolerance': 1e-4, 'threads': threads, 'batch_size': batch_size}
    select.publish(out / 'summary.json', select.json_bytes(summary))


def bootstrap_all(a, b, truth, band_masks, indices):
    """Paired three-year circular blocks, shared across every comparison."""
    values = {name: [[], []] for name, _ in band_masks}
    def cell(x, y):
        diff = x - y
        rmse = np.sqrt(np.mean(diff * diff, axis=1))
        xc = x - x.mean(axis=1, keepdims=True)
        yc = y - y.mean(axis=1, keepdims=True)
        den = np.sqrt(np.mean(xc*xc, axis=1)*np.mean(yc*yc, axis=1))
        constant = np.all(x == x[:, :1], axis=1) | np.all(y == y[:, :1], axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.where((den > 0) & ~constant, np.clip(np.mean(xc*yc, axis=1)/den, -1, 1), np.nan)
        return r, rmse
    for start in range(0, len(indices), 100):
        idx = indices[start:start+100]
        ar, ae = cell(a[idx], truth[idx]); br, be = cell(b[idx], truth[idx])
        for name, mask in band_masks:
            values[name][0].extend(np.mean((ar-br)[:,mask], axis=1))
            values[name][1].extend(np.mean((ae-be)[:,mask], axis=1))
    result = {}
    for name, pair in values.items():
        results = []
        for raw in pair:
            x = np.asarray(raw); bad = int((~np.isfinite(x)).sum())
            valid = x[np.isfinite(x)]
            ci = (float('nan'), float('nan')) if not valid.size else tuple(np.percentile(valid, [2.5, 97.5]))
            results.append((ci, bad))
        result[name] = results
    return result


def score(root, out, n_boot=10000, seed=20261226):
    from ocean_memory import select
    evaluate_path = root / 'members' / 'eval'
    summary = select.strict_json(evaluate_path / 'summary.json')
    select.signed_file(evaluate_path / 'predictions.npz', summary, 'predictions_sha256')
    freeze_path = root / 'members' / 'freeze.json'
    select.signed_file(freeze_path, summary, 'freeze_sha256')
    frozen = select.strict_json(freeze_path)
    if frozen.get('seeds') != list(SEEDS) or frozen.get('models') != ['B', 'C']:
        raise ValueError('Unexpected frozen seed or model order')
    if summary.get('seeds') != list(SEEDS) or summary.get('models') != ['B', 'C']:
        raise ValueError('Unexpected evaluation manifest')
    weights = frozen.get('weights')
    if not isinstance(weights, dict) or set(weights) != {'B', 'C'} or summary.get('weights') != weights:
        raise ValueError('Evaluation and frozen weights differ')
    for mapping in weights.values():
        if (not isinstance(mapping, dict) or set(mapping) != {str(i) for i in SEEDS}
                or not all(isinstance(sha, str) and len(sha) == 64 and
                           all(c in '0123456789abcdef' for c in sha) for sha in mapping.values())):
            raise ValueError('Invalid member weight digests')
    with np.load(evaluate_path / 'predictions.npz', allow_pickle=False) as f:
        if set(f.files) != {'B', 'C', 'Ham', 'truth'} or len(f.files) != 4:
            raise ValueError('Unexpected prediction keys')
        arrays = {k: np.array(f[k], dtype=np.float64) for k in f.files}
    for name, a in arrays.items():
        if a.shape != ((40,) + CUBE if name in ('B', 'C') else CUBE) or not np.isfinite(a).all():
            raise ValueError('Invalid prediction array')
    if n_boot < 1: raise ValueError('n_boot must be positive')
    if out.exists() or out.is_symlink(): raise FileExistsError(out)
    truth, ham = arrays['truth'], arrays['Ham']
    band_masks = list(masks())
    groups, size_rows, signs, leads, comparisons = [], [], [], [], []
    hstats = stats(ham, truth)
    for k in SIZES:
        per = {}
        for model in ('B', 'C'):
            per[model] = [stats(arrays[model][i:i+k].mean(axis=0), truth) for i in range(0, 40, k)]
        for band, mask in band_masks:
            for model in ('B', 'C'):
                for metric, idx in (('r', 0), ('rmse', 1)):
                    aggregates = [aggregate(s[idx], mask) for s in per[model]]
                    vals = [item[0] for item in aggregates]
                    base = [aggregate(stats(arrays[model][i:i+5].mean(axis=0), truth)[idx], mask)[0] for i in range(0,40,5)]
                    size_rows.append(dict(model=model, band=band, k=k, metric=metric, n_groups=len(vals), mean=float(np.mean(vals)), minimum=float(np.min(vals)), maximum=float(np.max(vals)), delta_vs_5_mean=float(np.mean(vals)-np.mean(base)), n_undefined=sum(not np.isfinite(v) for v in vals), n_cell_undefined=sum(item[1] for item in aggregates)))
            if k == 5:
                for pair in ('B-Ham', 'C-B'):
                    deltas = []
                    for i in range(8):
                        a = per['B' if pair == 'B-Ham' else 'C'][i]
                        b = hstats if pair == 'B-Ham' else per['B'][i]
                        dr, nr = aggregate(a[0]-b[0], mask); de, ne = aggregate(a[1]-b[1], mask)
                        groups.append(dict(pair=pair, band=band, group=i+1, seed_start=42+5*i, seed_end=46+5*i, delta_r=dr, delta_rmse=de, n_cells=int(mask.sum()), n_r_undefined=nr, n_rmse_undefined=ne))
                        deltas.append((dr, de))
                    both_better = sum(dr > 0 and de < 0 for dr, de in deltas)
                    both_worse = sum(dr < 0 and de > 0 for dr, de in deltas)
                    for j, metric in enumerate(('delta_r', 'delta_rmse')):
                        x = np.array([d[j] for d in deltas]); finite = np.isfinite(x)
                        signs.append(dict(pair=pair, band=band, metric=metric, positive=int((x>0).sum()), negative=int((x<0).sum()), zero=int((x==0).sum()), undefined=int((~finite).sum()), minimum=float(np.min(x)), maximum=float(np.max(x)), mean=float(np.mean(x)), both_better=both_better, both_worse=both_worse))
    forecasts = {'B40': arrays['B'].mean(axis=0), 'C40': arrays['C'].mean(axis=0), 'B5': arrays['B'][:5].mean(axis=0), 'C5': arrays['C'][:5].mean(axis=0), 'Ham': ham}
    for name in ('B40', 'C40', 'Ham'):
        r, e = stats(forecasts[name], truth)
        for lead in range(2,24):
            mask = np.zeros((12,22), bool); mask[:,lead-2] = True
            rv, nr = aggregate(r, mask); ev, ne = aggregate(e, mask)
            leads.append(dict(model=name, lead=lead, r=rv, rmse=ev, n_cells=12, n_r_undefined=nr, n_rmse_undefined=ne))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, 34, size=(n_boot, 12))
    indices = ((starts[:,:,None] + np.arange(3)) % 34).reshape(n_boot, 36)[:,:34]
    for a, b in (('B40','Ham'), ('C40','B40'), ('B40','B5'), ('C40','C5')):
        ar, ae = stats(forecasts[a],truth); br, be = stats(forecasts[b],truth)
        intervals = bootstrap_all(forecasts[a], forecasts[b], truth, band_masks, indices)
        for band, mask in band_masks:
            dr, nr = aggregate(ar-br, mask); de, ne = aggregate(ae-be, mask)
            (rci, rn), (eci, en) = intervals[band]
            wins = mask & (ar > br) & (ae < be)
            lead_wins = 0
            for col in range(22):
                lm = mask[:,col]
                if (lm.any() and np.mean(ar[lm, col]) > np.mean(br[lm, col])
                        and np.mean(ae[lm, col]) < np.mean(be[lm, col])):
                    lead_wins += 1
            comparisons.append(dict(model=a, reference=b, band=band, delta_r=dr, delta_rmse=de, r_lo=rci[0], r_hi=rci[1], rmse_lo=eci[0], rmse_hi=eci[1], n_boot=n_boot, r_undefined_boot=rn, rmse_undefined_boot=en, lead_wins=lead_wins, lead_total=int(mask.any(axis=0).sum()), cell_wins=int(wins.sum()), n_cells=int(mask.sum()), n_r_undefined=nr, n_rmse_undefined=ne))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (('groups.csv',groups), ('signs.csv',signs), ('sizes.csv',size_rows), ('leads.csv',leads), ('comparisons.csv',comparisons)):
        write_csv(out/name, list(rows[0]), rows)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('predict'); a.add_argument('--root', required=True, type=Path); a.add_argument('--previous', required=True, type=Path); a.add_argument('--data', required=True, type=Path); a.add_argument('--threads', type=int, default=4); a.add_argument('--batch-size', type=int, default=32)
    b = sub.add_parser('score'); b.add_argument('--root', required=True, type=Path); b.add_argument('--out', required=True, type=Path); b.add_argument('--n-boot', type=int, default=10000); b.add_argument('--seed', type=int, default=20261226)
    x = p.parse_args()
    if x.command == 'predict': predict(x.root,x.previous,x.data,x.threads,x.batch_size)
    else: score(x.root,x.out,x.n_boot,x.seed)

if __name__ == '__main__': main()
