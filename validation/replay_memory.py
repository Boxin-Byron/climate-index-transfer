"""Read-only independent audit of ocean-memory development and hindcasts."""

import argparse
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys


REPO = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(42, 47))
D = ('D0', 'D1', 'D2', 'D3')
MODELS = D + ('B0', 'BU', 'C2', 'B', 'C')
LABELS = D + ('Dalt', 'B0', 'BU', 'C2', 'BR', 'CR', 'BH', 'CH')
STEPS = (0, 24, 72, 144, 240)
CORE = {'ocean/__init__.py', 'ocean/data.py', 'ocean/models.py', 'ocean/train.py'}
DEV_SHAPE = (23, 12, 22)
FINAL_SHAPE = (34, 12, 22)
DEV_COUNTS = {'cmip5_train': 35469, 'soda_dev_train': 861, 'soda_dev_val': 297}
ARRAY_NAMES = ('fields', 'labels', 'wet', 'lat', 'lon')
REPLAY_TOL = 1e-4
CSV_TOL = 1e-8


def need(condition, issue):
    if not condition:
        raise ValueError(issue)


def same(a, b, issue):
    need(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), issue)


def close(actual, expected, issue, tol=CSV_TOL):
    need(math.isfinite(float(actual)) and math.isfinite(float(expected))
         and abs(float(actual) - float(expected)) <= tol, issue)


def regular(path):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size > 0,
         f'missing or invalid {path.name}')


def hash_file(path):
    regular(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def signed(path, expected):
    need(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected), 'invalid SHA-256')
    actual = hash_file(path)
    need(actual == expected, f'digest mismatch {path.name}')
    return actual


def json_file(path):
    regular(path)

    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), 'duplicate JSON key')
        return obj

    obj = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    need(isinstance(obj, dict), 'expected JSON object')
    json.dumps(obj, allow_nan=False)
    return obj


def directories(path, names):
    need(path.is_dir() and not path.is_symlink(), 'missing job directory')
    entries = list(path.iterdir())
    need({p.name for p in entries} == set(names)
         and all(p.is_dir() and not p.is_symlink() for p in entries), 'unexpected job directory')


def arrays(path, shapes):
    import numpy as np

    regular(path)
    with np.load(path, allow_pickle=False) as content:
        need(len(content.files) == len(shapes) and set(content.files) == set(shapes), 'invalid archive keys')
        result = {}
        for key, shape in shapes.items():
            value = content[key]
            need(value.shape == shape and value.dtype.kind == 'f' and np.isfinite(value).all(),
                 f'invalid numeric array {key}')
            result[key] = value
    return result


def rows_by(path, keys):
    regular(path)
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        need(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), 'invalid CSV header')
        result = {}
        for row in reader:
            need(None not in row and all(v is not None for v in row.values()), 'malformed CSV row')
            key = tuple(row[k] for k in keys)
            need(key not in result, 'duplicate CSV row')
            result[key] = row
    return result


def compare_row(row, expected):
    for key, value in expected.items():
        if isinstance(value, float):
            if math.isnan(value):
                need(row[key] == 'nan', f'CSV mismatch {key}')
            else:
                close(row[key], value, f'CSV mismatch {key}')
        else:
            need(row[key] == str(value), f'CSV mismatch {key}')


def schedule(model):
    return ((2, 4, 8, 12) if model in D else (4,),
            ('full', 'head') if model in D + ('B', 'C') else ('full',))


def config(epochs):
    return dict(months=3, pre_epochs=max(epochs), pre_checkpoints=list(epochs),
                ft_steps=list(STEPS), batch_size=32, pre_lr=0.0004, ft_lr=0.0001,
                weight_decay=0.001, grad_clip=1.0, cmip5_train_range=[2, 141],
                soda_dev_train_range=[2, 72], soda_dev_val_range=[77, 100],
                soda_refit_range=[2, 100])


def hash_lines(lines):
    return hashlib.sha256(''.join(lines).encode('utf-8')).hexdigest()


def code_check(mapping, code_digest, repo, model=None):
    required = CORE.copy()
    if model is not None:
        family = 'models' if model in D else 'controls'
        required.update(('ocean_memory/__init__.py', 'ocean_memory/training.py', f'ocean_memory/{family}.py'))
    need(required <= set(mapping), 'incomplete code manifest')
    for path, sha in mapping.items():
        need(re.fullmatch(r'(ocean|ocean_memory)/[a-zA-Z0-9_]+\.py', path), 'invalid code path')
        signed(repo / path, sha)
    same(code_digest, hash_lines(f'{k}:{mapping[k]}\n' for k in sorted(mapping)), 'code digest mismatch')


def data_check(record, expected_counts, expected_names):
    need(set(record) == {'archives', 'issue_counts', 'sha256'}, 'invalid data manifest')
    same(record['issue_counts'], expected_counts, 'unexpected issue counts')
    archive_map = record['archives']
    need(set(archive_map) == set(expected_names), 'unexpected input archive')
    for name, archive in archive_map.items():
        n, r = {'CMIP5': (21, 141), 'SODA': (1, 100), 'GODAS': (1, 36)}[name]
        shapes = ((n, r * 12 + 24, 2, 24, 72), (n, r, 12), (n, 2, 24, 72), (24,), (72,))
        need(set(archive) == {'name', 'arrays', 'sha256'} and archive['name'] == name
             and set(archive['arrays']) == set(ARRAY_NAMES), 'invalid archive manifest')
        lines = [f'archive={name}\n']
        # The archive loader stores both coordinates as float32 after checking
        # the NetCDF coordinate values in float64.
        for key, shape, dtype in zip(ARRAY_NAMES, shapes, ('float32', 'float32', 'bool', 'float32', 'float32')):
            entry = archive['arrays'][key]
            need(set(entry) == {'shape', 'dtype', 'sha256'} and entry['dtype'] == dtype
                 and re.fullmatch('[0-9a-f]{64}', entry['sha256']), 'invalid array metadata')
            same(entry['shape'], list(shape), 'invalid archive shape')
            lines.append(f'{key}:{list(shape)}:{dtype}:{entry["sha256"]}\n')
        same(archive['sha256'], hash_lines(lines), 'archive digest mismatch')
    lines = [f'archive:{k}:{archive_map[k]["sha256"]}\n' for k in sorted(archive_map)]
    lines += [f'issues:{k}:{expected_counts[k]}\n' for k in sorted(expected_counts)]
    same(record['sha256'], hash_lines(lines), 'data digest mismatch')


def telemetry(done):
    for key in ('params', 'threads'):
        need(type(done[key]) is int and done[key] > 0, 'invalid job count')
    need(type(done['elapsed_sec']) in (int, float) and done['elapsed_sec'] >= 0, 'invalid elapsed time')


def development_statistics(pred, truth):
    import numpy as np

    errors = pred.astype(np.float64) - truth
    return np.sqrt(np.sum(errors * errors, axis=-3) / truth.shape[0])


def pearson(pred, truth):
    import numpy as np

    # Removing a common reference keeps constant or nearly constant values stable.
    p = pred - pred[0]
    o = truth - truth[0]
    p -= p.mean(axis=0)
    o -= o.mean(axis=0)
    denominator = np.sqrt(np.sum(p * p, axis=0) * np.sum(o * o, axis=0))
    r = np.full(denominator.shape, np.nan)
    np.divide(np.sum(p * o, axis=0), denominator, out=r, where=denominator > 0)
    return np.clip(r, -1., 1.)


def ranked(rows):
    winner = min((key for key in rows if key[0] in D),
                 key=lambda k: (rows[k], k[1], k[3], k[2] != 'head', k[0]))
    model, epoch, mode, step = winner
    runs = {name: dict(model=name, epoch=epoch, mode=mode, step=step) for name in D}
    runs['Dalt'] = dict(model=model, epoch=epoch, mode='head' if mode == 'full' else 'full', step=step)
    for label in LABELS[5:]:
        base = label if label in ('B0', 'BU', 'C2') else label[0]
        runs[label] = dict(model=base, epoch=4, mode='head' if label in ('BH', 'CH') else 'full', step=72)
    return winner, runs


def selection_audit(root, previous, repo=REPO):
    """Validate every current development job before accessing OLD development receipts."""
    import numpy as np

    need(root.resolve() != previous.resolve(), 'run directories overlap')
    directories(root / 'dev', MODELS)
    sel = json_file(root / 'selection.json')
    same(sel['seeds'], list(SEEDS), 'wrong selection seeds')
    same(sel['schema_version'], 1, 'unknown selection schema')
    signed(root / 'dev_summary.csv', sel['dev_summary_sha256'])
    table = rows_by(root / 'dev_summary.csv', ('model', 'epoch', 'mode', 'step'))
    records, parameters, file_map, receipt_map, data, truth = {}, {}, {}, {}, None, None
    for model in MODELS:
        epochs, modes = schedule(model)
        directories(root / 'dev' / model, map(str, SEEDS))
        receipt_map[model] = {}
        records[model] = []
        for seed in SEEDS:
            prefix = f'dev/{model}/{seed}'
            directory = root / prefix
            done = json_file(directory / 'done.json')
            for key, value in dict(stage='develop', model=model, seed=seed, epochs=list(epochs),
                                   modes=list(modes), steps=list(STEPS), config=config(epochs)).items():
                same(done[key], value, f'development {key} mismatch')
            telemetry(done)
            same(done['trainable'], done['params'], 'invalid default trainable count')
            mode_train = done['mode_trainable']
            need(set(mode_train) == set(modes) and mode_train['full'] == done['params']
                 and ('head' not in modes or type(mode_train['head']) is int
                      and 0 < mode_train['head'] < done['params']), 'invalid transfer counts')
            parameters.setdefault(model, done['params'])
            same(parameters[model], done['params'], 'inconsistent parameter count')
            data_check(done['data_digest'], DEV_COUNTS, ('CMIP5', 'SODA'))
            if data is None:
                data = done['data_digest']
            same(data, done['data_digest'], 'development data differs across jobs')
            same(done['data_sha256'], {k: v['sha256'] for k, v in data['archives'].items()}, 'data SHA mismatch')
            code_check(done['code_sha256'], done['code_digest'], repo, model)
            pre = done['pre_sha256']
            need(set(pre) == {str(e) for e in epochs}, 'incorrect checkpoint set')
            for epoch in epochs:
                name = f'pre{epoch:02d}.pt'
                file_map[f'{prefix}/{name}'] = signed(directory / name, pre[str(epoch)])
            file_map[f'{prefix}/done.json'] = hash_file(directory / 'done.json')
            file_map[f'{prefix}/dev.npz'] = signed(directory / 'dev.npz', done['dev_sha256'])
            receipt_map[model][str(seed)] = dict(done_sha256=file_map[f'{prefix}/done.json'],
                                                 dev_sha256=done['dev_sha256'], pre_sha256=pre)
            dims = (len(epochs), len(modes), len(STEPS))
            arr = arrays(directory / 'dev.npz', dict(pred=dims + DEV_SHAPE, truth=DEV_SHAPE,
                                                        fit_rmse=dims, val_rmse=dims))
            if truth is None:
                truth = arr['truth'].astype(np.float64)
                need(np.all(truth == truth[..., :1]) and np.all(np.ptp(truth, axis=0) > 0), 'invalid SODA truth')
            need(np.array_equal(arr['truth'], truth), 'SODA truth differs across jobs')
            cells = development_statistics(arr['pred'], truth)
            need(np.all(arr['fit_rmse'] >= 0) and np.all(arr['val_rmse'] >= 0)
                 and np.max(np.abs(cells.mean(axis=(-2, -1)) - arr['val_rmse'])) <= 1e-7,
                 'development recorded RMSE mismatch')
            if len(modes) == 2:
                need(np.array_equal(arr['pred'][:, 0, 0], arr['pred'][:, 1, 0])
                     and np.array_equal(arr['fit_rmse'][:, 0, 0], arr['fit_rmse'][:, 1, 0]), 'step-zero modes differ')
            records[model].append((done, arr, cells))
    checks = {'files': file_map, 'dev_artifacts': receipt_map, 'params': parameters, 'data_digest': data,
              'data_sha256': {k: v['sha256'] for k, v in data['archives'].items()},
              'truth_sha256': hashlib.sha256(np.asarray(truth, dtype='<f4').tobytes()).hexdigest()}
    for key, value in checks.items():
        same(sel[key], value, f'selection {key} mismatch')
    old_replays = historical_development(previous, sel, records, repo, truth)
    choices = {}
    summary_rows = {}
    for model, jobs in records.items():
        epochs, modes = schedule(model)
        cells = np.stack([job[2] for job in jobs])
        fits = np.stack([job[1]['fit_rmse'].astype(np.float64) for job in jobs])
        predictions = np.stack([job[1]['pred'].astype(np.float64) for job in jobs])
        for ei, epoch in enumerate(epochs):
            for mi, mode in enumerate(modes):
                for si, step in enumerate(STEPS):
                    key = model, epoch, mode, step
                    location = (slice(None), ei, mi, si)
                    f, v = fits[location], cells[location].mean(axis=(1, 2))
                    prev = max(0, si - 1)
                    fp, vp = fits[:, ei, mi, prev], cells[:, ei, mi, prev].mean(axis=(1, 2))
                    f0, v0 = fits[:, ei, mi, 0], cells[:, ei, mi, 0].mean(axis=(1, 2))
                    ensemble = predictions[location].mean(axis=0)
                    ens_rmse = development_statistics(ensemble, truth)
                    ens_r = pearson(ensemble, truth)
                    row = dict(mean_fit_rmse=float(f.mean()), mean_fit_change_prev=float((f - fp).mean()),
                               mean_val_change_prev=float((v - vp).mean()),
                               fit_down_val_up_prev=int(np.sum((f < fp) & (v > vp))),
                               fit_down_val_up_from_zero=int(np.sum((f < f0) & (v > v0))), n_seeds=5,
                               replay_max_abs=float(old_replays[model][:, si].max())
                               if model in old_replays and mode == 'full' else '')
                    for band, span in (('all', slice(None)), ('8_19', slice(6, 18)), ('13_23', slice(11, 22))):
                        row[f'mean_seed_val_rmse_{band}'] = float(cells[location][..., span].mean(axis=(1, 2)).mean())
                        row[f'ensemble_val_rmse_{band}'] = float(ens_rmse[:, span].mean())
                        correlations = ens_r[:, span]
                        row[f'ensemble_val_r_{band}'] = float(correlations.mean()) if np.isfinite(correlations).all() else ''
                    choices[key] = row['mean_seed_val_rmse_all']
                    summary_rows[key] = row
    winner, runs = ranked(choices)
    same(sel['primary'], winner[0], 'incorrect primary')
    same(sel['runs'], runs, 'incorrect deployment')
    need(len(table) == len(choices) == 195, 'incomplete development summary')
    for key, row in summary_rows.items():
        model, epoch, mode, step = key
        row['primary'] = key == winner
        row['deployments'] = '|'.join(label for label in LABELS if runs[label] ==
                                      dict(model=model, epoch=epoch, mode=mode, step=step))
        compare_row(table[(model, str(epoch), mode, str(step))], row)
    return sel, max(float(a.max()) for a in old_replays.values())


def historical_development(previous, sel, records, repo, truth):
    import numpy as np

    audit_path = previous / 'metadata' / 'audit.json'
    signed(audit_path, sel['previous_audit_sha256'])
    audit = json_file(audit_path)
    need(all(audit['reviews'][k] is True for k in ('selection_passed', 'final_passed', 'scores_pass', 'physics_pass')),
         'previous audit did not pass')
    same(audit['seeds'], list(SEEDS), 'wrong previous audit seeds')
    previous_path = previous / 'selection.json'
    signed(previous_path, sel['previous_selection_sha256'])
    same(sel['previous_selection_sha256'], audit['artifact_digests']['selection_sha256'], 'old selection signature mismatch')
    old = json_file(previous_path)
    same(old['seeds'], list(SEEDS), 'wrong previous selection seeds')
    same(old['truth_sha256'], sel['truth_sha256'], 'old truth digest differs')
    same(old['digests']['data'], sel['data_digest'], 'previous input data differs')
    same(old['digests']['data']['sha256'], audit['artifact_digests']['data_digest_sha256'], 'old data signature mismatch')
    code = old['digests']['code']
    # The historical selection also records ocean/select.py. The training digest covers the four core files.
    core = {k: code[k] for k in CORE}
    code_sha = old['digests']['code_digest']
    code_check(core, code_sha, repo)
    same(audit['code_fingerprints']['core_code_digest'], code_sha, 'old code signature mismatch')
    old_receipts = {}
    replays = {}
    for model in ('B', 'C'):
        chosen = old['chosen'][model]
        need(chosen['epoch'] == 4 and chosen['step'] == 72, 'old deployment was not 4/72')
        old_receipts[model] = {}
        errors = []
        for seed, (new_done, new, _) in zip(SEEDS, records[model]):
            prefix = f'dev/{model}/{seed}'
            directory = previous / prefix
            receipts = {k: signed(directory / k, old['digests']['dev'][f'{prefix}/{k}'])
                        for k in ('done.json', 'dev.npz', 'pre04.pt')}
            old_receipts[model][str(seed)] = receipts
            done = json_file(directory / 'done.json')
            for key, value in dict(stage='develop', model=model, seed=seed, config=config((4, 8, 12)),
                                   code_sha256=core, code_digest=code_sha, data_digest=sel['data_digest'],
                                   sha256=receipts['dev.npz']).items():
                same(done[key], value, f'old development {key} mismatch')
            need(done['pre_sha256']['4'] == receipts['pre04.pt'] == new_done['pre_sha256']['4']
                 and new_done['previous_done_sha256'] == receipts['done.json'], 'old checkpoint lineage mismatch')
            old_arr = arrays(directory / 'dev.npz', {'pred': (3, 5) + DEV_SHAPE, 'truth': DEV_SHAPE})
            need(np.array_equal(old_arr['truth'], truth), 'old development labels differ')
            old_scores = development_statistics(old_arr['pred'], truth).mean(axis=(-2, -1))
            for ei, epoch in enumerate((4, 8, 12)):
                for si, step in enumerate(STEPS):
                    close(done['dev_rmse'][str(epoch)][str(step)], old_scores[ei, si], 'old development RMSE mismatch', 1e-7)
            delta = np.max(np.abs(old_arr['pred'][0].astype(np.float64) - new['pred'][0, 0]), axis=(1, 2, 3))
            need(float(delta.max()) <= REPLAY_TOL, 'previous development replay mismatch')
            errors.append(delta)
        replays[model] = np.stack(errors)
    same(sel['previous_dev_artifacts'], old_receipts, 'old receipts mismatch')
    return replays


def load_model(path, model, mode):
    import torch

    adapter = importlib.import_module('ocean_memory.models' if model in D else 'ocean_memory.controls')
    network = adapter.build(model, months=3).cpu()
    weights = torch.load(path, map_location='cpu', weights_only=True)
    expected = network.state_dict()
    need(isinstance(weights, dict) and set(weights) == set(expected), 'invalid state keys')
    for name, tensor in weights.items():
        need(torch.is_tensor(tensor) and tensor.dtype == expected[name].dtype
             and tensor.shape == expected[name].shape and bool(torch.isfinite(tensor).all()), 'invalid state tensor')
    network.load_state_dict(weights, strict=True)
    adapter.set_transfer(network, mode)
    return network.eval()


def freeze_audit(root, sel, repo):
    import torch

    frozen = json_file(root / 'freeze.json')
    selection_sha = hash_file(root / 'selection.json')
    for key in ('primary', 'seeds', 'runs', 'dev_summary_sha256', 'previous_audit_sha256', 'previous_selection_sha256'):
        same(frozen[key], sel[key], f'freeze {key} mismatch')
    same(frozen['selection_sha256'], selection_sha, 'freeze selection digest mismatch')
    same(frozen['schema_version'], 1, 'unknown freeze schema')
    code_paths = CORE | {'ocean/select.py', 'ocean_memory/__init__.py', 'ocean_memory/select.py',
                         'ocean_memory/evaluate.py', 'ocean_memory/training.py', 'ocean_memory/controls.py',
                         'ocean_memory/models.py'}
    directories(root / 'refit', LABELS)
    networks = {}
    all_receipts = {}
    for label in LABELS:
        entry = sel['runs'][label]
        model, epoch, mode, step = (entry[k] for k in ('model', 'epoch', 'mode', 'step'))
        directories(root / 'refit' / label, map(str, SEEDS))
        all_receipts[label] = {}
        for seed in SEEDS:
            directory = root / 'refit' / label / str(seed)
            path = directory / 'model.pt'
            done = json_file(directory / 'done.json')
            telemetry(done)
            for key, expected in dict(stage='refit', label=label, seed=seed, config=config(schedule(model)[0]), **entry).items():
                same(done[key], expected, f'refit {key} mismatch')
            dev = sel['dev_artifacts'][model][str(seed)]
            receipt = dict(selection_sha256=selection_sha, dev_summary_sha256=sel['dev_summary_sha256'],
                           dev_done_sha256=dev['done_sha256'], dev_npz_sha256=dev['dev_sha256'],
                           pre_sha256=dev['pre_sha256'][str(epoch)])
            for key, expected in receipt.items():
                same(done[key], expected, f'refit {key} mismatch')
            data_check(done['data_digest'], {'soda_refit': 1197}, ('SODA',))
            same(done['data_digest']['archives']['SODA'], sel['data_digest']['archives']['SODA'], 'refit input mismatch')
            same(done['data_sha256'], {'SODA': sel['data_sha256']['SODA']}, 'refit data SHA mismatch')
            code_check(done['code_sha256'], done['code_digest'], repo, model)
            dev_dir = root / 'dev' / model / str(seed)
            dev_done = json_file(dev_dir / 'done.json')
            same(done['code_sha256'], dev_done['code_sha256'], 'refit source mismatch')
            code_paths.update(done['code_sha256'])
            weight_sha = signed(path, done['model_sha256'])
            network = load_model(path, model, mode)
            params = sum(p.numel() for p in network.parameters())
            trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
            need(params == done['params'] == sel['params'][model] and trainable == done['trainable'] ==
                 dev_done['mode_trainable'][mode] and (trainable == params if mode == 'full' else 0 < trainable < params),
                 'refit parameter budget mismatch')
            if mode == 'head' or step == 0:
                pre = load_model(dev_dir / f'pre{epoch:02d}.pt', model, mode).state_dict()
                names = [name for name, p in network.named_parameters() if not p.requires_grad]
                names += [name for name, _ in network.named_buffers()]
                if step == 0:
                    names = list(pre)
                state = network.state_dict()
                need(all(torch.equal(state[k], pre[k]) for k in names if k in state), 'locked refit state changed')
            all_receipts[label][str(seed)] = dict(receipt, done_sha256=hash_file(directory / 'done.json'),
                                                    model_sha256=weight_sha, params=params, trainable=trainable)
            networks[(label, seed)] = network
    same(frozen['refit'], all_receipts, 'freeze refit receipts mismatch')
    same(frozen['code_sha256'], {k: hash_file(repo / k) for k in code_paths}, 'freeze code mismatch')
    return frozen, networks


def calendar_indices():
    """Independent absolute month derivation, iterating over target years and months."""
    import numpy as np

    origin = np.empty(FINAL_SHAPE, dtype=np.int64)
    for yr in range(1984, 2018):
        for month in range(1, 13):
            center = yr * 12 + month  # start month index is yr*12+month-1
            for lead in range(2, 24):
                origin[yr - 1984, month - 1, lead - 2] = center - lead - 1980 * 12
    unique = np.unique(origin)
    need(np.array_equal(unique, np.arange(26, 455)) and unique.size == 429, 'wrong GODAS origin support')
    slots = np.searchsorted(unique, origin)
    return unique, slots


def raw_forecast(network, archive, origins, slots, batch_size):
    import numpy as np
    import torch

    chunks = []
    with torch.no_grad():
        for offset in range(0, len(origins), batch_size):
            months = origins[offset:offset + batch_size]
            x = np.stack([archive.fields[0, i - 2:i + 1] for i in months])
            wet = np.repeat(archive.wet, len(months), axis=0)
            values = network(torch.from_numpy(x), torch.from_numpy(months % 12), torch.from_numpy(wet))
            result = values.detach().cpu().numpy()
            need(result.shape == (len(months), 22) and np.isfinite(result).all(), 'invalid independent forecast')
            chunks.append(result)
    raw = np.concatenate(chunks)
    return raw[slots, np.arange(22)]


def verify_raw_sources(data, repo):
    names = ('GODAS.input.36mon.1980_2015.nc', 'GODAS.label.12mn_3mv.1982_2017.nc')
    regular(data / 'verified.sha256')
    manifest = json_file(repo / 'docs' / 'zenodo-4646653.json')
    official = {}
    for item in manifest['files']:
        if item['key'] in names:
            need(item['key'] not in official, 'duplicate raw manifest entry')
            official[item['key']] = item
    checksum = {}
    for line in (data / 'verified.sha256').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            sha, target = line.split(None, 1)
            name = target.strip().lstrip('*').replace('\\', '/').split('/')[-1]
            if name in names:
                need(name not in checksum or checksum[name] == sha.lower(), 'conflicting raw checksum')
                checksum[name] = sha.lower()
    verified = {}
    for name in names:
        path = data / name
        sha = signed(path, checksum[name])
        md5 = hashlib.md5()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                md5.update(block)
        size = path.stat().st_size
        need(size == official[name]['size'] and f'md5:{md5.hexdigest()}' == official[name]['checksum'].lower(), 'raw source differs from manifest')
        verified[name] = dict(size=size, md5=md5.hexdigest(), sha256=sha)
    return verified


def raw_data_hash(archive):
    import numpy as np

    lines = ['archive=GODAS\n']
    for key in ARRAY_NAMES:
        value = np.ascontiguousarray(getattr(archive, key))
        digest = hashlib.sha256(f'shape={value.shape};dtype={value.dtype.str};'.encode('utf-8'))
        digest.update(memoryview(value).cast('B'))
        lines.append(f'{key}:{list(value.shape)}:{value.dtype}:{digest.hexdigest()}\n')
    return hash_lines(lines)


def final_audit(root, previous, data, threads=4, batch_size=32, repo=REPO):
    import numpy as np
    import torch
    from ocean.data import load_archive

    need(threads > 0 and batch_size > 0, 'invalid replay execution size')
    torch.set_num_threads(threads)
    sel, _ = selection_audit(root, previous, repo)
    frozen, networks = freeze_audit(root, sel, repo)
    # All 60 signed weights are loaded and verified before any historical hindcast is opened.
    summary = json_file(root / 'eval' / 'summary.json')
    same(summary['freeze_sha256'], hash_file(root / 'freeze.json'), 'evaluation signature mismatch')
    same(summary['primary'], sel['primary'], 'evaluation primary mismatch')
    same(summary['seeds'], list(SEEDS), 'evaluation seeds mismatch')
    same(summary['predictions_path'], 'eval/predictions.npz', 'evaluation archive path mismatch')
    signed(root / 'eval' / 'predictions.npz', summary['predictions_sha256'])
    shapes = {name: (5,) + FINAL_SHAPE for name in LABELS + ('B', 'C', 'Hu')}
    shapes.update({'Ham': FINAL_SHAPE, 'truth': FINAL_SHAPE})
    same(summary['shapes'], {k: list(v) for k, v in shapes.items()}, 'prediction shape receipt mismatch')
    current = arrays(root / 'eval' / 'predictions.npz', shapes)
    audit = json_file(previous / 'metadata' / 'audit.json')
    old_names = audit['models']
    need(len(set(old_names)) == len(old_names) and {'B', 'C', 'Hu'} <= set(old_names), 'old model names mismatch')
    historical_sha = audit['artifact_digests']['predictions_sha256']
    same(summary['previous_predictions_sha256'], historical_sha, 'old prediction signature mismatch')
    old_path = previous / 'eval' / 'predictions.npz'
    signed(old_path, historical_sha)
    old_shapes = {name: (5,) + FINAL_SHAPE for name in old_names}
    old_shapes.update({'Ham': FINAL_SHAPE, 'truth': FINAL_SHAPE})
    old = arrays(old_path, old_shapes)
    for key in ('truth', 'Ham', 'B', 'C', 'Hu'):
        need(np.array_equal(current[key], old[key]), f'old {key} predictions differ')
    same(summary['godas_source_hashes'], verify_raw_sources(data, repo), 'raw source digest mismatch')
    archive = load_archive(data, 'GODAS')
    same(summary['godas_data_sha256'], raw_data_hash(archive), 'raw GODAS data digest mismatch')
    need(archive.fields.shape == (1, 456, 2, 24, 72) and archive.labels.shape == (1, 36, 12), 'GODAS shape mismatch')
    truth = np.repeat(archive.labels[0, 2:36, :, None], 22, axis=2)
    need(np.array_equal(truth, current['truth']), 'GODAS labels differ pointwise')
    origins, slots = calendar_indices()
    max_error = 0.0
    for label in LABELS:
        for idx, seed in enumerate(SEEDS):
            result = raw_forecast(networks.pop((label, seed)), archive, origins, slots, batch_size)
            error = float(np.max(np.abs(result.astype(np.float64) - current[label][idx])))
            need(error <= REPLAY_TOL, f'independent forecast differs for {label}/{seed}')
            max_error = max(max_error, error)
            if label in ('BR', 'CR'):
                error = float(np.max(np.abs(result.astype(np.float64) - old[label[0]][idx])))
                need(error <= REPLAY_TOL, f'independent historical replay differs for {label}/{seed}')
                max_error = max(max_error, error)
    same(summary['replay_tolerance'], REPLAY_TOL, 'historical replay tolerance mismatch')
    for label in ('BR', 'CR'):
        delta = np.abs(current[label].astype(np.float64) - old[label[0]])
        need(float(delta.max()) <= REPLAY_TOL, 'historical prediction archives differ')
        close(summary['replay'][label]['max_abs'], delta.max(), 'replay maximum mismatch')
        same(summary['replay'][label]['n_points'], int(delta.size), 'replay point count mismatch')
    count = score_audit(root / 'scores', current, sel['primary'])
    return len(LABELS) * len(SEEDS), len(origins), max_error, count


BANDS = {'2-6': (2, 6), '7-12': (7, 12), '8-12': (8, 12), '8-19': (8, 19),
         '13-18': (13, 18), '19-23': (19, 23), '13-23': (13, 23), '2-23': (2, 23)}
SCORE_KEYS = ('r', 'rmse', 'bias', 'sd_ratio', 'obs_sd', 'nrmse', 'pred_sd', 'mse',
              'mse_bias2', 'mse_reg', 'mse_uncorr', 'mse_decomp_err')
UNDEFINED_KEYS = ('r', 'sd_ratio', 'nrmse')


def undefined_counts(stats, index):
    import numpy as np

    return {f'n_{metric}_undef': int(np.count_nonzero(np.isnan(stats[metric][index])))
            for metric in UNDEFINED_KEYS}


def skill_cells(pred, truth, axis=0):
    import numpy as np

    need(np.isfinite(pred).all() and np.isfinite(truth).all(), 'non-finite input forecast or truth')
    # Direct sample products across years, using population moments. Center relative
    # to the first sampled value so that repeated nonzero constants remain exact.
    pred_c = pred - np.expand_dims(np.take(pred, 0, axis=axis), axis=axis)
    truth_c = truth - np.expand_dims(np.take(truth, 0, axis=axis), axis=axis)
    pred_c -= np.mean(pred_c, axis=axis, keepdims=True)
    truth_c -= np.mean(truth_c, axis=axis, keepdims=True)
    p_sd = np.sqrt(np.mean(np.square(pred_c), axis=axis))
    o_sd = np.sqrt(np.mean(np.square(truth_c), axis=axis))
    valid_o = o_sd > 0
    valid_r = valid_o & (p_sd > 0)
    r = np.full(p_sd.shape, np.nan)
    np.divide(np.mean(pred_c * truth_c, axis=axis), p_sd * o_sd, out=r, where=valid_r)
    r = np.clip(r, -1., 1.)
    error = pred - truth
    bias = np.mean(error, axis=axis)
    mse = np.mean(np.square(error), axis=axis)
    rmse = np.sqrt(mse)
    sd_ratio = np.full(o_sd.shape, np.nan)
    nrmse = np.full(o_sd.shape, np.nan)
    np.divide(p_sd, o_sd, out=sd_ratio, where=valid_o)
    np.divide(rmse, o_sd, out=nrmse, where=valid_o)
    b2, reg, unc = bias ** 2, (p_sd - r * o_sd) ** 2, o_sd ** 2 * (1 - r ** 2)
    result = dict(r=r, rmse=rmse, bias=bias, sd_ratio=sd_ratio, obs_sd=o_sd,
                  nrmse=nrmse, pred_sd=p_sd, mse=mse, mse_bias2=b2, mse_reg=reg,
                  mse_uncorr=unc, mse_decomp_err=mse - (b2 + reg + unc))
    allowed_missing = {'r': ~valid_r, 'sd_ratio': ~valid_o, 'nrmse': ~valid_o,
                       'mse_reg': ~valid_r, 'mse_uncorr': ~valid_r, 'mse_decomp_err': ~valid_r}
    for key, value in result.items():
        need(np.all(np.isfinite(value) | (np.isnan(value) & allowed_missing.get(key, False))), 'non-finite final metrics')
    return result


def band_slice(band):
    lo, hi = BANDS[band]
    return slice(lo - 2, hi - 1)


def coverage(cand, ref, band):
    import numpy as np

    span = band_slice(band)
    cr, rr = cand['r'][:, span], ref['r'][:, span]
    ce, re_ = cand['rmse'][:, span], ref['rmse'][:, span]
    row = dict(all_cells_finite=bool(np.isfinite(cr).all() and np.isfinite(rr).all()
                                    and np.isfinite(ce).all() and np.isfinite(re_).all()))
    for support, axis in (('lead', 0), ('season', 1), ('cell', None)):
        if axis is None:
            cand_r, ref_r, cand_e, ref_e = cr, rr, ce, re_
        else:
            cand_r, ref_r = cr.mean(axis=axis), rr.mean(axis=axis)
            cand_e, ref_e = ce.mean(axis=axis), re_.mean(axis=axis)
        r_wins, e_wins = cand_r > ref_r, cand_e < ref_e
        row[f'n_{support}_r_undef'] = int(np.count_nonzero(~np.isfinite(cand_r) | ~np.isfinite(ref_r)))
        row[f'{support}_total'] = int(r_wins.size)
        row[f'{support}_wins'] = int(np.count_nonzero(r_wins & e_wins))
        row[f'r_{support}_wins'] = int(np.count_nonzero(r_wins))
        row[f'rmse_{support}_wins'] = int(np.count_nonzero(e_wins))
    row['global_r_win'] = bool(cr.mean() > rr.mean())
    row['global_rmse_win'] = bool(ce.mean() < re_.mean())
    row['global_win'] = row['global_r_win'] and row['global_rmse_win']
    row['coverage_met'] = (row['all_cells_finite'] and row['global_win'] and row['lead_wins'] >= 20 and row['season_wins'] >= 11
                           and row['cell_wins'] >= 212) if band == '2-23' else ''
    return row


def paired_bootstrap(ensembles, truth, primary, n_boot=10000, seed=20261226):
    """Independent resampling using explicit annual indexing and centered products."""
    import numpy as np

    names = (primary, 'Ham', 'Hu')
    metrics = ('r', 'rmse', 'mse', 'mse_bias2', 'mse_reg', 'mse_uncorr')
    draws = {(ref, band, metric): [] for ref in ('Ham', 'Hu') for band in BANDS for metric in metrics}
    starts = np.random.default_rng(seed).integers(0, 34, size=(n_boot, 12))
    indices = ((starts[..., None] + np.array([0, 1, 2])) % 34).reshape(n_boot, 36)[:, :34]
    for begin in range(0, n_boot, 80):
        sample = indices[begin:begin + 80]
        observations = truth[sample]
        stats = {name: skill_cells(ensembles[name][sample], observations, axis=1) for name in names}
        for ref, band, metric in draws:
            sl = band_slice(band)
            delta = stats[primary][metric][:, :, sl] - stats[ref][metric][:, :, sl]
            draws[(ref, band, metric)].extend(delta.mean(axis=(1, 2)))
    result = {}
    for key, values in draws.items():
        values = np.asarray(values)
        finite = values[np.isfinite(values)]
        bounds = np.percentile(finite, [2.5, 97.5, 0.625, 99.375]) if len(finite) else np.full(4, np.nan)
        result[key] = {'bounds': bounds, 'n_undef': int(len(values) - len(finite))}
    return result


def score_audit(directory, arrays_, primary):
    import numpy as np

    truth = arrays_['truth'].astype(np.float64)
    ensembles = {name: arr.astype(np.float64).mean(axis=0) if arr.ndim == 4 else arr.astype(np.float64)
                 for name, arr in arrays_.items() if name != 'truth'}
    stats = {name: skill_cells(pred, truth) for name, pred in ensembles.items()}
    cells_table = rows_by(directory / 'cells.csv', ('model', 'lead', 'season'))
    bands_table = rows_by(directory / 'bands.csv', ('model', 'band'))
    cov_table = rows_by(directory / 'coverage.csv', ('model', 'reference', 'band'))
    comparisons = rows_by(directory / 'comparisons.csv', ('model', 'reference', 'band'))
    checked = 0
    for name, s in stats.items():
        for season in range(1, 13):
            for lead in range(2, 24):
                origin = (season - lead) % 12 + 1
                row = {k: float(s[k][season - 1, lead - 2]) for k in SCORE_KEYS}
                row.update(undefined_counts(s, (season - 1, lead - 2)), origin_month=origin,
                           origin_season=('JFM', 'AMJ', 'JAS', 'OND')[(origin - 1) // 3])
                compare_row(cells_table[(name, str(lead), str(season))], row)
                checked += 1
        for band, (lo, hi) in BANDS.items():
            sl = band_slice(band)
            row = {k: float(s[k][:, sl].mean()) for k in SCORE_KEYS}
            row.update(undefined_counts(s, (slice(None), sl)), n_cells=12 * (hi - lo + 1))
            if arrays_[name].ndim == 4:
                members = arrays_[name].astype(np.float64)[..., sl]
                member_mse = float(np.square(members - truth[..., sl]).mean())
                variance = float(np.var(members, axis=0).mean())
                gap = member_mse - row['mse']
                row.update(member_mean_mse=member_mse, ens_var=variance, ens_spread_gap=gap, ens_decomp_err=gap - variance)
            else:
                row.update(member_mean_mse='', ens_var='', ens_spread_gap='', ens_decomp_err='')
            compare_row(bands_table[(name, band)], row)
            checked += 1
    need(len(cells_table) == len(stats) * 264 and len(bands_table) == len(stats) * len(BANDS), 'unexpected score rows')
    cov_expected = {}
    for name in stats:
        if name in ('Ham', 'Hu'):
            continue
        for ref in ('B', 'C', 'Ham', 'Hu'):
            if ref == name:
                continue
            for band in BANDS:
                key = name, ref, band
                row = coverage(stats[name], stats[ref], band)
                compare_row(cov_table[key], row)
                cov_expected[key] = row
                checked += 1
    need(set(cov_expected) == set(cov_table), 'unexpected coverage rows')
    gate = json_file(directory / 'gate.json')
    expected_gate = dict(primary=primary, advance_authorized=False, n_years=34, n_seasons=12, n_leads=22,
                         n_cells=264, n_boot=10000, seed=20261226, bands=list(BANDS),
                         references_present=['Ham', 'Hu', 'B', 'C'],
                         thresholds=dict(min_lead_wins=20, min_season_wins=11, min_cell_wins=212))
    for key, value in expected_gate.items():
        same(gate[key], value, f'gate {key} mismatch')
    need(len(gate['models_scored']) == len(stats) and set(gate['models_scored']) == set(stats), 'gate model list mismatch')
    undefined = {}
    for name, stat in stats.items():
        counts = undefined_counts(stat, (slice(None), slice(None)))
        undefined[name] = dict(counts, any_undef=any(counts.values()))
    same(gate['undefined_summary'], undefined, 'gate undefined cells mismatch')
    bootstrap = paired_bootstrap(ensembles, truth, primary)
    for ref, gate_key in (('Ham', 'primary_vs_ham'), ('Hu', 'primary_vs_hu')):
        for band in BANDS:
            sl = band_slice(band)
            comparison = comparisons[(primary, ref, band)]
            group = {}
            for metric in ('r', 'rmse', 'mse', 'mse_bias2', 'mse_reg', 'mse_uncorr'):
                group[f'delta_{metric}'] = float(stats[primary][metric][:, sl].mean() - stats[ref][metric][:, sl].mean())
            for metric in ('r', 'rmse'):
                draws = bootstrap[(ref, band, metric)]
                low, high, bonf_low, bonf_high = draws['bounds']
                group.update({f'{metric}_lo': float(low), f'{metric}_hi': float(high),
                              f'{metric}_n_undef_boot': draws['n_undef']})
                group.update({f'{metric}_bonf_lo': float(bonf_low) if band == '2-23' else '',
                              f'{metric}_bonf_hi': float(bonf_high) if band == '2-23' else ''})
            extra_intervals = {}
            for metric in ('mse', 'mse_bias2', 'mse_reg', 'mse_uncorr'):
                draws = bootstrap[(ref, band, metric)]
                low, high = draws['bounds'][:2]
                extra_intervals.update({f'{metric}_lo': float(low), f'{metric}_hi': float(high),
                                        f'{metric}_n_undef_boot': draws['n_undef']})
            compare_row(comparison, dict(group, n_boot=10000, is_primary_test=band == '2-23', **extra_intervals))
            if band == '2-23':
                expected = dict(group, reference=ref, present=True, **cov_expected[(primary, ref, band)])
                for key, value in expected.items():
                    actual = gate[gate_key][key]
                    if isinstance(value, float) and math.isnan(value):
                        same(actual, None, f'gate {ref} {key} mismatch')
                    elif isinstance(value, float):
                        close(actual, value, f'gate {ref} {key} mismatch')
                    else:
                        same(actual, value, f'gate {ref} {key} mismatch')
        checked += len(BANDS)
    all_met = all(cov_expected[(primary, ref, '2-23')]['coverage_met'] for ref in ('Ham', 'Hu'))
    same(gate['coverage_met'], all_met, 'gate pass disagrees with independent scores')
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('selection', 'final'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args(argv)
    if args.stage == 'final' and args.data is None:
        parser.error('--data required for final audit')
    try:
        if args.stage == 'selection':
            _, maximum = selection_audit(args.root, args.previous)
            print(f'selection PASS jobs=45 rows=195 reference_replay_max_abs={maximum:.9g}')
        else:
            states, inputs, maximum, rows = final_audit(args.root, args.previous, args.data, args.threads, args.batch_size)
            print(f'final PASS states={states} unique_inputs={inputs} max_abs={maximum:.9g} score_rows={rows}')
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, ImportError, IndexError) as exc:
        # Never expose private paths even if the exception originated from a reader.
        message = str(exc) if isinstance(exc, ValueError) and '/' not in str(exc) and '\\' not in str(exc) else type(exc).__name__
        print(f'{args.stage} FAIL {message}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
