import csv
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None
else:
    from scripts import score_memory_members as m
    from ocean_memory import select


@unittest.skipIf(np is None, 'NumPy is unavailable')
class MemberScoresTest(unittest.TestCase):
    def test_masks_calendar_and_groups(self):
        bands = dict(m.masks())
        self.assertEqual(int(bands['8-19'].sum()), 144)
        self.assertEqual(int(bands['JAS_8-19'].sum()), 36)
        # January target, lead 6: last input month is August of prior year.
        self.assertEqual((1 - 6) % 12 + 1, 8)
        self.assertTrue(bands['JAS_8-19'][0, 15])  # January season start, lead 17 -> September

    def test_archived_members_are_preserved(self):
        old = np.zeros((5,) + m.CUBE, dtype=np.float32)
        replay = np.full((40,) + m.CUBE, 0.00005, dtype=np.float32)
        combined, error = m.merge_original(replay, old)
        self.assertGreater(error, 0)
        np.testing.assert_array_equal(combined[:5], old)
        np.testing.assert_array_equal(combined[5:], replay[5:])
        replay[0,0,0,0] = 0.001
        with self.assertRaises(ValueError):
            m.merge_original(replay, old)

    def test_metrics_and_paired_ci(self):
        truth = np.broadcast_to(np.arange(34.)[:, None, None], m.CUBE).copy()
        a, b = truth + 2, truth + 1
        r, e = m.stats(a, truth)
        self.assertAlmostEqual(r[0, 0], 1)
        self.assertAlmostEqual(e[0, 0], 2)
        rng = np.random.default_rng(20261226)
        idx = ((rng.integers(0,34,(20,12))[:,:,None] + np.arange(3)) % 34).reshape(20,36)[:,:34]
        (rci, rn), (eci, en) = m.bootstrap_all(a,b,truth,[('all',np.ones((12,22),bool))],idx)['all']
        self.assertEqual((rn,en), (0,0))
        np.testing.assert_allclose(rci, [0,0], atol=1e-14)
        np.testing.assert_allclose(eci, [1,1], atol=1e-14)
        constant = np.ones(m.CUBE)
        (undefined, count), _ = m.bootstrap_all(constant, b, truth, [('all', np.ones((12,22), bool))], idx)['all']
        self.assertEqual(count, len(idx))
        self.assertTrue(np.isnan(undefined).all())
        mixed = np.stack([np.zeros(34, dtype=int), np.arange(34)])
        (partial, count), _ = m.bootstrap_all(a,b,truth,[('all',np.ones((12,22),bool))],mixed)['all']
        self.assertEqual(count, 1)
        np.testing.assert_allclose(partial, [0,0], atol=1e-14)

    def test_published_scores_use_each_lead_and_its_selected_months(self):
        from validation import replay_memory_members as independent

        # B beats Ham at lead 8 for every season. At lead 10 only the
        # Jul-Sep starts benefit. Averaging all leads would hide both wins.
        rng = np.random.default_rng(8712)
        y = np.broadcast_to(rng.normal(size=(34, 12, 1)), m.CUBE).copy()
        noise = rng.normal(size=m.CUBE)
        scale = np.full((12, 22), 1.1)
        scale[:, 8-2] = .03
        scale[[3, 4, 5], 10-2] = .03  # April-June target starts
        arrays = dict(
            truth=y, Ham=y+.4*noise,
            B=y+scale*noise+.03*rng.normal(size=(40,) + m.CUBE),
            C=y+.7*rng.normal(size=(40,) + m.CUBE),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'members' / 'eval'
            folder.mkdir(parents=True)
            np.savez(folder / 'predictions.npz', **arrays)
            freeze = folder.parent / 'freeze.json'
            weights = {name: {str(i): f'{i:064x}' for i in m.SEEDS} for name in ('B', 'C')}
            frozen = dict(models=['B', 'C'], seeds=list(m.SEEDS), weights=weights)
            freeze.write_text(json.dumps(frozen))
            receipt = dict(frozen, freeze_sha256=select.digest(freeze),
                           predictions_sha256=select.digest(folder / 'predictions.npz'))
            (folder / 'summary.json').write_text(json.dumps(receipt))
            out = root / 'out'
            m.score(root, out, n_boot=5)
            with (out / 'comparisons.csv').open(newline='') as stream:
                wins = {r['band']: int(r['lead_wins']) for r in csv.DictReader(stream)
                        if r['model'] == 'B40' and r['reference'] == 'Ham'}
            self.assertEqual((wins['8-19'], wins['JAS_8-19'], wins['13-18']), (1, 2, 0))
            independent.check_tables(out, independent.expected_tables(arrays, n_boot=5))

    def test_score_partitions_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root / 'members' / 'eval'; folder.mkdir(parents=True)
            truth = np.broadcast_to(np.arange(34.)[:,None,None],m.CUBE).copy()
            members = np.stack([truth + i/100 for i in range(40)])
            np.savez_compressed(folder/'predictions.npz', B=members, C=members+1, Ham=truth, truth=truth)
            freeze = root/'members'/'freeze.json'
            weights = {model: {str(i): f'{i:064x}' for i in m.SEEDS} for model in ('B','C')}
            frozen = {'models':['B','C'], 'seeds':list(m.SEEDS), 'weights': weights}
            freeze.write_text(json.dumps(frozen))
            receipt = dict(frozen, freeze_sha256=select.digest(freeze),
                           predictions_sha256=select.digest(folder/'predictions.npz'))
            (folder/'summary.json').write_text(json.dumps(dict(receipt, weights={})))
            with self.assertRaisesRegex(ValueError, 'frozen weights'):
                m.score(root,root/'out',n_boot=2)
            (folder/'summary.json').write_text(json.dumps(receipt))
            m.score(root,root/'out',n_boot=2)
            with (root/'out'/'groups.csv').open() as f: groups=list(csv.DictReader(f))
            rows=[x for x in groups if x['band']=='2-23' and x['pair']=='B-Ham']
            self.assertEqual(len(rows),8)
            self.assertEqual([(int(x['seed_start']),int(x['seed_end'])) for x in rows],[(i,i+4) for i in range(42,82,5)])
            with (root/'out'/'signs.csv').open() as f: signs=list(csv.DictReader(f))
            self.assertIn('both_better', signs[0])
            self.assertIn('both_worse', signs[0])
            with (root/'out'/'sizes.csv').open() as f: sizes=list(csv.DictReader(f))
            value = next(x for x in sizes if x['band']=='2-23' and x['model']=='B' and x['metric']=='rmse' and x['k']=='40')
            self.assertAlmostEqual(float(value['delta_vs_5_mean']), 0.0, places=12)
            self.assertEqual({int(x['k']):int(x['n_groups']) for x in sizes if x['band']=='2-23' and x['model']=='B' and x['metric']=='r'}, {1:40,5:8,10:4,20:2,40:1})

if __name__ == '__main__': unittest.main()
